import argparse
import gc
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace


CONFIG_DIR = Path("configs/hrig_blender")
GDM_CONFIG = CONFIG_DIR / "blender-gdm-rainlayer-hw512-f4-em3.yaml"
HRIG_CONFIG = CONFIG_DIR / "blender-hrig-rainlayer+masked-gdm512-hw512-hybrid-unet128-em3.yaml"
MIB = 1024 ** 2


def repo_path(path):
    path = path.resolve()
    if not (path / "ldm").is_dir():
        path = path / "HRIGNet"
    if not (path / "ldm").is_dir() or not (path / "hrig_blender").is_dir():
        raise ValueError(f"HRIGNet source directory not found: {path}")
    return path


def import_from_repo(repo):
    sys.dont_write_bytecode = True
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


def preserve_checkpoint_autocast(torch):
    from ldm.modules.diffusionmodules.util import CheckpointFunction

    # The upstream recomputation runs in backward and does not carry the forward autocast state.
    CheckpointFunction.forward = staticmethod(torch.cuda.amp.custom_fwd(CheckpointFunction.forward))
    CheckpointFunction.backward = staticmethod(torch.cuda.amp.custom_bwd(CheckpointFunction.backward))


def restore_weights(torch, model, path):
    checkpoint = torch.load(str(path), map_location="cpu")
    result = model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=False)
    del checkpoint
    report = {"missing": len(result.missing_keys), "unexpected": len(result.unexpected_keys)}
    print(f"{path}: {report['missing']} missing, {report['unexpected']} unexpected keys", flush=True)
    missing_denoiser = sorted(set(result.missing_keys) & {
        f"model.{name}" for name, _ in model.model.named_parameters()
    })
    if missing_denoiser:
        raise ValueError(f"{path} is missing denoiser weights, including {missing_denoiser[0]}")
    return report


def load_model(torch, repo, config_path, stage, checkpoint, vq_checkpoint, gdm_checkpoint=None):
    from omegaconf import OmegaConf

    import_from_repo(repo)
    from ldm.util import instantiate_from_config

    config = OmegaConf.load(str(repo / config_path)).model
    expected_class = "GuidingDiffusion" if stage == "gdm" else "HRIGDiffusionGDM"
    if config.target.rsplit(".", 1)[-1] != expected_class or config.params.image_size != 128:
        raise ValueError(f"Expected a 512x512 {expected_class} config: {config_path}")
    config.params.ckpt_path = None
    config.params.first_stage_config.params.ckpt_path = str(vq_checkpoint.resolve())
    if stage == "hrig":
        config.params.gdm_trainable = False
        gdm_params = config.params.gdm_config.params
        gdm_params.ckpt_path = None
        gdm_params.first_stage_config.params.ckpt_path = str(vq_checkpoint.resolve())

    model = instantiate_from_config(config)
    model.learning_rate = float(config.base_learning_rate)
    restore = {stage: restore_weights(torch, model, checkpoint)}
    if stage == "hrig":
        restore["frozen_gdm"] = restore_weights(torch, model.gdm, gdm_checkpoint)
        model.gdm.requires_grad_(False)
    return model, restore


def configure_optimizer(torch, model):
    configured = model.configure_optimizers()
    if isinstance(configured, torch.optim.Optimizer):
        return configured, None
    optimizers, schedulers = configured
    if len(optimizers) != 1 or not isinstance(optimizers[0], torch.optim.Optimizer) or len(schedulers) > 1:
        raise ValueError("The benchmark expects one native optimizer and at most one step scheduler")
    scheduler = None
    if schedulers:
        spec = schedulers[0]
        if spec.get("interval") != "step" or spec.get("frequency", 1) != 1:
            raise ValueError("The benchmark expects a scheduler stepped on every optimizer update")
        scheduler = spec["scheduler"]
    return optimizers[0], scheduler


def training_batches(loader):
    while True:
        yield from loader


def run_stage(torch, args, repo, stage):
    import numpy as np
    from PIL import Image

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    warmup = min(10, args.steps - 1)
    losses, timings = [], []
    report = {"steps_requested": args.steps, "warmup_steps": warmup, "optimizer_steps": 0,
              "amp_skipped_steps": 0, "finite_ok": None, "oom": False, "precision": args.precision}
    step = 0
    try:
        config = args.gdm_config if stage == "gdm" else args.hrig_config
        checkpoint = args.gdm_ckpt if stage == "gdm" else args.hrig_ckpt
        model, report["checkpoint_keys"] = load_model(torch, repo, config, stage, checkpoint,
                                                       args.vq_ckpt, args.gdm_ckpt)
        from hrig_blender.data.rain import RainBlender

        if not hasattr(Image, "LINEAR"):
            Image.LINEAR = Image.Resampling.BILINEAR
        dataset = RainBlender(data_root=str(args.data_root), json_file=str(args.train_json),
                              size=512, randomClip=True, useDepth=False)
        if not len(dataset):
            raise ValueError("The training manifest is empty")
        loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=2, shuffle=True,
                                             persistent_workers=True)
        batches = training_batches(loader)
        model = model.to("cuda").train()
        if stage == "hrig":
            model.gdm.eval()
            model.gdm.shared_step = torch.no_grad()(model.gdm.shared_step)
        optimizer, scheduler = configure_optimizer(torch, model)

        # Preserve Lightning-facing calls in the upstream training_step without starting a Trainer.
        model.trainer = SimpleNamespace(global_step=0)
        model.log = lambda *args, **kwargs: None
        model.log_dict = model.log
        model.optimizers = lambda: optimizer
        mixed = args.precision == 16
        scaler = torch.cuda.amp.GradScaler(enabled=mixed)

        for index in range(args.steps):
            step = index + 1
            started = time.perf_counter()
            batch = next(batches)
            batch = {key: value.to("cuda") if torch.is_tensor(value) else value
                     for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=mixed):
                loss = model.training_step(batch, index)
            value = loss.detach().float().item()
            losses.append(value if math.isfinite(value) else None)
            if losses[-1] is None:
                report["finite_ok"] = False
                report["error"] = f"Nonfinite training loss at step {step}"
                break

            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < old_scale:
                report["amp_skipped_steps"] += 1
            else:
                report["optimizer_steps"] += 1
                model.trainer.global_step += 1
                if scheduler is not None:
                    scheduler.step()
            model.on_train_batch_end()
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
        if len(timings) == args.steps:
            report["finite_ok"] = True
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        report["oom"] = "out of memory" in str(exc).lower()
        report["error"] = str(exc)
        report["failed_step"] = step or None

    measured = timings[warmup:]
    mean = statistics.mean(measured) if measured else None
    first = [loss for loss in losses[:10] if loss is not None]
    last = [loss for loss in losses[-10:] if loss is not None]
    report.update(
        steps=len(timings),
        mean_sec_per_step=mean,
        p50_sec_per_step=statistics.median(measured) if measured else None,
        p95_sec_per_step=sorted(measured)[math.ceil(len(measured) * 0.95) - 1] if measured else None,
        peak_cuda_memory_mib=torch.cuda.max_memory_allocated() / MIB,
        peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / MIB,
        projected_epoch_minutes_1900=mean * 1900 / 60 if mean is not None else None,
        loss_first_10_mean=statistics.mean(first) if first else None,
        loss_last_10_mean=statistics.mean(last) if last else None,
        loss=losses,
        sec_per_step=timings,
    )
    print(f"{stage}: {report['steps']}/{args.steps} steps, mean {mean} s, "
          f"peak {report['peak_cuda_memory_mib']:.0f} MiB", flush=True)
    if "error" in report:
        print(f"{stage}: {report['error']}", file=sys.stderr, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="Benchmark 512x512 HRIGNet training on one CUDA GPU.")
    parser.add_argument("--hrig-repo", type=Path, default=Path.cwd())
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--val-json", type=Path, required=True, help="Record the holdout manifest without running validation.")
    parser.add_argument("--gdm-ckpt", type=Path, required=True)
    parser.add_argument("--hrig-ckpt", type=Path)
    parser.add_argument("--vq-ckpt", type=Path, required=True)
    parser.add_argument("--gdm-config", type=Path, default=GDM_CONFIG)
    parser.add_argument("--hrig-config", type=Path, default=HRIG_CONFIG)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--stage", choices=("gdm", "hrig", "both"), default="both")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", type=int, choices=(16, 32), default=16)
    args = parser.parse_args()
    if args.steps < 1 or not 0 <= args.seed < 2 ** 32:
        parser.error("Steps must be positive and seed must be in [0, 2^32)")
    if args.stage != "gdm" and args.hrig_ckpt is None:
        parser.error("--hrig-ckpt is required for stage hrig or both")
    for path in (args.train_json, args.val_json, args.gdm_ckpt, args.hrig_ckpt, args.vq_ckpt):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    try:
        repo = repo_path(args.hrig_repo)
        import torch
    except (ImportError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if not torch.cuda.is_available():
        parser.exit(1, "CUDA is required for this benchmark.\n")
    if args.precision == 16:
        import_from_repo(repo)
        preserve_checkpoint_autocast(torch)

    stages = ("gdm", "hrig") if args.stage == "both" else (args.stage,)
    results = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "seed": args.seed,
               "train_json": str(args.train_json.resolve()), "val_json": str(args.val_json.resolve()),
               "stages": {}}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        results["stages"][stage] = run_stage(torch, args, repo, stage)
        args.output_json.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        gc.collect()
        torch.cuda.empty_cache()
    return int(any("error" in stage for stage in results["stages"].values()))


if __name__ == "__main__":
    sys.exit(main())
