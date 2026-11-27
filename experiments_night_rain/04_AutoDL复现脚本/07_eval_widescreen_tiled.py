import argparse
import importlib
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image


TILE = 512
STRIDE = 384
MIB = 1024 ** 2


def tile_origins(length, stride):
    last = ((max(length - TILE, 0) + stride - 1) // stride) * stride
    return range(0, last + 1, stride)


def feather_axis(index, count, overlap, window):
    axis = np.ones(TILE, dtype=np.float32)
    if overlap:
        ramp = np.arange(1, overlap + 1, dtype=np.float32) / (overlap + 1)
        if window == "cosine":
            ramp = (1 - np.cos(np.pi * ramp)) / 2
        if index > 0:
            axis[:overlap] = ramp
        if index < count - 1:
            axis[-overlap:] = 1 - ramp
    return axis


def render_tiled(background, stride, window, predict):
    height, width = background.shape[:2]
    rows, cols = tile_origins(height, stride), tile_origins(width, stride)
    padded_height, padded_width = rows[-1] + TILE, cols[-1] + TILE
    pad_bottom, pad_right = padded_height - height, padded_width - width
    padded = np.pad(background, ((0, pad_bottom), (0, pad_right), (0, 0)), mode="constant")
    output = np.zeros(padded.shape, dtype=np.float32)
    weight = np.zeros(padded.shape[:2], dtype=np.float32)
    tiles = []
    for row, y in enumerate(rows):
        wy = feather_axis(row, len(rows), TILE - stride, window)
        for col, x in enumerate(cols):
            wx = feather_axis(col, len(cols), TILE - stride, window)
            tile_slice = np.s_[y:y + TILE, x:x + TILE]
            prediction, metrics = predict(padded[tile_slice])
            tile_weight = wy[:, None] * wx[None, :]
            output[tile_slice] += prediction * tile_weight[..., None]
            weight[tile_slice] += tile_weight
            tiles.append(dict(metrics, x=x, y=y))
    output = output[:height, :width] / weight[:height, :width, None]
    return output, {"stride": stride, "pad_right": pad_right, "pad_bottom": pad_bottom, "tiles": tiles}


def seam_metrics(image):
    boundary_sum = interior_sum = 0.0
    boundary_count = interior_count = 0
    image = image.astype(np.float32, copy=False)
    for axis in (0, 1):
        differences = np.moveaxis(np.abs(np.diff(image, axis=axis)), axis, 0)
        boundary = np.arange(1, image.shape[axis]) % TILE == 0
        boundary_samples = differences[boundary]
        boundary_total = boundary_samples.sum(dtype=np.float64)
        boundary_sum += boundary_total
        interior_sum += differences.sum(dtype=np.float64) - boundary_total
        boundary_count += boundary_samples.size
        interior_count += differences.size - boundary_samples.size
    edge = float(boundary_sum / boundary_count) if boundary_count else None
    interior = float(interior_sum / interior_count) if interior_count else None
    return {"boundary_mae": edge, "interior_mae": interior,
            "boundary_minus_interior_mae": edge - interior if edge is not None and interior is not None else None,
            "boundary_pixel_pairs": boundary_count // 3, "interior_pixel_pairs": interior_count // 3}


def dark_tile_drift(background, output, mask):
    luma = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    original = background @ luma
    residual = output @ luma - original
    values = []
    for y in range(0, background.shape[0], TILE):
        for x in range(0, background.shape[1], TILE):
            tile = np.s_[y:y + TILE, x:x + TILE]
            height, width = original[tile].shape
            tile_mask = mask[tile] if mask.shape == original.shape else mask[:height, :width]
            dark = (original[tile] <= 32) & ~tile_mask
            count = int(dark.sum())
            median = float(np.median(residual[tile][dark])) if count else None
            values.append({"x": x, "y": y, "dark_pixels": count, "median_luma_delta": median})
    return values


def rain_patch(path):
    with Image.open(path) as image:
        if "A" in image.getbands() or "transparency" in image.info:
            patch = image.convert("RGBA").getchannel("A").convert("RGB")
        else:
            patch = image.convert("RGB")
        left, top = (patch.width - TILE) // 2, (patch.height - TILE) // 2
        return np.asarray(patch.crop((left, top, left + TILE, top + TILE)), dtype=np.float32)


def aligned_rain_mask(mask, size, stride, window):
    height, width = size
    rows, cols = tile_origins(height, stride), tile_origins(width, stride)
    # Use the same feather weights as rendering and mark majority rain coverage.
    coverage = np.zeros(size, dtype=np.float32)
    for row, y in enumerate(rows):
        wy = feather_axis(row, len(rows), TILE - stride, window)
        for col, x in enumerate(cols):
            wx = feather_axis(col, len(cols), TILE - stride, window)
            tile_h, tile_w = min(TILE, height - y), min(TILE, width - x)
            weights = wy[:tile_h, None] * wx[None, :tile_w]
            coverage[y:y + tile_h, x:x + tile_w] += weights * mask[:tile_h, :tile_w]
    return coverage >= 0.5


def image_tensor(torch, pixels):
    return torch.from_numpy(pixels.astype(np.float32)).permute(2, 0, 1)[None].div_(127.5).sub_(1)


def evaluate_mode(torch, model, background, rain, mask, args, stride, eta, adapters=None):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rain_tensor = torch.from_numpy(rain / 127.5 - 1)[None].to(model.device)
    if adapters is not None:
        from ldm.models.diffusion.ddim import DDIMSampler

        ablation, stage1, stage2 = adapters
        sampler = DDIMSampler(model)
        rain_mask_t = torch.from_numpy(mask)[None, None].to(model.device)

    def predict(patch):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        raw = patch.astype(np.float32)
        masked = np.where(mask[..., None], 0, raw)
        batch = {
            model.first_stage_key: torch.from_numpy(raw / 127.5 - 1)[None],
            model.cond_stage_key: torch.from_numpy(masked / 127.5 - 1)[None],
            "rain_layer": rain_tensor,
        }
        if adapters is None:
            prediction = model.get_samples(batch, 1, ddim_steps=args.steps, ddim_eta=eta)
        else:
            bg_t = batch[model.first_stage_key].permute(0, 3, 1, 2).to(model.device)
            lamp, _ = ablation.region_masks(bg_t, rain_mask_t)
            gate = ablation.lamp_gate(lamp)
            r_gate = ablation.rain_halo_gate(rain_mask_t)
            batch[model.gdm.first_stage_key] = rain_tensor
            with torch.cuda.amp.autocast(enabled=args.precision == 16):
                guide = ablation.sample_guide(model, batch, args.seed)
                _, concat = model.get_input(batch, model.first_stage_key)
                cond = {"c_concat": [concat], "c_crossattn": [guide]}
                with ablation.use_adapters(model, stage1, stage2, gate, rain_gate=r_gate):
                    z, _ = sampler.sample(args.steps, 1, (3, ablation.LATENT, ablation.LATENT),
                                          cond, eta=eta, verbose=False)
                    prediction = model.decode_first_stage(z)
        pixels = ((prediction[0].float() + 1) * 127.5).clamp(0, 255).permute(1, 2, 0).cpu().numpy()
        torch.cuda.synchronize()
        return pixels, {"seconds": time.perf_counter() - started,
                        "peak_cuda_memory_mib": torch.cuda.max_memory_allocated() / MIB}

    window = args.window if adapters is None else "cosine"
    with nullcontext() if adapters is None else ablation.frozen_ema(model.gdm):
        result, report = render_tiled(background, stride, window, predict)
    report["peak_cuda_memory_mib"] = max(tile["peak_cuda_memory_mib"] for tile in report["tiles"])
    report["tile_count"] = len(report["tiles"])
    report["ddim_eta"] = eta
    report["seams"] = seam_metrics(result)
    report["dark_tile_drift"] = dark_tile_drift(background, result, mask)
    return result, report


def comparison_order(args):
    order = ["input"] if getattr(args, "adapted_only", False) else ["input", "official", "overlap"]
    if getattr(args, "stage1_ckpt", None) is not None:
        order.append("overlap_adapted")
    return order


def evaluate_scene(torch, model, path, output, rain, mask, args, adapters=None):
    with Image.open(path) as image:
        background = np.asarray(image.convert("RGB"))
    official_eta = args.ddim_eta if args.official_eta is None else args.official_eta
    order = comparison_order(args)
    pixels = [background]
    bg_tensor = image_tensor(torch, background) if adapters is not None else None
    reports = {}
    for mode in order[1:]:
        stride, eta = (TILE, official_eta) if mode == "official" else (STRIDE, args.ddim_eta)
        if mode == "overlap_adapted":
            result, report = evaluate_mode(torch, model, background, rain, mask, args, stride, eta, adapters)
        else:
            result, report = evaluate_mode(torch, model, background, rain, mask, args, stride, eta)
        if adapters is not None:
            window = "cosine" if mode == "overlap_adapted" else args.window
            rain_mask = aligned_rain_mask(mask, background.shape[:2], stride, window)
            report.update(adapters[0].evaluation_metrics(image_tensor(torch, result), bg_tensor,
                                                         torch.from_numpy(rain_mask)[None, None]))
            report["dark_tile_drift"] = dark_tile_drift(background, result, rain_mask)
            report["window"] = window
        rendered = result.astype(np.uint8)
        pixels.append(rendered)
        reports[mode] = report
        if getattr(args, "save_individual", False):
            name = output.stem.rsplit("_comparison", 1)[0] + f"_{mode}.png"
            Image.fromarray(rendered).save(output.with_name(name), format="PNG")
    comparison = np.concatenate(pixels, axis=1)
    Image.fromarray(comparison).save(output, format="PNG")
    return {"image": str(path.resolve()), "width": background.shape[1], "height": background.shape[0],
            "comparison_png": output.name, "input_seams": seam_metrics(background), **reports}


def parse_args(common, argv=None):
    parser = argparse.ArgumentParser(description="Compare official 512px tiles with feathered 384px-stride tiles.")
    parser.add_argument("--hrig-repo", type=Path, default=Path.cwd())
    parser.add_argument("--hrig-config", type=Path, default=common.HRIG_CONFIG)
    parser.add_argument("--hrig-ckpt", type=Path, required=True)
    parser.add_argument("--gdm-ckpt", type=Path, required=True)
    parser.add_argument("--vq-ckpt", type=Path, required=True)
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument("--rain-mask", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", choices=("linear", "cosine"), default="cosine")
    parser.add_argument("--ddim-eta", "--ddim_eta", type=float, default=0.0, help="Shared eta for both tilers.")
    parser.add_argument("--official-eta", type=float, help="Override eta for the official tiler, e.g. 1 for Phase 1.")
    parser.add_argument("--stage1-ckpt", type=Path)
    parser.add_argument("--stage2-ckpt", type=Path)
    parser.add_argument("--precision", type=int, choices=(16, 32), default=16, help="Adapter inference precision.")
    parser.add_argument("--adapted-only", action="store_true")
    parser.add_argument("--save-individual", action="store_true")
    args = parser.parse_args(argv)
    etas = [eta for eta in (args.ddim_eta, args.official_eta) if eta is not None]
    if args.steps < 1 or not 0 <= args.seed < 2 ** 32:
        parser.error("Steps must be positive and seed must be in [0, 2^32)")
    if any(not math.isfinite(eta) or not 0 <= eta <= 1 for eta in etas):
        parser.error("DDIM eta must be in [0, 1]")
    if args.stage1_ckpt is None and (args.stage2_ckpt is not None or args.adapted_only):
        parser.error("--stage2-ckpt and --adapted-only require --stage1-ckpt")
    for path in (args.hrig_ckpt, args.gdm_ckpt, args.vq_ckpt, args.rain_mask,
                 args.stage1_ckpt, args.stage2_ckpt, *args.image):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    return parser, args


def main():
    sys.dont_write_bytecode = True
    common = importlib.import_module("06_bench_train_3090")
    parser, args = parse_args(common)
    try:
        import torch

        if not torch.cuda.is_available():
            parser.exit(1, "CUDA is required for HRIGNet inference.\n")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        repo = common.repo_path(args.hrig_repo)
        model, keys = common.load_model(torch, repo, args.hrig_config, "hrig", args.hrig_ckpt,
                                        args.vq_ckpt, args.gdm_ckpt)
        model = model.to("cuda").eval()
        adapters = None
        if args.stage1_ckpt is not None:
            ablation = importlib.import_module("08_train_night_illum_ablation")
            stage1 = ablation.load_adapter(ablation.Stage1IllumAdapter(), args.stage1_ckpt, model.device)
            stage2 = (ablation.load_adapter(ablation.Stage2GDMDecoupleAdapter(), args.stage2_ckpt, model.device)
                      if args.stage2_ckpt is not None else None)
            adapters = ablation, stage1, stage2
            model.requires_grad_(False)
        rain = rain_patch(args.rain_mask)
        mask = rain[..., 0] / 255 >= 0.01
        args.out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = args.out_dir / "widescreen_metrics.json"
        results = {"gpu": torch.cuda.get_device_name(), "steps": args.steps, "seed": args.seed,
                   "rain_mask": str(args.rain_mask.resolve()), "mask_coverage": float(mask.mean()),
                   "window": "cosine" if args.adapted_only else args.window,
                   "comparison_order": comparison_order(args),
                   "seam_reference_stride": TILE, "checkpoint_keys": keys, "scenes": []}
        if adapters is not None:
            results.update(precision=args.precision, stage1_ckpt=str(args.stage1_ckpt.resolve()),
                           stage2_ckpt=str(args.stage2_ckpt.resolve()) if args.stage2_ckpt else None,
                           rain_mask_coverage_threshold=0.5)
        ema = model.ema_scope() if adapters is None else ablation.frozen_ema(model)
        with torch.no_grad(), ema:
            for index, path in enumerate(args.image, 1):
                output = args.out_dir / f"{index:02d}_{path.stem}_comparison.png"
                results["scenes"].append(evaluate_scene(torch, model, path, output, rain, mask, args, adapters))
                metrics_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                print(output)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
