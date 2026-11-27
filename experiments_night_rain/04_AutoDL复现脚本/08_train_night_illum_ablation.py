import argparse
import hashlib
import importlib
import json
import math
import random
import re
import statistics
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F


TILE = 512
LATENT = 128
GDM_STEPS = 20
INTENSITIES = (10, 50, 100)
REAL_SCENES = ("01_warm_yellow_street.png", "03_tree_lined_night_road.png")
CORE_METRICS = ("dark_luma_drift_mae", "dark_luma_drift_median", "lamp_luma_mae",
                "lamp_chroma_mae", "nonrain_psnr", "rain_detail_energy", "rain_gt_mae")
GUIDE_DIFF = "stage2_vs_zero_guide_rain_diff"
ARMS = {
    "B0_eta1": (1.0, "B0 (eta=1)"),
    "B1_eta0": (0.0, "B1 (eta=0)"),
    "Stage1": (0.0, "Stage 1"),
    "Stage2": (0.0, "Stage 2"),
    "Stage2_zero_guide": (0.0, "Stage 2 (zero guide)"),
}


class ResidualAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(9, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
        )
        self.zero_conv = nn.Conv2d(48, 3, 3, padding=1)
        nn.init.zeros_(self.zero_conv.weight)
        nn.init.zeros_(self.zero_conv.bias)

    def residual(self, *inputs):
        return self.zero_conv(self.features(torch.cat(inputs, dim=1)))


class Stage1IllumAdapter(ResidualAdapter):
    def forward(self, eps_base, x_noisy, c_concat):
        return eps_base + self.residual(eps_base, x_noisy, c_concat)


class Stage2GDMDecoupleAdapter(ResidualAdapter):
    def forward(self, eps_stage1, z_gdm, c_concat, x_noisy, gate_lamp, rain_gate=None):
        delta_gdm = self.residual(z_gdm, c_concat, x_noisy)
        spatial_gate = 0.15 + 0.85 * gate_lamp
        if rain_gate is not None:
            spatial_gate = spatial_gate * rain_gate
        return eps_stage1 + spatial_gate * delta_gdm


@contextmanager
def temporary_method(model, name, method):
    original = vars(model).get(name)
    setattr(model, name, method)
    try:
        yield
    finally:
        if original is None:
            delattr(model, name)
        else:
            setattr(model, name, original)


@contextmanager
def use_adapters(model, stage1, stage2=None, gate_lamp=None, zero_guide=False, rain_gate=None):
    if stage2 is not None and (stage1 is None or gate_lamp is None):
        raise ValueError("Stage 2 requires Stage 1 and a lamp gate")
    if stage1 is None:
        yield
        return
    original = model.apply_model

    def apply_model(x_noisy, t, cond, return_ids=False):
        with torch.no_grad():
            output = original(x_noisy, t, cond, return_ids=return_ids)
        eps = output[0] if isinstance(output, tuple) else output
        c_concat = cond["c_concat"][0]
        eps = stage1(eps, x_noisy, c_concat)
        if stage2 is not None:
            guide = cond["c_crossattn"][0]
            eps = stage2(eps, torch.zeros_like(guide) if zero_guide else guide, c_concat, x_noisy, gate_lamp, rain_gate)
        return (eps, *output[1:]) if isinstance(output, tuple) else eps

    with temporary_method(model, "apply_model", apply_model):
        yield


@contextmanager
def frozen_ema(model):
    # Upstream LitEma.copy_to checks requires_grad even when sampling under no_grad.
    if not model.use_ema:
        yield
        return
    params = dict(model.model.named_parameters())
    flags = {name: param.requires_grad for name, param in params.items()}
    try:
        for name, param in params.items():
            param.requires_grad_(name in model.model_ema.m_name2s_name)
        with ExitStack() as stack:
            with torch.no_grad():
                stack.enter_context(model.ema_scope())
            model.model.requires_grad_(False)
            yield
    finally:
        for name, param in params.items():
            param.requires_grad_(flags[name])
        model.model_ema.collected_params.clear()


def unit_rgb(image):
    return (image.float() + 1.0) * 0.5


def luminance(rgb):
    return (rgb * rgb.new_tensor((0.2126, 0.7152, 0.0722)).view(1, 3, 1, 1)).sum(1, keepdim=True)


def chromaticity(rgb, luma):
    return rgb / (luma + 0.05)


def region_masks(bg, rain_mask):
    luma = luminance(unit_rgb(bg))
    lamp = torch.sigmoid((luma - 0.72) / 0.05)
    dark = (1.0 - rain_mask.float()) * torch.sigmoid((0.25 - luma) / 0.05)
    return lamp, dark


def lamp_gate(lamp):
    gate = F.adaptive_max_pool2d(lamp, (LATENT, LATENT))
    for _ in range(2):
        gate = F.avg_pool2d(gate, 15, stride=1, padding=7, count_include_pad=False)
    return gate.clamp(0.0, 1.0)


def rain_halo_gate(rain_mask):
    gate = F.adaptive_max_pool2d(rain_mask.float(), (LATENT, LATENT))
    # Dilate slightly then smooth so GDM modulates rain streaks and immediate glow without leaking into dark sky.
    gate = F.max_pool2d(gate, 5, stride=1, padding=2)
    gate = F.avg_pool2d(gate, 7, stride=1, padding=3, count_include_pad=False)
    return gate.clamp(0.0, 1.0)


def masked_mean(error, mask):
    mask = mask.to(dtype=error.dtype)
    return (error.mean(dim=1, keepdim=True) * mask).sum() / mask.sum().clamp_min(1e-8)


def low_pass(image):
    return F.avg_pool2d(image, 17, stride=1, padding=8)


def image_losses(pred_x0, bg, gt, rain_mask, lamp, dark, stage2):
    pred, bg = unit_rgb(pred_x0), unit_rgb(bg)
    pred_luma, bg_luma = luminance(pred), luminance(bg)
    chroma_error = (chromaticity(pred, pred_luma) - chromaticity(bg, bg_luma)).abs()
    lamp_loss = masked_mean((pred_luma - bg_luma).abs(), lamp) + 0.5 * masked_mean(chroma_error, lamp)
    amb_loss = masked_mean((low_pass(pred_luma) - low_pass(bg_luma)).abs(), dark)
    rain_loss = pred.new_zeros(())
    if stage2:
        error = pred - unit_rgb(gt)
        rain_loss = masked_mean(error.abs(), rain_mask)
        rain_loss = rain_loss + masked_mean((error[..., 1:] - error[..., :-1]).abs(), rain_mask[..., :-1])
        rain_loss = rain_loss + masked_mean((error[..., 1:, :] - error[..., :-1, :]).abs(), rain_mask[..., :-1, :])
    return lamp_loss, amb_loss, rain_loss


def adapter_losses(model, args, stage2, crop, lamp, dark, z, cond, t, noise=None):
    noise = torch.randn_like(z) if noise is None else noise
    x_noisy = model.q_sample(x_start=z, t=t, noise=noise)
    eps_pred = model.apply_model(x_noisy, t, cond).float()
    diff = F.mse_loss(eps_pred, noise.float())
    lamp_loss = amb_loss = rain_loss = diff.new_zeros(())
    eligible = t <= args.x0_max_t
    if eligible.any():
        alpha = model.alphas_cumprod[t[eligible]].float().view(-1, 1, 1, 1)
        z0 = ((x_noisy[eligible].float() - (1.0 - alpha).sqrt() * eps_pred[eligible])
              / alpha.sqrt()).clamp(-10, 10)
        pred = model.first_stage_model.decode(z0 / model.scale_factor, force_not_quantize=True).clamp(-1, 1)
        lamp_loss, amb_loss, rain_loss = image_losses(
            pred, crop["bg"][eligible], crop["gt"][eligible], crop["rain_mask"][eligible],
            lamp[eligible], dark[eligible], stage2,
        )
    if stage2:
        total = diff + args.w_lamp_s2 * lamp_loss + args.w_amb_s2 * amb_loss + args.w_rain * rain_loss
    else:
        total = diff + args.w_lamp * lamp_loss + args.w_amb * amb_loss
    return total, {"loss": total.detach(), "diff": diff.detach(), "lamp": lamp_loss.detach(),
                   "ambient": amb_loss.detach(), "rain": rain_loss.detach(), "t": t.detach()}


def pair_paths(row, root):
    return tuple(root / row[key] for key in ("background", "rainy_image", "rain_layer"))


def scene_key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def is_night(row):
    time_of_day = (row.get("timeofday") or row.get("time_of_day")
                   or (row.get("attributes") or {}).get("timeofday"))
    if time_of_day:
        return "night" in str(time_of_day).lower()
    return (scene_key(row["scene"]) == "japanesestreet"
            or any("night" in str(row.get(key, "")).lower() for key in ("scene", "sequence", "background")))


def read_pairs(manifest, scene_filter, night_only=False):
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not {"background", "rainy_image", "rain_layer", "scene", "intensity"} <= row.keys()
        for row in rows
    ):
        raise ValueError(f"Expected HRI image-pair records in {manifest}")
    scenes = {scene_key(scene) for scene in scene_filter.split(",")}
    selected = [row for row in rows if ("all" in scenes or scene_key(row["scene"]) in scenes)
                and (not night_only or is_night(row))]
    if not selected:
        raise ValueError(f"No matching scenes in {manifest} for {scene_filter!r}")
    return selected


def crop_box(size, rng=None):
    width, height = size
    if min(width, height) < TILE:
        raise ValueError(f"Expected an image at least {TILE}x{TILE}, got {size}")
    if rng is None:
        x, y = (width - TILE) // 2, (height - TILE) // 2
    else:
        x, y = rng.randint(0, width - TILE), rng.randint(0, height - TILE)
    return x, y, x + TILE, y + TILE


def rgb_tensor(image):
    pixels = np.array(image.convert("RGB"), dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().div_(127.5).sub_(1.0).unsqueeze(0)


def rain_tensor(mask_image):
    return torch.from_numpy(np.array(mask_image) >= 3)[None, None]


def load_pair(row, root, rng=None):
    paths = pair_paths(row, root)
    with Image.open(paths[0]) as bg, Image.open(paths[1]) as gt, Image.open(paths[2]) as rain:
        if bg.size != gt.size or bg.size != rain.size:
            raise ValueError(f"Unaligned HRI images: {paths}")
        box = crop_box(bg.size, rng)
        rain = rain.convert("RGBA").crop(box)
        crop = {"bg": rgb_tensor(bg.crop(box)), "gt": rgb_tensor(gt.crop(box)),
                "rain_layer": rgb_tensor(rain), "rain_mask": rain_tensor(rain.getchannel("A"))}
    return crop, box[:2]


def weighted_pairs(rows, rng):
    weights = [4 if is_night(row) else 1 for row in rows]
    while True:
        yield rng.choices(rows, weights=weights, k=1)[0]


def upstream_batch(model, crop):
    masked_bg = crop["bg"].masked_fill(crop["rain_mask"], -1.0)
    batch = {model.first_stage_key: crop["gt"].permute(0, 2, 3, 1),
             model.cond_stage_key: masked_bg.permute(0, 2, 3, 1)}
    if "rain_layer" in crop:
        batch[model.gdm.first_stage_key] = crop["rain_layer"].permute(0, 2, 3, 1)
    return batch


@contextmanager
def sampling_seed(device, seed):
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        yield


@torch.no_grad()
def sample_guide(model, batch, seed):
    with sampling_seed(model.device, seed):
        # Upstream get_output uses the sampler's eta=0 default in versions that ignore ddim_eta.
        _, guide = model.gdm.get_output(batch, N=1, ddim_steps=GDM_STEPS, ddim_eta=0.0)
    return guide.detach()


@torch.no_grad()
def training_guide(gdm, batch):
    # Match upstream's one-step training condition while Stage 1 uses random crops.
    z, cond = gdm.get_input(batch, gdm.first_stage_key)
    t = torch.randint(gdm.num_timesteps, (z.shape[0],), device=z.device)
    return gdm.apply_model(gdm.q_sample(x_start=z, t=t), t, cond)


def write_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, payload):
    write_atomic(path, lambda temp: temp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"))


def save_torch(path, payload):
    write_atomic(path, lambda temp: torch.save(payload, str(temp)))


def guide_source(args, config):
    weights = [path.stat() for path in (args.gdm_ckpt, args.vq_ckpt)]
    return {"config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "checkpoint_files": [[stat.st_size, stat.st_mtime_ns] for stat in weights],
            "ddim_steps": GDM_STEPS, "ddim_eta": 0.0}


def cache_gdm(model, args, source):
    rows = read_pairs(args.train_json, args.scene_filter)
    rng = random.Random(args.seed)
    # Shuffle without replacement first to retain coverage across scenes and intensities.
    plan = sorted(rows, key=lambda row: rng.random() ** (1 / (4 if is_night(row) else 1)), reverse=True)
    extra = weighted_pairs(rows, rng)
    spec = {"source": source, "seed": args.seed, "precision": args.precision}
    files = []
    for index in range(args.num_crops):
        row = plan[index] if index < len(plan) else next(extra)
        crop, origin = load_pair(row, args.data_root, rng)
        identity = [spec, origin]
        for path in pair_paths(row, args.data_root):
            stat = path.stat()
            identity.append([str(path.resolve()), stat.st_size, stat.st_mtime_ns])
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
        path = args.cache_dir / f"crop-{key}.pt"
        if not path.is_file():
            batch = upstream_batch(model, crop)
            with torch.cuda.amp.autocast(enabled=args.precision == 16):
                guide = sample_guide(model, batch, args.seed)
            if not torch.isfinite(guide).all():
                raise ValueError(f"Nonfinite GDM guide for {row['background']} at {origin}")
            payload = {key: crop[key] for key in ("bg", "gt", "rain_mask")}
            payload.update(z_gdm=guide.float().cpu(), crop_origin=list(origin),
                           scene=str(row["scene"]), intensity=str(row["intensity"]))
            save_torch(path, payload)
        files.append(path.name)
        print(f"GDM crop {index + 1}/{args.num_crops}: {row['background']} {origin}", flush=True)
    save_json(args.cache_dir / "index.json", dict(spec, files=files))


def stage2_crops(args, source, rng):
    index = json.loads((args.cache_dir / "index.json").read_text(encoding="utf-8"))
    if index["source"] != source or not index["files"]:
        raise ValueError("GDM cache does not match the current model configuration and checkpoints")
    paths = [args.cache_dir / name for name in index["files"]]
    while True:
        rng.shuffle(paths)
        for path in paths:
            payload = torch.load(str(path), map_location="cpu")
            yield {key: payload[key] for key in ("bg", "gt", "rain_mask", "z_gdm")}


def stage1_crops(args, rng):
    rows = read_pairs(args.train_json, args.scene_filter)
    crop_rng = rng if args.crop_mode == "random" else None
    for row in weighted_pairs(rows, rng):
        yield load_pair(row, args.data_root, crop_rng)[0]


def load_adapter(adapter, path, device):
    adapter.load_state_dict(torch.load(str(path), map_location="cpu"))
    return adapter.eval().requires_grad_(False).to(device)


def lr_scheduler(optimizer, args):
    if getattr(args, "lr_schedule", "constant") == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)
    return None


def train(model, args, source, stage2):
    rng = random.Random(args.seed)
    stage1 = Stage1IllumAdapter().to(model.device)
    stage2_adapter = None
    if stage2:
        stage1 = load_adapter(stage1, args.stage1_ckpt, model.device)
        stage2_adapter = Stage2GDMDecoupleAdapter().to(model.device)
    trained = stage2_adapter if stage2 else stage1
    batches = stage2_crops(args, source, rng) if stage2 else stage1_crops(args, rng)
    optimizer = torch.optim.AdamW(trained.parameters(), lr=args.lr)
    scheduler = lr_scheduler(optimizer, args)
    prefix = "stage2" if stage2 else "stage1"
    save_every = getattr(args, "save_every", 0)
    mixed = args.precision == 16
    scaler = torch.cuda.amp.GradScaler(enabled=mixed)
    torch.cuda.reset_peak_memory_stats()
    metrics = []
    skipped = 0
    for step in range(1, args.steps + 1):
        started = time.perf_counter()
        crop = {key: value.to(model.device) for key, value in next(batches).items()}
        batch = upstream_batch(model, crop)
        lamp, dark = region_masks(crop["bg"], crop["rain_mask"])
        gate = lamp_gate(lamp) if stage2 else None
        r_gate = rain_halo_gate(crop["rain_mask"]) if stage2 else None
        objective = partial(adapter_losses, model, args, stage2, crop, lamp, dark)
        rate = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=mixed):
            z, c = model.get_input(batch, model.first_stage_key)
            guide = crop["z_gdm"] if stage2 else training_guide(model.gdm, batch)
            cond = {"c_concat": [c], "c_crossattn": [guide]}
            with use_adapters(model, stage1, stage2_adapter, gate, rain_gate=r_gate), temporary_method(model, "p_losses", objective):
                loss, components = model(z, cond)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite Stage {'2' if stage2 else '1'} loss at step {step}")
        previous_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        update_skipped = scaler.get_scale() < previous_scale
        skipped += update_skipped
        if scheduler is not None and not update_skipped:
            scheduler.step()
        values = {name: value.item() for name, value in components.items()}
        if scheduler is not None:
            values["lr"] = rate
        torch.cuda.synchronize()
        metrics.append(dict(values, sec_per_step=time.perf_counter() - started))
        if save_every and step % save_every == 0:
            save_torch(args.out_dir / f"{prefix}_adapter_step{step:05d}.pt",
                       {key: value.detach().cpu() for key, value in trained.state_dict().items()})
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"Step {step}/{args.steps}: loss={values['loss']:.5f}", flush=True)

    if skipped == args.steps:
        raise ValueError("AMP skipped every optimizer update")
    save_torch(args.out_dir / f"{prefix}_adapter.pt",
               {key: value.detach().cpu() for key, value in trained.state_dict().items()})
    save_json(args.out_dir / f"{prefix}_train_metrics.json", {
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "seed": args.seed,
        "precision": args.precision, "steps": args.steps, "optimizer_steps": args.steps - skipped,
        "amp_skipped_steps": skipped, "x0_max_t": args.x0_max_t,
        "peak_cuda_memory_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 1024 ** 2,
        "mean_sec_per_step": sum(row["sec_per_step"] for row in metrics) / len(metrics),
        "loss_weights": {key: value for key, value in vars(args).items() if key.startswith("w_")},
        "history": metrics,
    })


def evaluation_metrics(pred, bg, rain_mask, gt=None):
    pred, bg = unit_rgb(pred), unit_rgb(bg)
    rain_mask = rain_mask.bool()
    y_pred, y_bg = luminance(pred), luminance(bg)
    residual = pred - bg
    drift = y_pred - y_bg
    dark = (y_bg <= 32 / 255) & ~rain_mask
    lamp = y_bg >= 184 / 255
    chroma = (chromaticity(pred, y_pred) - chromaticity(bg, y_bg)).abs()
    high_pass = (residual - low_pass(residual)).abs()

    def mean(values, mask):
        return masked_mean(values, mask).item() if mask.any() else None

    mse = mean(residual.square(), ~rain_mask)
    metrics = {
        "dark_luma_drift_median": torch.quantile(drift[dark], 0.5).item() if dark.any() else None,
        "dark_luma_drift_mae": mean(drift.abs(), dark),
        "lamp_luma_mae": mean(drift.abs(), lamp),
        "lamp_chroma_mae": mean(chroma, lamp),
        "rain_detail_energy": mean(high_pass, rain_mask),
        "nonrain_psnr": -10.0 * math.log10(mse) if mse else ("inf" if mse == 0 else None),
        "dark_pixels": dark.sum().item(), "lamp_pixels": lamp.sum().item(),
        "rain_pixels": rain_mask.sum().item(),
    }
    if gt is not None:
        metrics["rain_gt_mae"] = mean((pred - unit_rgb(gt)).abs(), rain_mask)
    return metrics


def intensity_masks(paths):
    if len(paths) == 3 and all(path.is_file() for path in paths):
        return dict(zip(INTENSITIES, paths))
    if len(paths) == 4 and all(path.is_file() for path in paths):
        return dict(zip((10, 25, 50, 100), paths))
    if len(paths) != 1 or not paths[0].is_dir():
        raise ValueError("--rain-masks expects a directory or files ordered 10mm, [25mm,] 50mm, 100mm")
    matches = {intensity: [] for intensity in (10, 25, 50, 100)}
    for path in paths[0].rglob("*"):
        if not path.is_file() or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"):
            continue
        found = re.search(r"(?<!\d)(10|25|50|100)\s*mm(?![a-z0-9])", str(path.relative_to(paths[0])).lower())
        if found:
            matches[int(found.group(1))].append(path)
    if any(len(matches[intensity]) != 1 for intensity in INTENSITIES):
        raise ValueError("Pass exactly one mask for each of 10mm, 50mm and 100mm")
    return {intensity: files[0] for intensity, files in matches.items() if len(files) == 1}


def evaluation_crops(args):
    masks = intensity_masks(args.rain_masks)
    for name in REAL_SCENES:
        path = args.real_scenes_dir / name
        with Image.open(path) as image:
            box = crop_box(image.size)
            bg = rgb_tensor(image.crop(box))
        for intensity, mask_path in masks.items():
            with Image.open(mask_path) as image:
                mask = (image.convert("RGBA").getchannel("A")
                        if "A" in image.getbands() or "transparency" in image.info else image.convert("RGB").getchannel("R"))
                width, height = mask.size
                x, y = (width - TILE) // 2, (height - TILE) // 2
                mask = mask.crop((x, y, x + TILE, y + TILE))
            crop = {"bg": bg, "gt": bg, "rain_layer": rgb_tensor(mask), "rain_mask": rain_tensor(mask)}
            yield {"id": f"{path.stem}_{intensity}mm", "source": "real", "background": str(path),
                   "rain_mask": str(mask_path), "intensity": str(intensity), "crop_origin": box[:2]}, crop
    if args.val_json is not None:
        scene_filter = getattr(args, "scene_filter", "japanesestreet")
        night_only = getattr(args, "val_night_only", None)
        if night_only is None:
            night_only = scene_key(scene_filter) == "japanesestreet"
        rows = read_pairs(args.val_json, scene_filter, night_only=night_only)
        for index, row in enumerate(rows[:args.max_val_samples]):
            crop, origin = load_pair(row, args.data_root)
            yield {"id": f"hri_{index:05d}", "source": "hri", "background": row["background"],
                   "ground_truth": row["rainy_image"], "intensity": str(row["intensity"]),
                   "crop_origin": origin}, crop


def prediction_image(tensor):
    rgb = (unit_rgb(tensor[0]).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(rgb)


def comparison_grid(path, bg, predictions):
    width, inset_size = 256, 96
    columns = [("Original", bg)] + [(ARMS[arm][1], pred) for arm, pred in predictions.items()
                                     if arm != "Stage2_zero_guide" or len(predictions) == 1]
    luma = luminance(unit_rgb(bg))
    local_luma = F.avg_pool2d(luma, 17, stride=1, padding=8, count_include_pad=False)
    lamp = local_luma.flatten().argmax().item()
    dark = local_luma[..., :TILE // 2, :].flatten().argmin().item()
    canvas = Image.new("RGB", (width * len(columns), 28 + width + 2 * (22 + inset_size)), "#151515")
    draw = ImageDraw.Draw(canvas)
    for index, (label, tensor) in enumerate(columns):
        x = index * width
        image = prediction_image(tensor)
        draw.text((x + 10, 8), label, fill="white")
        canvas.paste(image.resize((width, width)), (x, 28))
        for row, (title, point) in enumerate((("Bright lamp", lamp), ("Dark sky", dark))):
            top, left = divmod(point, TILE)
            top, left = (max(0, min(TILE - 64, v - 32)) for v in (top, left))
            inset = image.crop((left, top, left + 64, top + 64)).resize((inset_size, inset_size))
            y = 28 + width + row * (22 + inset_size)
            draw.text((x + 10, y + 5), title, fill="white")
            canvas.paste(inset, (x + (width - inset_size) // 2, y + 22))
    write_atomic(path, lambda temp: canvas.save(temp, format="PNG"))


@torch.no_grad()
def evaluate(model, args, source):
    from ldm.models.diffusion.ddim import DDIMSampler

    stage1 = stage2 = None
    if any(arm.startswith("Stage") for arm in args.arms):
        stage1 = load_adapter(Stage1IllumAdapter(), args.stage1_ckpt, model.device)
    if any(arm.startswith("Stage2") for arm in args.arms):
        stage2 = load_adapter(Stage2GDMDecoupleAdapter(), args.stage2_ckpt, model.device)
    sampler = DDIMSampler(model)
    eval_seeds = getattr(args, "eval_seeds", None)
    seeds = eval_seeds or [args.seed]
    save_raw_dir = getattr(args, "save_raw_dir", None)
    seed_samples = {seed: [] for seed in seeds}
    for info, crop in evaluation_crops(args):
        batch = upstream_batch(model, crop)
        lamp, _ = region_masks(crop["bg"], crop["rain_mask"])
        gate = lamp_gate(lamp).to(model.device)
        r_gate = rain_halo_gate(crop["rain_mask"]).to(model.device)
        for index, seed in enumerate(seeds):
            with torch.cuda.amp.autocast(enabled=args.precision == 16):
                guide = sample_guide(model, batch, seed)
                if index == 0:
                    _, concat = model.get_input(batch, model.first_stage_key)
            cond = {"c_concat": [concat], "c_crossattn": [guide]}
            predictions, per_arm = {}, {}
            gt = crop["gt"] if info["source"] == "hri" else None
            for arm in args.arms:
                eta = ARMS[arm][0]
                first = stage1 if arm.startswith("Stage") else None
                second = stage2 if arm.startswith("Stage2") else None
                zero_guide = arm == "Stage2_zero_guide"
                with sampling_seed(model.device, (seed + 1) % (2 ** 32)), \
                        use_adapters(model, first, second, gate, zero_guide, rain_gate=r_gate), \
                        torch.cuda.amp.autocast(enabled=args.precision == 16):
                    z, _ = sampler.sample(args.ddim_steps, 1, (3, LATENT, LATENT), cond, eta=eta, verbose=False)
                    pred = model.decode_first_stage(z).float().cpu()
                if not torch.isfinite(pred).all():
                    raise ValueError(f"Nonfinite prediction for {info['id']} / {arm} / seed {seed}")
                pred.clamp_(-1.0, 1.0)
                predictions[arm] = pred
                per_arm[arm] = dict(evaluation_metrics(pred, crop["bg"], crop["rain_mask"], gt), ddim_eta=eta)
            guide_diff = None
            if {"Stage2", "Stage2_zero_guide"} <= predictions.keys() and crop["rain_mask"].any():
                diff = (unit_rgb(predictions["Stage2"]) - unit_rgb(predictions["Stage2_zero_guide"])).abs()
                guide_diff = masked_mean(diff, crop["rain_mask"]).item()
            record = dict(info, arms=per_arm, stage2_vs_zero_guide_rain_diff=guide_diff)
            if index == 0:
                grid = f"{info['id']}.png"
                comparison_grid(args.out_dir / grid, crop["bg"], predictions)
                record["comparison_png"] = grid
                if save_raw_dir is not None:
                    for arm, pred in predictions.items():
                        path = save_raw_dir / f"{info['id']}_{arm}.png"
                        image = prediction_image(pred)
                        write_atomic(path, lambda temp: image.save(temp, format="PNG"))
            seed_samples[seed].append(record)
        print(f"Evaluated {info['id']}", flush=True)

    report = {"precision": args.precision, "ddim_steps": args.ddim_steps, "guide": source}
    if eval_seeds is None:
        samples = seed_samples[args.seed]
        report.update(seed=args.seed, hrig_seed=(args.seed + 1) % (2 ** 32), samples=samples,
                      by_intensity=legacy_intensity_summary(samples, args.arms))
    else:
        report.update(eval_seeds=seeds, per_seed={
            seed: dict(seed=seed, hrig_seed=(seed + 1) % (2 ** 32), samples=records,
                       **summarize_seeds([records], args.arms))
            for seed, records in seed_samples.items()
        }, **summarize_seeds(seed_samples.values(), args.arms))
    save_json(args.out_dir / "ablation_metrics.json", report)


def legacy_intensity_summary(samples, arms):
    groups = {}
    for record in samples:
        groups.setdefault(record["source"], {}).setdefault(record["intensity"], []).append(record)
    by_intensity = {}
    for kind, intensities in groups.items():
        by_intensity[kind] = {}
        for intensity, records in intensities.items():
            by_intensity[kind][intensity] = {
                "samples": len(records),
                "rain_detail_energy": {arm: mean_present(record["arms"][arm]["rain_detail_energy"]
                                                         for record in records) for arm in arms},
                GUIDE_DIFF: mean_present(record[GUIDE_DIFF] for record in records),
            }
    return by_intensity


def mean_present(values):
    available = [value for value in values if value is not None]
    if "inf" in available:
        return "inf"
    return sum(available) / len(available) if available else None


def seed_stats(values):
    available = [value for value in values if value is not None]
    # Average samples within each seed first, then report the sample standard deviation across seeds.
    mean = mean_present(available)
    if mean is None:
        std = None
    elif len(available) == 1 or all(value == mean for value in available):
        std = 0.0
    else:
        std = "inf" if mean == "inf" else statistics.stdev(available)
    return {"mean": mean, "std": std}


def summarize_seeds(seed_samples, arms):
    sources, bins = {}, {}
    for index, samples in enumerate(seed_samples):
        for record in samples:
            source, intensity = record["source"], record["intensity"]
            sources.setdefault(source, {}).setdefault(index, []).append(record)
            bins.setdefault(source, {}).setdefault(intensity, {}).setdefault(index, []).append(record)

    def summary(groups, source):
        metrics = CORE_METRICS if source == "hri" else CORE_METRICS[:-1]
        return {
            "samples": len(next(iter(groups.values()))),
            **{key: {arm: seed_stats(mean_present(row["arms"][arm].get(key) for row in records)
                                     for records in groups.values()) for arm in arms}
               for key in metrics},
            GUIDE_DIFF: seed_stats(mean_present(row[GUIDE_DIFF] for row in records) for records in groups.values()),
        }

    overall = {}
    for source, groups in sources.items():
        values = summary(groups, source)
        overall[source] = {
            "samples": values.pop("samples"),
            GUIDE_DIFF: values.pop(GUIDE_DIFF),
            "arms": {arm: {key: by_arm[arm] for key, by_arm in values.items()} for arm in arms},
        }
    return {"overall": overall, "by_intensity": {
        source: {intensity: summary(groups, source) for intensity, groups in intensities.items()}
        for source, intensities in bins.items()
    }}


def parse_args(common, argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate frozen-HRIGNet nighttime adapters on one CUDA GPU.")
    parser.add_argument("--mode", required=True, choices=("train-stage1", "cache-gdm", "train-stage2", "eval"))
    parser.add_argument("--hrig-repo", type=Path, default=Path.cwd())
    parser.add_argument("--hrig-config", type=Path, default=common.HRIG_CONFIG)
    for flag in ("hrig-ckpt", "gdm-ckpt", "vq-ckpt"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("data-root", "train-json", "val-json", "real-scenes-dir", "stage1-ckpt", "stage2-ckpt"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--rain-masks", type=Path, nargs="+", metavar="PATH")
    parser.add_argument("--out-dir", "--output-dir", type=Path, default=Path("night_illum_ablation"))
    parser.add_argument("--cache-dir", type=Path, default=Path("night_illum_gdm_cache"))
    parser.add_argument("--scene-filter", default="japanesestreet", help="Comma-separated HRI scenes or all")
    val_night = parser.add_mutually_exclusive_group()
    val_night.add_argument("--val-night-only", action="store_true",
                           help="Apply the time-of-day filter to HRI validation scenes.")
    val_night.add_argument("--no-val-night-only", action="store_false", dest="val_night_only")
    parser.set_defaults(val_night_only=None)
    parser.add_argument("--crop-mode", choices=("fixed", "random"), default="random")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--num-crops", type=int, default=48)
    parser.add_argument("--x0-max-t", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seeds", type=int, nargs="+",
                        help="Report per-seed scores and mean/sample standard deviation across seeds.")
    parser.add_argument("--save-raw-dir", type=Path)
    parser.add_argument("--precision", type=int, choices=(16, 32), default=16)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
    for name, default in (("lamp", 0.25), ("amb", 0.35), ("rain", 0.30), ("amb-s2", 0.20), ("lamp-s2", 0.15)):
        parser.add_argument("--w-" + name, type=float, default=default)
    args = parser.parse_args(argv)
    if min(args.steps, args.num_crops, args.ddim_steps) < 1 or args.x0_max_t < 0:
        parser.error("Step and crop counts must be positive and --x0-max-t must be nonnegative")
    if args.max_val_samples is not None and args.max_val_samples < 1:
        parser.error("--max-val-samples must be positive")
    if args.save_every < 0:
        parser.error("--save-every must be nonnegative")
    if any(not 0 <= seed < 2 ** 32 for seed in [args.seed, *(args.eval_seeds or [])]) \
            or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use a seed in [0, 2^32) and a positive, finite learning rate")
    if args.eval_seeds and len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error("--eval-seeds must be distinct")
    if any(not math.isfinite(value) or value < 0 for key, value in vars(args).items() if key.startswith("w_")):
        parser.error("Loss weights must be finite and nonnegative")
    if args.mode in ("train-stage1", "cache-gdm") and args.train_json is None:
        parser.error(f"--train-json is required for {args.mode}")
    if args.mode == "eval" and (args.real_scenes_dir is None or not args.rain_masks):
        parser.error("--real-scenes-dir and --rain-masks are required for eval")
    args.stage1_ckpt = args.stage1_ckpt or args.out_dir / "stage1_adapter.pt"
    args.stage2_ckpt = args.stage2_ckpt or args.out_dir / "stage2_adapter.pt"
    required = [args.hrig_ckpt, args.gdm_ckpt, args.vq_ckpt, args.train_json, args.val_json]
    if args.mode == "train-stage2":
        required.extend((args.stage1_ckpt, args.cache_dir / "index.json"))
    if args.mode == "eval":
        args.arms = [arm for arm in ARMS if arm in args.arms]
        if any(arm.startswith("Stage") for arm in args.arms):
            required.append(args.stage1_ckpt)
        if any(arm.startswith("Stage2") for arm in args.arms):
            required.append(args.stage2_ckpt)
    for path in required:
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    manifest = args.val_json if args.mode == "eval" else args.train_json
    if manifest is not None and args.data_root is None:
        args.data_root = manifest.resolve().parent
    return args


def main():
    sys.dont_write_bytecode = True
    common = importlib.import_module("06_bench_train_3090")
    args = parse_args(common)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the ablation pipeline")
        torch.cuda.set_device(0)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.benchmark = False
        repo = common.repo_path(args.hrig_repo)
        config = repo / args.hrig_config
        source = guide_source(args, config)
        model, _ = common.load_model(torch, repo, config, "hrig", args.hrig_ckpt, args.vq_ckpt, args.gdm_ckpt)
        if model.parameterization != "eps" or model.conditioning_key != "hybrid" or model.shorten_cond_schedule:
            raise ValueError("Expected the 512px hybrid HRIGNet epsilon model with unshortened conditioning")
        if args.mode == "eval" and (args.ddim_steps >= model.num_timesteps
                                   or model.num_timesteps % args.ddim_steps):
            raise ValueError("--ddim-steps must divide the HRIG diffusion timesteps and be smaller than them")
        if args.mode in ("cache-gdm", "eval") and (
            GDM_STEPS >= model.gdm.num_timesteps or model.gdm.num_timesteps % GDM_STEPS
        ):
            raise ValueError("GDM diffusion timesteps must be divisible by 20 and greater than 20")
        if args.precision == 16:
            common.preserve_checkpoint_autocast(torch)
        model.requires_grad_(False).eval().to("cuda")
        with frozen_ema(model) if args.mode != "cache-gdm" else nullcontext(), \
                frozen_ema(model.gdm) if args.mode != "train-stage2" else nullcontext():
            if args.mode == "cache-gdm":
                cache_gdm(model, args, source)
            elif args.mode == "eval":
                evaluate(model, args, source)
            else:
                train(model, args, source, stage2=args.mode == "train-stage2")
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
