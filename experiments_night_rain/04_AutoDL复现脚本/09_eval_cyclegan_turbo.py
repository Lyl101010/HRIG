import argparse
import importlib
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageOps


SD_TURBO = "stabilityai/sd-turbo"
DIRECTIONS = {"clear_to_rainy": "a2b", "rainy_to_clear": "b2a",
              "day_to_night": "a2b", "night_to_day": "b2a"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
HEADER = 28
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def prepare_image(path, size):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if min(image.size) < size:
        return ImageOps.fit(image, (size, size), method=LANCZOS)
    left, top = (image.width - size) // 2, (image.height - size) // 2
    return image.crop((left, top, left + size, top + size))


def illumination_metrics(prediction, background):
    pred = np.asarray(prediction, dtype=np.float32) / 255
    bg = np.asarray(background, dtype=np.float32) / 255
    weights = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
    y_pred = (pred * weights).sum(axis=-1)
    y_bg = (bg * weights).sum(axis=-1)
    drift = y_pred - y_bg
    dark = y_bg <= 32 / 255
    lamp = y_bg >= 184 / 255
    chroma = np.abs(pred[lamp] / (y_pred[lamp, None] + 0.05) - bg[lamp] / (y_bg[lamp, None] + 0.05))
    return {
        "dark_luma_drift_mae": float(np.abs(drift[dark]).mean()) if dark.any() else None,
        "dark_luma_drift_median": float(np.median(drift[dark])) if dark.any() else None,
        "lamp_luma_mae": float(np.abs(drift[lamp]).mean()) if lamp.any() else None,
        "lamp_chroma_mae": float(chroma.mean()) if lamp.any() else None,
    }


def comparison_directory(value):
    label, sep, directory = value.partition("=")
    if not sep or not label.strip() or not directory.strip():
        raise argparse.ArgumentTypeError("Expected LABEL=DIR")
    return label.strip(), Path(directory)


def images_by_stem(directory):
    images = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in images:
                raise ValueError(f"Ambiguous image stem {path.stem!r} in {directory}")
            images[path.stem] = path
    return images


def make_grids(args):
    comparisons = [(label, images_by_stem(directory)) for label, directory in args.compare_dir]
    grid_dir = args.out_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    for path in args.image:
        columns = [("Original", path), ("CycleGAN-Turbo", args.out_dir / "raw" / f"{path.stem}.png")]
        for label, files in comparisons:
            if path.stem not in files:
                raise ValueError(f"{label}: no image with stem {path.stem!r}")
            columns.append((label, files[path.stem]))
        size = args.resize
        grid = Image.new("RGB", (size * len(columns), HEADER + size), "#151515")
        draw = ImageDraw.Draw(grid)
        for index, (label, image) in enumerate(columns):
            x = index * size
            draw.text((x + 8, 7), label, fill="white")
            grid.paste(prepare_image(image, size), (x, HEADER))
        grid.save(grid_dir / f"{path.stem}_compare.png", format="PNG")


def redirect_pretrained(loader, target):
    def from_pretrained(model_path, *args, **kwargs):
        return loader(target if model_path == SD_TURBO else model_path, *args, **kwargs)

    return from_pretrained


def load_cyclegan(args):
    source = args.repo_dir.resolve() / "src"
    if not (source / "cyclegan_turbo.py").is_file():
        raise ValueError(f"img2img-turbo source directory not found: {source}")
    sys.path.insert(0, str(source))
    try:
        upstream = importlib.import_module("cyclegan_turbo")
        from diffusers import DDPMScheduler

        target = args.sd_turbo_path
        if Path(target).exists():
            target = str(Path(target).resolve())
        options = ({"pretrained_path": str(args.pretrained_path.resolve())} if args.pretrained_path else
                   {"pretrained_name": args.pretrained_name, "ckpt_folder": str(args.out_dir / "checkpoints")})
        # Upstream hardcodes the SD-Turbo ID in all five component loaders.
        with ExitStack() as stack:
            if target != SD_TURBO:
                for component in (upstream.AutoTokenizer, upstream.CLIPTextModel,
                                  upstream.AutoencoderKL, upstream.UNet2DConditionModel, DDPMScheduler):
                    stack.enter_context(patch.object(
                        component, "from_pretrained", redirect_pretrained(component.from_pretrained, target)))
            model = upstream.CycleGAN_Turbo(**options)
    finally:
        sys.path.remove(str(source))
    return model.eval()


def infer(args):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CycleGAN-Turbo inference")
    model = load_cyclegan(args)
    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for path in args.image:
        background = prepare_image(path, args.resize)
        pixels = np.array(background, dtype=np.float32)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.no_grad():
            image = torch.from_numpy(pixels).permute(2, 0, 1)[None].to("cuda").div_(127.5).sub_(1)
            output = model(image, direction=DIRECTIONS[args.pretrained_name], caption=args.prompt)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        memory = torch.cuda.max_memory_allocated() / 1024 ** 2
        if not torch.isfinite(output).all():
            raise ValueError(f"Nonfinite prediction for {path}")
        rgb = ((output[0].float() + 1) * 127.5).clamp(0, 255).round().byte().permute(1, 2, 0).cpu().numpy()
        prediction = Image.fromarray(rgb)
        raw = raw_dir / f"{path.stem}.png"
        prediction.save(raw, format="PNG")
        results.append(dict(image=str(path.resolve()), output=str(raw.relative_to(args.out_dir)),
                            seconds=seconds, peak_cuda_memory_mib=memory,
                            **illumination_metrics(prediction, background)))
    metrics = {"pretrained_name": args.pretrained_name, "sd_turbo_path": args.sd_turbo_path,
               "prompt": args.prompt, "resize": args.resize, "images": results}
    (args.out_dir / "cyclegan_turbo_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description="Run CycleGAN-Turbo and compose cross-baseline comparisons.")
    parser.add_argument("--repo-dir", type=Path)
    parser.add_argument("--pretrained-name", choices=tuple(DIRECTIONS), default="clear_to_rainy")
    parser.add_argument("--pretrained-path", type=Path)
    parser.add_argument("--sd-turbo-path", default=SD_TURBO)
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resize", type=int, default=512, help="Center-crop to this size, scaling up if needed.")
    parser.add_argument("--prompt", default="driving in heavy rain")
    parser.add_argument("--compare-dir", type=comparison_directory, action="append", default=[], metavar="LABEL=DIR")
    parser.add_argument("--grid-only", action="store_true")
    args = parser.parse_args(argv)
    if args.resize < 1 or (not args.grid_only and args.resize % 8):
        parser.error("--resize must be positive and a multiple of 8 for GPU inference")
    if len({path.stem.casefold() for path in args.image}) != len(args.image):
        parser.error("Input image stems must be unique")
    if not args.grid_only and args.repo_dir is None:
        parser.error("--repo-dir is required for inference")
    if not args.grid_only and args.pretrained_path is not None and not args.pretrained_path.is_file():
        parser.error(f"Checkpoint not found: {args.pretrained_path}")
    try:
        if not args.grid_only:
            infer(args)
        if args.grid_only or args.compare_dir:
            make_grids(args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
