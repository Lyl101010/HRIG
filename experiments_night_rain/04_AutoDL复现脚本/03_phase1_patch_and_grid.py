import argparse
import ast
import json
import os
import re
import shutil
import textwrap
from pathlib import Path
from tempfile import NamedTemporaryFile


PREDICT_MARKER = "# Phase 1 inference patch"
LOADER_MARKER = "# Phase 1 Pillow compatibility"
METRICS = r'''
# Phase 1 inference patch
def phase1_start_image():
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def phase1_finish_image(path, started):
    peak_mib = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    run_metrics[os.path.basename(path)] = {
        "latency_seconds": time.perf_counter() - started,
        "peak_cuda_memory_mib": peak_mib,
        "seed": opt.seed,
        "steps": opt.steps,
    }
    temporary = metrics_path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(run_metrics, stream, indent=2)
    os.replace(temporary, metrics_path)


def phase1_output_path(batch, index):
    background = os.path.splitext(os.path.basename(batch["background_path"][index]))[0]
    rain = os.path.splitext(os.path.basename(batch["rain_layer_path"][index]))[0]
    filename = "{}_{}_{}_{}.jpg".format(batch["intensity"][index], batch["wind"][index],
                                       background, rain)
    return os.path.join(outdir, filename)


'''
RESIZE_PREDICTOR = '''
def predict_from_real_resize(dataLoader):
    for batch in tqdm(dataLoader):
        for index in range(len(batch["background_path"])):
            outpath = phase1_output_path(batch, index)
            started = phase1_start_image()
            sample = {key: value[index:index + 1] for key, value in batch.items()}
            prediction = model.get_samples(sample, 1, ddim_steps=opt.steps)
            prediction = torch.clamp((prediction + 1.0) / 2.0, min=0.0, max=1.0)
            image = prediction[0].cpu().numpy().transpose(1, 2, 0) * 255
            Image.fromarray(image.astype(np.uint8)).save(outpath)
            phase1_finish_image(outpath, started)


'''


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unsupported HRIGNet snapshot near {!r}".format(old.splitlines()[0]))
    return source.replace(old, new, 1)


def patch_predictor(source):
    ast.parse(source)
    if PREDICT_MARKER in source.splitlines():
        return source
    source = re.sub(r"(?m)^import ipdb[ \t]*\n", "", source)
    source = replace_once(source, "def get_parser(**parser_kwargs):",
                          "import json\nimport random\nimport time\n\n\ndef get_parser(**parser_kwargs):")
    source = replace_once(source, "    return parser\n",
                          '    parser.add_argument("--seed", type=int, default=42)\n    return parser\n')
    source = replace_once(source, "    opt, unknown = parser.parse_known_args()\n", textwrap.indent(
        "opt, unknown = parser.parse_known_args()\n"
        "random.seed(opt.seed)\n"
        "np.random.seed(opt.seed)\n"
        "torch.manual_seed(opt.seed)\n"
        "if torch.cuda.is_available():\n"
        "    torch.cuda.manual_seed_all(opt.seed)\n", "    "))
    source = replace_once(source, "    if opt.resume:\n",
                          "    if opt.resume:\n        opt.resume = os.path.normpath(opt.resume)\n")
    source = replace_once(source, textwrap.indent(
        'paths = opt.resume.split("/")\n'
        '# idx = len(paths)-paths[::-1].index("logs")+1\n'
        '# logdir = "/".join(paths[:idx])\n'
        'logdir = "/".join(paths[:-2])\n'
        'ckpt = opt.resume\n', "            "),
        '            ckpt = opt.resume\n'
        '            parent = os.path.dirname(os.path.abspath(ckpt))\n'
        '            logdir = os.path.dirname(parent) if os.path.basename(parent) == "checkpoints" else parent\n'
        '            opt.ckpt = os.path.splitext(os.path.basename(ckpt))[0]\n')
    source = replace_once(source, '            logdir = opt.resume.rstrip("/")\n'
                          '            ckpt = os.path.join(logdir, "checkpoints", "last.ckpt")\n',
                          '            logdir = opt.resume\n'
                          '            ckpt = os.path.join(logdir, "checkpoints", opt.ckpt + ".ckpt")\n')
    source = replace_once(source, '        _tmp = logdir.split("/")\n        nowname = _tmp[-1]\n',
                          '        nowname = os.path.basename(logdir)\n')
    source = replace_once(source, 'os.path.join(opt.resume,"configs",opt.pred)',
                          'os.path.join(cfgdir, opt.pred)')
    source = replace_once(source, '        config.data = config_pred.data\n',
                          '        config.data = config_pred.data\n'
                          '    if opt.data_root:\n'
                          '        config.data.params.validation.params.data_root = opt.data_root\n'
                          '    if opt.data_json:\n'
                          '        config.data.params.validation.params.json_file = opt.data_json\n')
    source = replace_once(source, '    model.load_state_dict(torch.load(os.path.join(ckptdir,opt.ckpt+".ckpt"),map_location=device)',
                          '    checkpoint = opt.resume_from_checkpoint if opt.resume else os.path.join(ckptdir, opt.ckpt + ".ckpt")\n'
                          '    model.load_state_dict(torch.load(checkpoint, map_location=device)')
    source = replace_once(source, '    print("Restored from "+os.path.join(ckptdir,opt.ckpt+".ckpt"))\n',
                          '    print("Restored from " + checkpoint)\n')
    source = replace_once(source, "    model = model.to(device)\n",
                          "    model = model.to(device)\n    model.eval()\n")
    source = replace_once(source, "    os.makedirs(outdir, exist_ok=True)\n",
                          "    os.makedirs(outdir, exist_ok=True)\n"
                          '    metrics_path = os.path.join(outdir, "run_metrics.json")\n'
                          "    run_metrics = {}\n"
                          "    if os.path.isfile(metrics_path):\n"
                          '        with open(metrics_path, encoding="utf-8") as stream:\n'
                          "            run_metrics = json.load(stream)\n")

    # Keep the tiled inference implementation and replace only its per-image I/O.
    start = source.index("def predict_from_real_resize(dataLoader):")
    end = source.index("def loadImgRGB(path):", start)
    source = source[:start] + METRICS.lstrip("\n") + RESIZE_PREDICTOR.lstrip("\n") + source[end:]
    start = source.index('        for index in range(batch_size):\n', source.index("def predict_from_real_crop("))
    end = source.index("            background = loadImgRGB", start)
    source = source[:start] + (
        '        for index in range(len(batch["background_path"])):\n'
        "            outpath = phase1_output_path(batch, index)\n"
        "            if os.path.exists(outpath):\n"
        "                continue\n"
        "            started = phase1_start_image()\n\n"
    ) + source[end:]
    source = replace_once(source, '            rain_layer = loadImgRGB(batch["rain_layer_path"][index])\n',
                          '            rain_layer = loadImgRGB(batch["rain_layer_path"][index])\n'
                          '            if rain_layer.shape[:2] != (patch_size, patch_size):\n'
                          '                resampling = getattr(Image, "Resampling", Image)\n'
                          '                rain_layer = np.array(Image.fromarray(rain_layer).resize(\n'
                          '                    (patch_size, patch_size), resampling.BICUBIC))\n')
    source = replace_once(source, "            Image.fromarray(rainy_image.astype(np.uint8)).save(outpath)\n",
                          "            Image.fromarray(rainy_image.astype(np.uint8)).save(outpath)\n"
                          "            phase1_finish_image(outpath, started)\n")
    ast.parse(source)
    return source


def patch_loader(source):
    ast.parse(source)
    if LOADER_MARKER in source.splitlines():
        return source
    source = re.sub(r"(?m)^import ipdb[ \t]*\n", "", source)
    source = replace_once(source, "class RainBlenderReal(Dataset):",
                          LOADER_MARKER + '\nRESAMPLING = getattr(PIL.Image, "Resampling", PIL.Image)\n\n\n'
                          "class RainBlenderReal(Dataset):")
    # Pillow's legacy LINEAR is an alias for BILINEAR.
    for mode in ("LINEAR", "BILINEAR", "BICUBIC", "LANCZOS"):
        source = replace_once(source, "PIL.Image." + mode,
                              "RESAMPLING." + ("BILINEAR" if mode == "LINEAR" else mode))
    ast.parse(source)
    return source


def patch_config(source, gdm, vq):
    model = ("model", "params")
    guide = model + ("gdm_config", "params")
    first_stage = ("first_stage_config", "params", "ckpt_path")
    updates = {guide + ("ckpt_path",): gdm, model + first_stage: vq, guide + first_stage: vq}
    found = set()
    ancestry = []
    lines = source.splitlines(keepends=True)
    for index, line in enumerate(lines):
        field = re.match(r"^( *)([A-Za-z_]\w*):([^\n]*)(\n?)$", line)
        if not field:
            continue
        indent, key, value, newline = field.groups()
        while ancestry and ancestry[-1][0] >= len(indent):
            ancestry.pop()
        ancestry.append((len(indent), key))
        path = tuple(name for _, name in ancestry)
        if path not in updates:
            continue
        if path in found:
            raise ValueError("Duplicate HRIG config key: " + ".".join(path))
        scalar = re.fullmatch(r'''\s*(?:"(?:[^"\\]|\\.)*"|'(?:[^']|'')*'|[^#]*?)(\s+#.*)?\s*''', value)
        comment = scalar.group(1) if scalar and scalar.group(1) else ""
        lines[index] = "{}{}: {}{}{}".format(indent, key, json.dumps(str(updates[path]), ensure_ascii=False),
                                              comment, newline)
        found.add(path)
    if found != updates.keys():
        missing = sorted(".".join(path) for path in updates.keys() - found)
        raise ValueError("Missing HRIG config fields: " + ", ".join(missing))
    return "".join(lines)


def patch_hrig(args):
    jobs = [(args.predict_real, patch_predictor)]
    if args.rain_real:
        jobs.append((args.rain_real, patch_loader))
    if args.config:
        jobs.append((args.config, lambda source: patch_config(source, args.gdm_ckpt, args.vq_ckpt)))

    edits = []
    paths = set()
    for path, transform in jobs:
        path = path.resolve()
        if path in paths:
            raise ValueError("Patch inputs must be distinct: {}".format(path))
        paths.add(path)
        original = path.read_bytes()
        newline = "\r\n" if b"\r\n" in original else "\n"
        source = original.decode("utf-8-sig").replace("\r\n", "\n")
        changed = transform(source)
        if changed != source:
            encoding = "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"
            edits.append((path, original, changed.replace("\n", newline).encode(encoding)))

    for path, original, changed in edits:
        backup = path.with_name(path.name + ".bak")
        try:
            with backup.open("xb") as stream:
                stream.write(original)
        except FileExistsError:
            pass
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(changed)
        try:
            shutil.copymode(path, temporary)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()


def bright_regions(original):
    import numpy as np
    from PIL import Image, ImageFilter

    luminance = original.convert("L")
    luminance.thumbnail((640, 640), getattr(Image, "Resampling", Image).BICUBIC)
    scores = np.array(luminance.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32)
    height, width = scores.shape
    crop_width, crop_height = max(1, width // 6), max(1, height // 5)
    regions = []
    for _ in range(2):
        if not np.isfinite(scores).any():
            break
        y, x = np.unravel_index(scores.argmax(), scores.shape)
        left = min(max(0, x - crop_width // 2), width - crop_width)
        top = min(max(0, y - crop_height // 2), height - crop_height)
        right, bottom = left + crop_width, top + crop_height
        regions.append((left / width, top / height, right / width, bottom / height))
        scores[max(0, top - crop_height // 2):bottom + crop_height // 2,
               max(0, left - crop_width // 2):right + crop_width // 2] = -np.inf
    return regions


def comparison(original, mask, generated, baseline=None, baseline_label="Baseline"):
    from PIL import Image, ImageDraw, ImageOps

    margin, gap, label_height = 16, 12, 24
    overview_width, overview_height = 320, 220
    zoom_width, zoom_height, zoom_gap = 144, 95, 6
    panels = [("Original", original)]
    if baseline is not None:
        panels.append((baseline_label, baseline))
    panels.extend([("Rain Mask", mask), ("HRIGNet", generated)])

    zoom_cols = [("Original", original)]
    if baseline is not None:
        zoom_cols.append((baseline_label, baseline))
    zoom_cols.append(("HRIGNet", generated))

    width = (2 * margin + len(panels) * (overview_width + gap)
             + len(zoom_cols) * zoom_width + (len(zoom_cols) - 1) * zoom_gap)
    height = 2 * margin + label_height + overview_height
    canvas = Image.new("RGB", (width, height), "#151a21")
    draw = ImageDraw.Draw(canvas)
    resampling = getattr(Image, "Resampling", Image)
    for index, (label, image) in enumerate(panels):
        x = margin + index * (overview_width + gap)
        draw.text((x, margin), label, fill="#eef2f6")
        panel = ImageOps.pad(image, (overview_width, overview_height), method=resampling.LANCZOS,
                             color="#0b0e13")
        canvas.paste(panel, (x, margin + label_height))

    zoom_x = margin + len(panels) * (overview_width + gap)
    draw.text((zoom_x, margin), "Bright-region zooms", fill="#eef2f6")
    regions = bright_regions(original)
    for column, (label, image) in enumerate(zoom_cols):
        x = zoom_x + column * (zoom_width + zoom_gap)
        draw.text((x, margin + label_height), label, fill="#b7c3ce")
        for row, box in enumerate(regions):
            crop = image.crop(tuple(round(coord * scale) for coord, scale in
                                    zip(box, (image.width, image.height, image.width, image.height))))
            panel = ImageOps.pad(crop, (zoom_width, zoom_height), method=resampling.LANCZOS,
                                 color="#0b0e13")
            y = margin + label_height + 18 + row * (zoom_height + zoom_gap)
            canvas.paste(panel, (x, y))
            draw.text((x + 5, y + 4), str(row + 1), fill="white", stroke_width=2, stroke_fill="black")
    return canvas


def find_baseline(baseline_dir, background_stem):
    if baseline_dir is None:
        return None
    candidates = [background_stem]
    stripped = re.sub(r"^\d{3}_", "", background_stem)
    if stripped != background_stem:
        candidates.append(stripped)
    for stem in candidates:
        for ext in (".png", ".jpg", ".jpeg"):
            path = baseline_dir / (stem + ext)
            if path.is_file():
                return path
    return None


def make_grid(args):
    from PIL import Image

    records = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for record in records:
        background = Path(record["background"])
        rain = Path(record["rainy_image"])
        name = "{}_{}_{}_{}".format(record["intensity"], record["wind"], background.stem, rain.stem)
        prediction = args.pred_dir / (name + ".jpg")
        if not prediction.is_file():
            continue
        baseline_path = find_baseline(args.baseline_dir, background.stem)
        with Image.open(args.data_root / background) as original, \
                Image.open(args.data_root / record["rain_mask"]) as mask, \
                Image.open(prediction) as generated:
            if baseline_path is not None:
                with Image.open(baseline_path) as base_img:
                    grid = comparison(original.convert("RGB"), mask.convert("RGB"),
                                      generated.convert("RGB"), base_img.convert("RGB"),
                                      baseline_label=args.baseline_label)
            else:
                grid = comparison(original.convert("RGB"), mask.convert("RGB"), generated.convert("RGB"))
            grid.save(args.output_dir / (name + ".png"))
        written += 1
        if written == args.max_images:
            break
    if not written:
        raise ValueError("No matching generated JPEGs in {}".format(args.pred_dir))
    print("Wrote {} comparison PNG(s)".format(written))


def main():
    parser = argparse.ArgumentParser(description="Patch HRIGNet inference or build Phase 1 grids.")
    commands = parser.add_subparsers(dest="command", required=True)
    patch = commands.add_parser("patch-hrig")
    patch.add_argument("--predict-real", type=Path, required=True)
    patch.add_argument("--rain-real", type=Path)
    patch.add_argument("--config", type=Path)
    patch.add_argument("--gdm-ckpt", type=Path)
    patch.add_argument("--vq-ckpt", type=Path)
    grid = commands.add_parser("make-grid")
    for flag in ("--manifest", "--data-root", "--pred-dir", "--output-dir"):
        grid.add_argument(flag, type=Path, required=True)
    grid.add_argument("--baseline-dir", type=Path)
    grid.add_argument("--baseline-label", type=str, default="IntrinsicWeather")
    grid.add_argument("--max-images", type=int, default=30)
    args = parser.parse_args()
    try:
        if args.command == "patch-hrig":
            if any((args.config, args.gdm_ckpt, args.vq_ckpt)) and not all(
                    (args.config, args.gdm_ckpt, args.vq_ckpt)):
                patch.error("--config, --gdm-ckpt, and --vq-ckpt must be supplied together")
            patch_hrig(args)
        else:
            if args.max_images < 1:
                grid.error("--max-images must be positive")
            make_grid(args)
    except (OSError, ValueError, KeyError, SyntaxError) as exc:
        parser.exit(1, "{}\n".format(exc))


if __name__ == "__main__":
    main()
