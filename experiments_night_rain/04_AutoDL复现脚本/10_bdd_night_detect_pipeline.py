import argparse
import hashlib
import importlib
import json
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from http.client import HTTPException
from itertools import combinations, islice
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


CLASSES = ("pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
           "traffic light", "traffic sign")
SCENES = ("city street", "highway", "residential")
SPLITS = ("R_test", "C_test", "C_dev", "C_train")
ARMS = ("D0", "D1", "D2", "D3")
SIZE = (640, 360)
TILE = 512
TILE_OFFSET = SIZE[0] - TILE
BASE_URL = "https://hf-mirror.com/datasets/dgural/bdd100k/resolve/main/"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


@contextmanager
def atomic_target(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        partial = Path(stream.name)
    try:
        yield partial
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def write_text(path, value):
    with atomic_target(path) as partial:
        partial.write_text(value, encoding="utf-8")


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def save_clean(image, path, image_format="JPEG"):
    clean = Image.frombytes("RGB", image.size, image.convert("RGB").tobytes())
    with atomic_target(path) as partial:
        options = {"quality": 95} if image_format == "JPEG" else {}
        clean.save(partial, format=image_format, **options)


def valid_jpeg(path, size=None):
    try:
        with Image.open(path) as image:
            if image.format != "JPEG" or (size is not None and image.size != size):
                return False
            image.verify()
        with Image.open(path) as image:
            image.load()
        return True
    except (OSError, SyntaxError, ValueError):
        return False


def relative_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or any(c in value for c in "\\:\0"):
        raise ValueError(f"Invalid relative path: {value!r}")
    return path


def normalized_boxes(detections):
    boxes = []
    for detection in detections:
        label = detection.get("label")
        if label not in CLASSES:
            continue
        x, y, w, h = detection["bounding_box"]
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            continue
        left, top, right, bottom = np.clip([x, y, x + w, y + h], 0, 1).tolist()
        if right > left and bottom > top:
            boxes.append({"class_id": CLASSES.index(label), "bbox": [left, top, right - left, bottom - top]})
    return boxes


def bdd_records(samples):
    records = []
    for sample in samples:
        weather = (sample.get("weather") or {}).get("label")
        scene = (sample.get("scene") or {}).get("label")
        if ((sample.get("timeofday") or {}).get("label") != "night"
                or weather not in ("clear", "rainy") or scene not in SCENES):
            continue
        source = relative_path(sample["filepath"])
        if source.suffix.lower() not in (".jpg", ".jpeg"):
            raise ValueError(f"Expected a JPEG path: {source}")
        detections = (sample.get("detections") or {}).get("detections") or []
        records.append({"source": source.as_posix(), "filename": source.stem + ".jpg",
                        "prefix": source.stem.split("-", 1)[0], "weather": weather,
                        "scene": scene, "boxes": normalized_boxes(detections)})
    return sorted(records, key=lambda row: row["filename"])


def scene_counts(records):
    counts = Counter(row["scene"] for row in records)
    return [counts[scene] for scene in SCENES]


def rounded_scene_targets(sizes, proportions):
    ideal = np.asarray(sizes)[:, None] * proportions
    quotas = np.floor(ideal).astype(int)
    for split, size in enumerate(sizes):
        remainder = size - quotas[split].sum()
        order = np.argsort(quotas[split] - ideal[split], kind="stable")
        quotas[split, order[:remainder]] += 1
    return ideal, quotas


def allocate_with_singletons(groups, signatures, targets, rng):
    capacity = [len(signatures.get(signature, ())) for signature in map(tuple, np.eye(len(SCENES), dtype=int))]
    if np.any(targets.sum(axis=0) > capacity):
        return None

    # A multi-frame group can fill a quota without reducing the supply of single-frame groups.
    remaining = targets.copy()
    inventory = [(prefix, signature) for signature, prefixes in signatures.items() for prefix in prefixes]
    rng.shuffle(inventory)
    selected = [[] for _ in targets]
    for prefix, signature in inventory:
        fits = np.flatnonzero(np.all(remaining >= signature, axis=1))
        if fits.size:
            split = rng.choice(fits)
            remaining[split] -= signature
            selected[split].extend(groups[prefix])
    if remaining.any():
        raise RuntimeError("Incomplete clear split allocation")
    return selected


def solve_group_allocation(objective, matrix, lower, upper, integer_count):
    import scipy.optimize as optimize

    if getattr(optimize, "milp", None) is not None:
        integrality = np.zeros(len(objective), dtype=int)
        integrality[:integer_count] = 1
        result = optimize.milp(objective, integrality=integrality, bounds=optimize.Bounds(0, np.inf),
                               constraints=optimize.LinearConstraint(matrix, lower, upper),
                               options={"mip_rel_gap": 0})
        return result.x if result.success else None

    # SciPy 1.7 uses the same LP constraints with branching on fractional group counts.
    matrix, lower, upper = map(np.asarray, (matrix, lower, upper))
    equality = lower == upper
    bounds = [(0, None)] * len(objective)
    pending, best, best_cost = [bounds], None, np.inf
    while pending:
        bounds = pending.pop()
        result = optimize.linprog(objective, A_ub=matrix[~equality], b_ub=upper[~equality],
                                  A_eq=matrix[equality], b_eq=upper[equality], bounds=bounds, method="highs")
        if result.status == 2:
            continue
        if not result.success:
            raise RuntimeError(f"Could not solve BDD group allocation: {result.message}")
        if result.fun >= best_cost - 1e-8:
            continue
        values = result.x[:integer_count]
        distance = np.abs(values - np.rint(values))
        column = int(distance.argmax())
        if distance[column] <= 1e-8:
            best, best_cost = result.x, result.fun
            continue
        lo, hi = bounds[column]
        branch_lo, branch_hi = bounds.copy(), bounds.copy()
        branch_lo[column] = (lo, math.floor(values[column]))
        branch_hi[column] = (math.ceil(values[column]), hi)
        pending.extend((branch_lo, branch_hi) if values[column] % 1 >= 0.5 else (branch_hi, branch_lo))
    return best


def assign_clear_groups(groups, sizes, proportions, seed):
    by_signature = defaultdict(list)
    for prefix in sorted(groups):
        by_signature[tuple(scene_counts(groups[prefix]))].append(prefix)
    if sum(sizes) > sum(map(len, groups.values())):
        raise ValueError("Too few eligible clear frames after excluding rainy prefixes")
    if not sum(sizes):
        return [[] for _ in sizes]

    rng = random.Random(seed)
    ideal, targets = rounded_scene_targets(sizes, proportions)
    selected = allocate_with_singletons(groups, by_signature, targets, rng)
    if selected is not None:
        return [sorted(rows, key=lambda row: row["filename"]) for rows in selected]

    signatures = sorted(by_signature)
    rng.shuffle(signatures)
    for prefixes in by_signature.values():
        rng.shuffle(prefixes)
    n_splits, n_groups, n_scenes = len(sizes), len(signatures), len(SCENES)
    n_assignments = n_splits * n_groups
    n_vars = n_assignments + n_splits * n_scenes
    assignment = np.arange(n_assignments).reshape(n_splits, n_groups)
    slack = np.arange(n_assignments, n_vars).reshape(n_splits, n_scenes)
    signature_matrix = np.asarray(signatures).T

    # Integer allocations fix split sizes. Continuous slacks measure absolute scene-count error.
    matrix, lower, upper = [], [], []
    for index, signature in enumerate(signatures):
        row = np.zeros(n_vars)
        row[assignment[:, index]] = 1
        matrix.append(row)
        lower.append(0)
        upper.append(len(by_signature[signature]))
    for split, size in enumerate(sizes):
        row = np.zeros(n_vars)
        row[assignment[split]] = signature_matrix.sum(axis=0)
        matrix.append(row)
        lower.append(size)
        upper.append(size)
        row = np.zeros(n_vars)
        row[slack[split]] = -1
        matrix.append(row)
        lower.append(-np.inf)
        upper.append(-np.abs(ideal[split] - targets[split]).sum())
        for scene, target in enumerate(ideal[split]):
            for sign in (1, -1):
                row = np.zeros(n_vars)
                row[assignment[split]] = sign * signature_matrix[scene]
                row[slack[split, scene]] = -1
                matrix.append(row)
                lower.append(-np.inf)
                upper.append(sign * target)
    objective = np.zeros(n_vars)
    objective[slack] = 1
    result = solve_group_allocation(objective, matrix, lower, upper, n_assignments)
    if result is None:
        raise ValueError("Could not allocate whole prefixes to the requested split sizes")

    selected = [[] for _ in sizes]
    for signature, counts in zip(signatures, np.rint(result[assignment]).astype(int).T):
        prefixes = iter(by_signature[signature])
        for split, count in enumerate(counts):
            for _ in range(count):
                selected[split].extend(groups[next(prefixes)])
    if [len(rows) for rows in selected] != list(sizes):
        raise RuntimeError("Clear split sizes differ from the requested counts")
    return [sorted(rows, key=lambda row: row["filename"]) for rows in selected]


def verify_split_overlap(splits):
    filenames = {split: {row["filename"].casefold() for row in splits[split]} for split in SPLITS}
    prefixes = {split: {row["prefix"] for row in splits[split]} for split in SPLITS}
    if any(len(filenames[split]) != len(splits[split]) for split in SPLITS):
        raise ValueError("Duplicate filenames within a split")
    filename_overlap = sum(len(filenames[a] & filenames[b]) for a, b in combinations(SPLITS, 2))
    prefix_overlap = sum(len(prefixes[a] & prefixes[b]) for a, b in combinations(SPLITS, 2))
    if filename_overlap or prefix_overlap:
        raise ValueError(f"Split leakage detected: {filename_overlap} filenames, {prefix_overlap} prefixes")
    return {"filename_overlap": filename_overlap, "prefix_overlap": prefix_overlap}


def fetch_bdd_image(base_url, raw_dir, record, skip_download):
    source = PurePosixPath(record["source"])
    path = raw_dir / source.name
    for cached in (path, raw_dir / source):
        if valid_jpeg(cached, (1280, 720)):
            return cached
    if skip_download:
        raise OSError(f"Missing or invalid cached 1280x720 JPEG: {path}")
    url = base_url.rstrip("/") + "/" + quote(source.as_posix(), safe="/")
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with atomic_target(path) as partial:
                with urlopen(request, timeout=90) as response, partial.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                if not valid_jpeg(partial, (1280, 720)):
                    raise OSError("Downloaded file is not a valid 1280x720 JPEG")
            return path
        except (OSError, HTTPException) as exc:
            if attempt == 3:
                raise OSError(f"{url}: {exc}") from exc
            time.sleep(0.5 * 2 ** attempt)


def yolo_label(box):
    x, y, w, h = box["bbox"]
    values = (x + w / 2, y + h / 2, w, h)
    return str(box["class_id"]) + " " + " ".join(format(value, ".12g") for value in values) + "\n"


def prepare_bdd(args):
    size = (args.width, args.height)
    if size[0] * 9 != size[1] * 16:
        raise ValueError("Export dimensions must have a 16:9 aspect ratio")
    records = bdd_records(read_json(args.samples_json)["samples"])
    rainy = [row for row in records if row["weather"] == "rainy"]
    if not rainy:
        raise ValueError("No eligible rainy night samples")
    r_prefixes = {row["prefix"] for row in rainy}
    clear_groups = defaultdict(list)
    for row in records:
        if row["weather"] == "clear" and row["prefix"] not in r_prefixes:
            clear_groups[row["prefix"]].append(row)
    proportions = np.asarray(scene_counts(rainy)) / len(rainy)
    clear = assign_clear_groups(clear_groups, (args.ctest_count, args.dev_count, args.train_count),
                                proportions, args.seed)
    splits = dict(zip(SPLITS, [rainy, *clear]))
    manifest = {"seed": args.seed, "width": size[0], "height": size[1], "classes": list(CLASSES),
                "counts": {name: len(rows) for name, rows in splits.items()},
                "scene_distributions": {name: dict(zip(SCENES, scene_counts(rows))) for name, rows in splits.items()},
                **verify_split_overlap(splits), "splits": splits}
    manifest_path = args.out_dir / "split_manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError(f"Split manifest is locked. Choose a different output directory: {args.out_dir}")
    for split, rows in splits.items():
        expected = {row["filename"] for row in rows}
        image_dir = args.out_dir / "images" / split
        if image_dir.exists() and any(path.name not in expected for path in image_dir.glob("*.jpg")):
            raise ValueError(f"Unexpected JPEGs in {image_dir}. Choose a different output directory.")

    def export(split, record):
        raw = fetch_bdd_image(args.base_url, args.out_dir / "raw_1280x720", record, args.skip_download)
        filename = record["filename"]
        with Image.open(raw) as image:
            resized = image.convert("RGB").resize(size, LANCZOS)
        save_clean(resized, args.out_dir / "images" / split / filename)
        write_text(args.out_dir / "labels" / split / Path(filename).with_suffix(".txt"),
                   "".join(map(yolo_label, record["boxes"])))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(export, split, row) for split, rows in splits.items() for row in rows]
        for job in jobs:
            job.result()
    write_json(manifest_path, manifest)
    return manifest


def read_bdd(bdd_dir):
    manifest = read_json(bdd_dir / "split_manifest.json")
    if (manifest["width"], manifest["height"]) != SIZE or tuple(manifest["classes"]) != CLASSES:
        raise ValueError("This mode requires the standard BDD classes and a 640x360 export")
    splits = manifest["splits"]
    verify_split_overlap(splits)
    return splits


def bdd_image(bdd_dir, split, record):
    return bdd_dir / "images" / split / record["filename"]


def verify_synth_output(bdd_dir, out_dir):
    if out_dir.resolve() in {(bdd_dir / "images" / split).resolve() for split in SPLITS}:
        raise ValueError("Synthesis output must be separate from the BDD split images")


def read_rgb(path):
    with Image.open(path) as image:
        if image.size != SIZE:
            raise ValueError(f"Expected a 640x360 image: {path}")
        return image.convert("RGB")


def image_rng(seed, filename):
    digest = hashlib.blake2b(f"{seed}:{filename}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def random_rain(image, rng):
    width, height = image.size
    level = int(rng.integers(3))
    veil = (0.035, 0.065, 0.10)[level]
    pixels = np.asarray(image, dtype=np.float32) * (1 - veil) + np.array([45, 48, 54]) * veil
    slant = rng.uniform(-0.22, 0.22)
    for layer, (count, min_length, max_length, opacity, blur) in enumerate((
            (1250, 4, 10, 37, 0.50), (650, 9, 20, 57, 0.55), (135, 19, 37, 78, 0.85))):
        streaks = Image.new("L", image.size)
        draw = ImageDraw.Draw(streaks)
        for _ in range(int(count * (0.55, 1.0, 1.65)[level])):
            x, y = rng.integers([-max_length, -max_length], [width + max_length, height])
            length = int(rng.integers(min_length, max_length + 1))
            dx = round(length * (slant + rng.normal(0, 0.04)))
            alpha = int(rng.uniform(0.35, 1.0) * opacity)
            draw.line((int(x), int(y), int(x) + dx, int(y) + length), fill=alpha,
                      width=2 if layer == 2 else 1)
        alpha = np.asarray(streaks.filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32)[..., None] / 255
        streak_color = np.array([126, 130, 137]) + layer * 9
        pixels += alpha * np.maximum(streak_color - pixels, 0)
    return Image.fromarray(np.rint(pixels).clip(0, 255).astype(np.uint8)), ("light", "medium", "heavy")[level]


def synth_d1(args):
    started = time.perf_counter()
    out_dir = args.out_dir or args.bdd_dir / "synth_d1"
    rows = read_bdd(args.bdd_dir)["C_train"]
    verify_synth_output(args.bdd_dir, out_dir)
    densities = Counter()
    for row in rows:
        name = row["filename"]
        output, density = random_rain(read_rgb(bdd_image(args.bdd_dir, "C_train", row)), image_rng(args.seed, name))
        save_clean(output, out_dir / name)
        densities[density] += 1
    write_json(out_dir / "synth_d1_metrics.json", {"seed": args.seed, "count": len(rows),
               "density_counts": dict(densities), "total_seconds": time.perf_counter() - started})


def split_tiles(pixels):
    width, height = SIZE
    if pixels.shape != (height, width, 3):
        raise ValueError(f"Expected {(height, width, 3)} RGB pixels, got {pixels.shape}")
    padded = np.pad(pixels, ((0, TILE - height), (0, 0), (0, 0)), mode="reflect")
    return padded[:, :TILE], padded[:, TILE_OFFSET:]


def stitch_tiles(left, right):
    if left.shape != (TILE, TILE, 3) or right.shape != left.shape:
        raise ValueError("Expected two 512x512 RGB tiles")
    overlap = TILE - TILE_OFFSET
    ramp = ((1 - np.cos(np.linspace(0, np.pi, overlap))) / 2)[None, :, None]
    left, right = left[:SIZE[1]], right[:SIZE[1]]
    start = left[:, TILE_OFFSET:].astype(np.float64)
    blended = start + ramp * (right[:, :overlap] - start)
    return np.concatenate((left[:, :TILE_OFFSET], blended, right[:, overlap:]), axis=1)


def rain_pool(args):
    pool_dir, root, manifest = args.rain_pool_dir, args.rain_root, args.rain_manifest
    if manifest is None and pool_dir is not None:
        candidate = (pool_dir.parent if pool_dir.name == "rainy" else pool_dir) / "trainset_night.json"
        if candidate.is_file():
            manifest = candidate
    if manifest is not None:
        root = root or manifest.parent
        paths = [root / relative_path(row["rain_layer"]) for row in read_json(manifest)
                 if row["wind"] == "wind_0_0_0_0"]
    else:
        if pool_dir is None:
            raise ValueError("Supply --rain-pool-dir or --rain-manifest")
        paths = pool_dir.rglob("*.png")
    buckets = defaultdict(set)
    for path in paths:
        if path.suffix.lower() != ".png" or "wind_0_0_0_0" not in path.parts or "rain_layer" not in path.parts:
            continue
        for intensity in (10, 25, 50, 100):
            if f"{intensity}mm" in path.parts and path.is_file():
                buckets[intensity].add(path.resolve())
    if not buckets:
        raise ValueError("No vertical HRI rain_layer PNGs found for 10/25/50/100mm")
    return {intensity: sorted(paths) for intensity, paths in sorted(buckets.items())}


def aligned_rain_tiles(path, rng):
    with Image.open(path) as image:
        if "A" not in image.getbands() and "transparency" not in image.info:
            raise ValueError(f"HRI rain layer has no alpha channel: {path}")
        width, height = image.size
        if min(width, height) < TILE:
            raise ValueError(f"HRI rain layer must be at least 512x512: {path}")
        crop_width = min(width, SIZE[0])
        x = int(rng.integers(width - crop_width + 1))
        y = int(rng.integers(height - TILE + 1))
        crop = image.crop((x, y, x + crop_width, y + TILE)).convert("RGBA").getchannel("A")
        alpha = np.asarray(crop)
    alpha = np.pad(alpha, ((0, 0), (0, SIZE[0] - crop_width)), mode="reflect")
    return alpha[:, :TILE], alpha[:, TILE_OFFSET:]


def hrig_noise(torch, model, keys, seed, phase, shape):
    noise = []
    for name, side in keys:
        sub_seed = int(image_rng(seed, f"{phase}:{name}:{side}").integers(2 ** 63 - 1))
        generator = torch.Generator(device=model.device).manual_seed(sub_seed)
        noise.append(torch.randn(shape, device=model.device, generator=generator))
    return torch.stack(noise)


def infer_hrig_batch(torch, model, sampler, ablation, adapters, batch_tiles, args):
    keys, backgrounds, alphas = zip(*batch_tiles)
    batch_size = len(keys)
    raw = torch.from_numpy(np.stack(backgrounds)).to(model.device, dtype=torch.float32).div_(127.5).sub_(1)
    alpha = torch.from_numpy(np.stack(alphas)).to(model.device)
    rain = alpha[..., None].float().div_(127.5).sub_(1).expand(-1, -1, -1, 3)
    mask = alpha >= 3
    masked = raw.masked_fill(mask[..., None], -1)
    gdm = model.gdm
    batch = {model.first_stage_key: raw, model.cond_stage_key: masked,
             gdm.first_stage_key: rain, gdm.cond_stage_key: masked}
    shape = (3, ablation.LATENT, ablation.LATENT)
    with torch.cuda.amp.autocast(enabled=args.precision == 16):
        _, gdm_cond = gdm.get_input(batch, gdm.first_stage_key)
        guide, _ = gdm.sample_log(cond=gdm_cond, batch_size=batch_size, ddim=True,
                                  ddim_steps=ablation.GDM_STEPS, eta=0.0,
                                  x_T=hrig_noise(torch, gdm, keys, args.seed, "gdm", shape))
        _, concat = model.get_input(batch, model.first_stage_key)
        cond = {"c_concat": [concat], "c_crossattn": [guide]}
        context = nullcontext()
        if adapters is not None:
            rain_mask = mask[:, None]
            lamp, _ = ablation.region_masks(raw.permute(0, 3, 1, 2), rain_mask)
            context = ablation.use_adapters(model, *adapters, ablation.lamp_gate(lamp),
                                           rain_gate=ablation.rain_halo_gate(rain_mask))
        with context:
            z, _ = sampler.sample(args.ddim_steps, batch_size, shape, cond, eta=args.ddim_eta,
                                  x_T=hrig_noise(torch, model, keys, args.seed, "hrig", shape), verbose=False)
            output = model.decode_first_stage(z)
    if tuple(output.shape) != (batch_size, 3, TILE, TILE):
        raise RuntimeError(f"Unexpected decoded HRIG tile batch shape: {tuple(output.shape)}")
    return ((output.float() + 1) * 127.5).clamp_(0, 255).permute(0, 2, 3, 1).cpu().numpy()


def hrig_jobs(bdd_dir, rows, buckets, seed):
    for row in rows:
        name = row["filename"]
        rng = image_rng(seed, name)
        paths = buckets[int(rng.choice(list(buckets)))]
        alphas = aligned_rain_tiles(paths[int(rng.integers(len(paths)))], rng)
        backgrounds = split_tiles(np.asarray(read_rgb(bdd_image(bdd_dir, "C_train", row))))
        for side, (background, alpha) in enumerate(zip(backgrounds, alphas)):
            yield (name, side), background, alpha


def synth_hrig(args):
    started = time.perf_counter()
    rows = read_bdd(args.bdd_dir)["C_train"]
    verify_synth_output(args.bdd_dir, args.out_dir)
    pending = [row for row in rows if not valid_jpeg(args.out_dir / row["filename"], SIZE)]
    config = {field: str(getattr(args, field).resolve()) if getattr(args, field) is not None else None
              for field in ("bdd_dir", "hrig_repo", "hrig_ckpt", "gdm_ckpt", "vq_ckpt", "stage1_ckpt", "stage2_ckpt",
                            "rain_pool_dir", "rain_manifest", "rain_root")}
    config.update(arm="D3" if args.stage1_ckpt is not None else "D2", hrig_config=str(args.hrig_config),
                  seed=args.seed, precision=args.precision, batch_size=args.batch_size, ddim_steps=args.ddim_steps,
                  ddim_eta=args.ddim_eta)
    metrics_path = args.out_dir / "synth_metrics.json"
    if metrics_path.is_file() and read_json(metrics_path)["config"] != config:
        raise ValueError("HRIG output directory is already associated with a different synthesis configuration")
    peak = None
    if pending:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for HRIGNet synthesis")
        torch.manual_seed(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        buckets = rain_pool(args)
        common = importlib.import_module("06_bench_train_3090")
        ablation = importlib.import_module("08_train_night_illum_ablation")
        model, _ = common.load_model(torch, common.repo_path(args.hrig_repo), args.hrig_config, "hrig",
                                     args.hrig_ckpt, args.vq_ckpt, args.gdm_ckpt)
        model = model.to("cuda").eval().requires_grad_(False)
        if model.conditioning_key != "hybrid":
            raise ValueError("Expected the hybrid HRIGNet configuration")
        for steps, diffusion in ((args.ddim_steps, model), (ablation.GDM_STEPS, model.gdm)):
            if steps >= diffusion.num_timesteps or diffusion.num_timesteps % steps:
                raise ValueError(f"DDIM steps ({steps}) must evenly divide and be below {diffusion.num_timesteps}")
        from ldm.models.diffusion.ddim import DDIMSampler

        adapters = None
        if args.stage1_ckpt is not None:
            adapters = (ablation.load_adapter(ablation.Stage1IllumAdapter(), args.stage1_ckpt, model.device),
                        ablation.load_adapter(ablation.Stage2GDMDecoupleAdapter(), args.stage2_ckpt, model.device))
        sampler = DDIMSampler(model)
        jobs = hrig_jobs(args.bdd_dir, pending, buckets, args.seed)
        if not metrics_path.exists():
            write_json(metrics_path, {"config": config, "status": "in_progress"})
        torch.cuda.reset_peak_memory_stats()
        left = None
        with torch.no_grad(), ablation.frozen_ema(model.gdm), ablation.frozen_ema(model):
            while True:
                batch = list(islice(jobs, args.batch_size))
                if not batch:
                    break
                predictions = infer_hrig_batch(torch, model, sampler, ablation, adapters, batch, args)
                for ((name, side), _, _), prediction in zip(batch, predictions):
                    if side == 0:
                        left = prediction
                    else:
                        pixels = np.rint(stitch_tiles(left, prediction)).clip(0, 255).astype(np.uint8)
                        save_clean(Image.fromarray(pixels), args.out_dir / name)
                        left = None
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    total = time.perf_counter() - started
    write_json(metrics_path, {"config": config, "status": "complete", "count": len(rows),
               "generated_count": len(pending), "cached_count": len(rows) - len(pending),
               "total_seconds": total, "mean_seconds_per_generated_image": total / len(pending) if pending else None,
               "peak_cuda_memory_mib": peak})


BOX_COLORS = ((255, 234, 56), (255, 234, 56), (58, 232, 83), (58, 232, 83), (58, 232, 83),
              (58, 232, 83), (255, 234, 56), (255, 234, 56), (255, 67, 67), (58, 235, 255))


def pixel_bounds(box, size):
    x, y, w, h = box["bbox"]
    width, height = size
    return (math.floor(x * width), math.floor(y * height),
            min(width, math.ceil((x + w) * width)), min(height, math.ceil((y + h) * height)))


def visibility(original, synthesized, boxes):
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) / 255
    original_luma = np.asarray(original, dtype=np.float32) @ weights
    synth_luma = np.asarray(synthesized, dtype=np.float32) @ weights
    drift = np.abs(synth_luma - original_luma)
    dark, bright = original_luma <= 0.125, original_luma >= 0.72
    sharpness, contrast = [], []
    for box in boxes:
        x1, y1, x2, y2 = pixel_bounds(box, SIZE)
        a, b = (luma[y1:y2, x1:x2] for luma in (original_luma, synth_luma))
        if min(a.shape) < 2:
            continue
        edges = [sum(np.abs(np.diff(crop, axis=axis)).mean() for axis in (0, 1)) for crop in (a, b)]
        deviations = [float(crop.std()) for crop in (a, b)]
        if edges[0] > 1e-6:
            sharpness.append(float(edges[1] / edges[0]))
        if deviations[0] > 1e-6:
            contrast.append(deviations[1] / deviations[0])
    return {"dark_region_drift_mae": float(drift[dark].mean()) if dark.any() else None,
            "bright_lamp_drift_mae": float(drift[bright].mean()) if bright.any() else None,
            "bbox_sharpness_ratio": statistics.mean(sharpness) if sharpness else None,
            "bbox_contrast_ratio": statistics.mean(contrast) if contrast else None}


def mean_present(values):
    available = [value for value in values if value is not None]
    return statistics.mean(available) if available else None


def spot_check(args):
    rows = read_bdd(args.bdd_dir)["C_train"]
    available = [row for row in rows if valid_jpeg(args.synth_dir / row["filename"], SIZE)]
    picked = random.Random(args.seed).sample(available, min(args.count, len(available)))
    sheet_size, cell_size = (1600, 900), (320, 180)
    reports, sheets = [], []
    for index, row in enumerate(picked):
        cell = index % 25
        if cell == 0:
            sheet = Image.new("RGB", sheet_size, (16, 16, 16))
        name = row["filename"]
        original = read_rgb(bdd_image(args.bdd_dir, "C_train", row))
        synth = read_rgb(args.synth_dir / name)
        reports.append({"filename": name, **visibility(original, synth, row["boxes"])})
        thumbnail = synth.resize(cell_size, LANCZOS)
        draw = ImageDraw.Draw(thumbnail)
        for box in row["boxes"]:
            x1, y1, x2, y2 = pixel_bounds(box, cell_size)
            draw.rectangle((x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)),
                           outline=BOX_COLORS[box["class_id"]], width=1)
        sheet.paste(thumbnail, (cell % 5 * cell_size[0], cell // 5 * cell_size[1]))
        if cell == 24 or index == len(picked) - 1:
            name = f"contact_sheet_{len(sheets) + 1:02d}.png"
            save_clean(sheet, args.out_dir / name, "PNG")
            sheets.append(name)
    keys = ("dark_region_drift_mae", "bright_lamp_drift_mae", "bbox_sharpness_ratio", "bbox_contrast_ratio")
    write_json(args.out_dir / "spot_check_summary.json",
               {"label": args.label, "seed": args.seed, "count": len(reports),
                "available_count": len(available), "sheets": sheets,
                "mean": {key: mean_present(row[key] for row in reports) for key in keys}, "images": reports})


IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_THRESHOLDS = np.linspace(0, 1, 101)


def bbox_arrays(boxes, size):
    xywh = np.asarray([box["bbox"] for box in boxes], dtype=np.float64).reshape(-1, 4)
    xywh *= np.tile(size, 2)
    xyxy = xywh.copy()
    xyxy[:, 2:] += xywh[:, :2]
    return xyxy, xywh[:, 2] * xywh[:, 3]


def iou_matrix(detections, gt, det_area, gt_area):
    left_top = np.maximum(detections[:, None, :2], gt[None, :, :2])
    right_bottom = np.minimum(detections[:, None, 2:], gt[None, :, 2:])
    intersection = np.maximum(right_bottom - left_top, 0).prod(axis=2)
    union = det_area[:, None] + gt_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def match_detections(ious, gt_ignored, dt_outside):
    order = np.argsort(gt_ignored, kind="stable")
    ious, gt_ignored = ious[:, order], gt_ignored[order]
    matched = np.zeros((len(IOU_THRESHOLDS), len(ious)), dtype=bool)
    ignored = np.broadcast_to(dt_outside, matched.shape).copy()
    for i, threshold in enumerate(IOU_THRESHOLDS):
        gt_used = np.zeros(len(gt_ignored), dtype=bool)
        for j, row in enumerate(ious):
            candidates = np.flatnonzero((row >= threshold) & ~gt_used)
            if not candidates.size:
                continue
            eligible = candidates[~gt_ignored[candidates]]
            if eligible.size:
                candidates = eligible
            # COCO resolves equal IoUs in favor of the last eligible annotation.
            best = candidates[-1 - np.argmax(row[candidates[::-1]])]
            matched[i, j], ignored[i, j], gt_used[best] = True, gt_ignored[best], True
    return matched, ignored


def interpolated_ap(rows, n_gt):
    if n_gt == 0:
        return None
    scores, matches, ignored = zip(*rows)
    order = np.argsort(-np.concatenate(scores), kind="stable")
    if not order.size:
        return np.zeros(len(IOU_THRESHOLDS))
    matches = np.concatenate(matches, axis=1)[:, order]
    ignored = np.concatenate(ignored, axis=1)[:, order]
    tp = np.cumsum(matches & ~ignored, axis=1)
    fp = np.cumsum(~matches & ~ignored, axis=1)
    recall = tp / n_gt
    precision = np.divide(tp, tp + fp, out=np.zeros_like(recall), where=(tp + fp) > 0)
    envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
    values = []
    for r, p in zip(recall, envelope):
        indices = np.searchsorted(r, RECALL_THRESHOLDS, side="left")
        values.append(np.append(p, 0)[indices].mean())
    return np.asarray(values)


def boxes_by_class(boxes_by_img):
    grouped = defaultdict(lambda: defaultdict(list))
    for image, boxes in boxes_by_img.items():
        for box in boxes:
            grouped[box["class_id"]][image].append(box)
    return grouped


def compute_coco_metrics(gt_boxes_by_img, pred_boxes_by_img, classes=CLASSES, imgsz=SIZE):
    """Evaluate normalized xywh records with class_id and prediction score, on the locked GT image IDs."""
    gt, predictions = map(boxes_by_class, (gt_boxes_by_img, pred_boxes_by_img))
    per_class, small_aps = {}, []
    image_ids = sorted(gt_boxes_by_img)
    for class_id, name in enumerate(classes):
        gt_class, dt_class = gt[class_id], predictions[class_id]
        all_rows, small_rows = [], []
        n_gt = n_small_gt = 0
        for image in image_ids:
            gt_boxes = gt_class.get(image, [])
            dt_boxes = sorted(dt_class.get(image, []), key=lambda box: -box["score"])[:100]
            if not gt_boxes and not dt_boxes:
                continue
            gt_xyxy, gt_area = bbox_arrays(gt_boxes, imgsz)
            dt_xyxy, dt_area = bbox_arrays(dt_boxes, imgsz)
            scores = np.asarray([box["score"] for box in dt_boxes])
            large_gt, large_dt = gt_area >= 32 ** 2, dt_area >= 32 ** 2
            ious = iou_matrix(dt_xyxy, gt_xyxy, dt_area, gt_area)
            all_rows.append((scores, *match_detections(ious, np.zeros_like(large_gt), np.zeros_like(large_dt))))
            small_rows.append((scores, *match_detections(ious, large_gt, large_dt)))
            n_gt += len(gt_boxes)
            n_small_gt += np.count_nonzero(~large_gt)
        ap = interpolated_ap(all_rows, n_gt)
        small_ap = interpolated_ap(small_rows, n_small_gt)
        if small_ap is not None:
            small_aps.append(float(small_ap.mean()))
        per_class[name] = {"AP": float(ap.mean()) if ap is not None else None,
                           "AP50": float(ap[0]) if ap is not None else None,
                           "AP75": float(ap[5]) if ap is not None else None}
    return {**{metric: mean_present(row[metric] for row in per_class.values()) for metric in ("AP", "AP50", "AP75")},
            "AP_small": mean_present(small_aps), "per_class": per_class}


def link_file(source, target):
    if not source.is_file():
        raise OSError(f"Missing dataset file: {source}")
    if target.is_file() and target.samefile(source):
        return
    with atomic_target(target) as partial:
        partial.unlink()
        try:
            partial.symlink_to(source.absolute())
        except OSError:
            os.link(source, partial)


def build_yolo_dataset(bdd_dir, out_dir, arm, synth_dir=None, rows=None):
    if arm not in ARMS or (arm != "D0" and synth_dir is None):
        raise ValueError(f"Missing dataset configuration for {arm}")
    if rows is None:
        rows = read_bdd(bdd_dir)["C_train"]
    image_dir, label_dir = out_dir / "images" / "train", out_dir / "labels" / "train"
    train_images = []
    for row in rows:
        original = bdd_image(bdd_dir, "C_train", row)
        label = bdd_dir / "labels" / "C_train" / original.with_suffix(".txt").name
        augmented = original if arm == "D0" else synth_dir / original.name
        if not valid_jpeg(original, SIZE) or (arm != "D0" and not valid_jpeg(augmented, SIZE)):
            raise OSError(f"Missing or invalid training JPEG for {arm}: {original} / {augmented}")
        for prefix, source in (("orig_a_", original), ("orig_b_" if arm == "D0" else "synth_", augmented)):
            image_path = image_dir / (prefix + original.name)
            link_file(source, image_path)
            link_file(label, label_dir / image_path.with_suffix(".txt").name)
            train_images.append(image_path)
    if (len(train_images) != 2 * len(rows) or set(image_dir.glob("*.jpg")) != set(train_images)
            or set(label_dir.glob("*.txt")) != {label_dir / path.with_suffix(".txt").name for path in train_images}):
        raise ValueError(f"{arm} must contain exactly two images and two labels per C_train record")
    return train_images


def write_yolo_yaml(path, train, val):
    write_text(path, f"path: {json.dumps(path.parent.resolve().as_posix(), ensure_ascii=False)}\n"
               f"train: {json.dumps(train.absolute().as_posix(), ensure_ascii=False)}\n"
               f"val: {json.dumps(val.absolute().as_posix(), ensure_ascii=False)}\n"
               f"names: {json.dumps(CLASSES)}\n")


def locked_yolo_lists(bdd_dir, out_dir, splits):
    lists = {}
    for split in ("C_dev", "R_test", "C_test"):
        paths = [bdd_image(bdd_dir, split, row).absolute() for row in splits[split]]
        if not paths:
            raise ValueError(f"{split} is empty")
        for image in paths:
            label = bdd_dir / "labels" / split / image.with_suffix(".txt").name
            if not valid_jpeg(image, SIZE) or not label.is_file():
                raise OSError(f"Missing or invalid locked dataset pair: {image} / {label}")
        lists[split] = out_dir / f"{split}.txt"
        write_text(lists[split], "".join(path.as_posix() + "\n" for path in paths))
    return lists


def evaluate_yolo(detector, bdd_dir, split, rows, yaml_path, args, run_dir):
    ground_truth = {row["filename"]: row["boxes"] for row in rows}
    paths = [str(bdd_image(bdd_dir, split, row).absolute()) for row in rows]
    predictions = {}
    options = {"imgsz": args.imgsz, "device": args.device, "verbose": False}
    for start in range(0, len(paths), args.batch):
        for result in detector.predict(paths[start:start + args.batch], stream=True, conf=0.001, iou=0.7,
                                       max_det=1000, **options):
            name = Path(result.path).name
            if name in predictions or name not in ground_truth or tuple(result.orig_shape) != SIZE[::-1]:
                raise RuntimeError(f"Unexpected prediction result: {result.path}")
            boxes = []
            for xywh, class_id, score in zip(result.boxes.xywhn.cpu().numpy(),
                                             result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                cx, cy, w, h = map(float, xywh)
                if w > 0 and h > 0:
                    boxes.append({"class_id": int(class_id), "bbox": [cx - w / 2, cy - h / 2, w, h],
                                  "score": float(score)})
            predictions[name] = boxes
    if predictions.keys() != ground_truth.keys():
        raise RuntimeError(f"Predictions do not cover all locked images in {split}")
    metrics = compute_coco_metrics(ground_truth, predictions)
    val = detector.val(data=str(yaml_path), split="val", imgsz=args.imgsz, batch=args.batch,
                       workers=args.workers, device=args.device, project=str(run_dir), name=split,
                       exist_ok=True, plots=False, verbose=False)
    metrics.update(map50_95=float(val.box.map), map50=float(val.box.map50))
    return metrics


def train_yolo_run(args, arm, seed, data_path, eval_yamls, splits, config, run_dir):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    class FixedStepTrainer(DetectionTrainer):
        optimizer_steps = 0

        def optimizer_step(self):
            super().optimizer_step()
            self.optimizer_steps += 1

    detector = YOLO(args.weights)
    detector.train(trainer=FixedStepTrainer, data=str(data_path), epochs=args.epochs, batch=args.batch,
                   imgsz=args.imgsz, seed=seed, deterministic=True, mosaic=0.0, mixup=0.0, copy_paste=0.0,
                   close_mosaic=0, nbs=args.batch, patience=0, amp=False, device=args.device, workers=args.workers,
                   project=str(run_dir.parent), name=run_dir.name, exist_ok=True, plots=False, verbose=False)
    trainer = detector.trainer
    steps = trainer.optimizer_steps
    if len(trainer.train_loader.dataset) != config["train_images"] or steps != config["expected_optimizer_steps"]:
        raise RuntimeError(f"{arm} seed {seed}: expected {config['train_images']} training images and "
                           f"{config['expected_optimizer_steps']} optimizer steps, got "
                           f"{len(trainer.train_loader.dataset)} images and {steps} steps")
    best = Path(trainer.best)
    if not best.is_file():
        raise OSError(f"Missing trained checkpoint: {best}")
    trained = YOLO(str(best))
    tests = {split: evaluate_yolo(trained, args.bdd_dir, split, splits[split], yaml_path, args, run_dir)
             for split, yaml_path in eval_yamls.items()}
    return {"arm": arm, "seed": seed, "config": config, "optimizer_steps": steps, "tests": tests}


def summarize_metrics(values):
    if isinstance(values[0], dict):
        return {key: summarize_metrics([row[key] for row in values]) for key in values[0]}
    present = [value for value in values if value is not None]
    return {"mean": statistics.mean(present) if present else None,
            "std": statistics.stdev(present) if len(present) >= 2 else None, "n": len(present)}


def train_eval_yolo(args):
    splits = read_bdd(args.bdd_dir)
    root = args.out_dir.resolve()
    if not splits["C_train"]:
        raise ValueError("C_train is empty")
    synth_dirs = {"D0": None, "D1": args.d1_dir, "D2": args.d2_dir, "D3": args.d3_dir}
    train_count = 2 * len(splits["C_train"])
    lock_digest = hashlib.sha256((args.bdd_dir / "split_manifest.json").read_bytes()).hexdigest()
    weights = Path(args.weights)
    common = {"train_images": train_count, "bdd_dir": str(args.bdd_dir.resolve()), "split_sha256": lock_digest,
              "expected_optimizer_steps": args.epochs * math.ceil(train_count / args.batch),
              "weights": str(weights.resolve()) if weights.is_file() else args.weights,
              "epochs": args.epochs, "batch": args.batch, "imgsz": args.imgsz,
              "workers": args.workers, "device": args.device}
    runs = {}
    incomplete = {}
    for arm in args.arms:
        synth_dir = synth_dirs[arm]
        config = {**common, "synth_dir": str(synth_dir.resolve()) if synth_dir is not None else None}
        for seed in args.seeds:
            run_dir = root / f"{arm}_seed{seed}"
            result_path = run_dir / "eval_result.json"
            if args.resume and result_path.is_file():
                result = read_json(result_path)
                if (result["config"] != config or result["arm"] != arm or result["seed"] != seed
                        or result["optimizer_steps"] != common["expected_optimizer_steps"]
                        or set(result["tests"]) != {"R_test", "C_test"}):
                    raise ValueError(f"Completed run does not match the current protocol: {result_path}")
                runs[arm, seed] = result
            else:
                incomplete[arm, seed] = (run_dir, config)

    if incomplete:
        datasets = root / "datasets"
        lists = locked_yolo_lists(args.bdd_dir, datasets, splits)
        train_yamls, eval_yamls = {}, {}
        for arm, _ in incomplete:
            if arm in train_yamls:
                continue
            arm_dir = datasets / arm
            images = build_yolo_dataset(args.bdd_dir, arm_dir, arm, synth_dirs[arm], rows=splits["C_train"])
            train_yamls[arm] = arm_dir / "dataset.yaml"
            write_yolo_yaml(train_yamls[arm], images[0].parent, lists["C_dev"])
        for split in ("R_test", "C_test"):
            eval_yamls[split] = datasets / f"{split}.yaml"
            write_yolo_yaml(eval_yamls[split], lists["C_dev"], lists[split])
        for (arm, seed), (run_dir, config) in incomplete.items():
            result = train_yolo_run(args, arm, seed, train_yamls[arm], eval_yamls, splits, config, run_dir)
            write_json(run_dir / "eval_result.json", result)
            runs[arm, seed] = result
    summary = {}
    for arm in args.arms:
        results = [runs[arm, seed] for seed in args.seeds]
        summary[arm] = {"per_seed": results, "aggregate": summarize_metrics([result["tests"] for result in results])}
    write_json(root / "yolo_ablation_summary.json", {"config": common, "arms": summary})


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


MODES = {"prepare-bdd": prepare_bdd, "synth-d1": synth_d1, "synth-hrig": synth_hrig,
         "spot-check": spot_check, "train-eval-yolo": train_eval_yolo}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="BDD100K nighttime detection ablation")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--bdd-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--seed", type=nonnegative_int, default=42)
    parser.add_argument("--workers", type=nonnegative_int, help="Defaults to 16 for prepare-bdd and 4 for YOLO")

    prepare = parser.add_argument_group("prepare-bdd")
    prepare.add_argument("--samples-json", type=Path)
    prepare.add_argument("--base-url", default=BASE_URL)
    prepare.add_argument("--train-count", type=nonnegative_int, default=400)
    prepare.add_argument("--dev-count", type=nonnegative_int, default=120)
    prepare.add_argument("--ctest-count", type=nonnegative_int, default=300)
    prepare.add_argument("--width", type=positive_int, default=SIZE[0])
    prepare.add_argument("--height", type=positive_int, default=SIZE[1])
    prepare.add_argument("--skip-download", action="store_true")

    hrig = parser.add_argument_group("synth-hrig")
    for name in ("hrig-repo", "hrig-config", "hrig-ckpt", "gdm-ckpt", "vq-ckpt", "stage1-ckpt", "stage2-ckpt",
                 "rain-pool-dir", "rain-manifest", "rain-root"):
        hrig.add_argument("--" + name, type=Path)
    hrig.add_argument("--ddim-steps", type=positive_int, default=20)
    hrig.add_argument("--ddim-eta", type=float, default=0.0)
    hrig.add_argument("--batch-size", type=positive_int, default=4)
    hrig.add_argument("--precision", type=int, choices=(16, 32), default=16)

    audit = parser.add_argument_group("spot-check")
    audit.add_argument("--synth-dir", type=Path)
    audit.add_argument("--count", type=positive_int, default=200)
    audit.add_argument("--label", default="synthesis")

    yolo = parser.add_argument_group("train-eval-yolo")
    for arm in ARMS[1:]:
        yolo.add_argument("--" + arm.lower() + "-dir", type=Path)
    yolo.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    yolo.add_argument("--seeds", type=nonnegative_int, nargs="+", default=[42, 123, 2026])
    yolo.add_argument("--weights", default="yolov8s.pt")
    yolo.add_argument("--epochs", type=positive_int, default=40)
    yolo.add_argument("--batch", type=positive_int, default=16)
    yolo.add_argument("--imgsz", type=positive_int, default=640)
    yolo.add_argument("--device", default="0")
    yolo.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    required = ["samples_json" if args.mode == "prepare-bdd" else "bdd_dir"]
    if args.mode != "synth-d1":
        required.append("out_dir")
    if args.workers is None:
        args.workers = 16 if args.mode == "prepare-bdd" else 4
    if args.seed >= 2 ** 32 or any(seed >= 2 ** 32 for seed in args.seeds):
        parser.error("Seeds must be below 2^32")
    if args.mode == "prepare-bdd" and args.workers == 0:
        parser.error("prepare-bdd requires at least one worker")
    if args.mode == "synth-hrig":
        required.extend(("hrig_repo", "hrig_config", "hrig_ckpt", "gdm_ckpt", "vq_ckpt"))
        if (args.stage1_ckpt is None) != (args.stage2_ckpt is None):
            parser.error("D3 requires both --stage1-ckpt and --stage2-ckpt")
        if not 0 <= args.ddim_eta <= 1:
            parser.error("--ddim-eta must be in [0, 1]")
        if args.rain_pool_dir is None and args.rain_manifest is None:
            parser.error("Supply --rain-pool-dir or --rain-manifest")
    if args.mode == "spot-check":
        required.append("synth_dir")
    if args.mode == "train-eval-yolo":
        if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
            parser.error("Arms and seeds must be unique")
        if "," in args.device or args.device.startswith("["):
            parser.error("Equal-step training requires a single device")
        required.extend(arm.lower() + "_dir" for arm in args.arms if arm != "D0")
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        parser.error("Required for " + args.mode + ": " + ", ".join("--" + name.replace("_", "-") for name in missing))
    return parser, args


def main():
    sys.dont_write_bytecode = True
    parser, args = parse_args()
    try:
        MODES[args.mode](args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
