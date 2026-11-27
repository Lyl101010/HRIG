import argparse
import json
import random
import re
import shutil
from pathlib import Path

from PIL import Image


SIZE = 512
BICUBIC = getattr(Image, "Resampling", Image).BICUBIC
LEVELS = ("light", "medium", "heavy")
EXTENSIONS = {".jpg", ".jpeg", ".png"}
WIND_NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
WIND_TOKEN = re.compile(
    rf"(?<![a-z0-9])wind[ _]*({WIND_NUMBER}(?:_{WIND_NUMBER})*)"
    r"(?=$|[\\/ _-]|\.[a-z][a-z0-9]*$)", re.IGNORECASE
)


def images_in(root, recursive=False):
    if not root.is_dir():
        raise ValueError("Image directory does not exist: {}".format(root))
    paths = root.rglob("*") if recursive else root.iterdir()
    return sorted(path for path in paths if path.is_file() and path.suffix.lower() in EXTENSIONS)


def bdd_inputs(root, labels_path):
    paths_by_name = {}
    for path in images_in(root, recursive=True):
        paths_by_name.setdefault(path.name, []).append(path)
    groups = {"clear": [], "rainy": []}
    seen = set()
    for record in json.loads(labels_path.read_text(encoding="utf-8-sig")):
        attributes = record.get("attributes") or {}
        weather = attributes.get("weather")
        name = record.get("name")
        if attributes.get("timeofday") != "night" or weather not in groups or name in seen:
            continue
        matches = paths_by_name.get(name, [])
        if len(matches) > 1:
            raise ValueError("Multiple BDD images named {}; use a single image split".format(name))
        if matches:
            groups[weather].append(matches[0])
            seen.add(name)
    return sorted(groups["clear"]), sorted(groups["rainy"])


def parse_wind(source_name):
    match = WIND_TOKEN.search(source_name)
    return match.group(1) if match else "unknown"


def center_crop(image):
    left = (image.width - SIZE) // 2
    top = (image.height - SIZE) // 2
    return image.crop((left, top, left + SIZE, top + SIZE))


def alpha_crop_mask(image):
    if "A" in image.getbands():
        channel = image.getchannel("A")
    elif "transparency" in image.info:
        channel = image.convert("RGBA").getchannel("A")
    else:
        channel = image.convert("L")
    return center_crop(channel)


def save_clean_png(image, path):
    rgb = image.convert("RGB")
    Image.frombytes("RGB", rgb.size, rgb.tobytes()).save(path)


def mask_density(path, mode="resize"):
    with Image.open(path) as image:
        if mode == "alpha-crop":
            histogram = alpha_crop_mask(image).histogram()
            return sum(histogram[3:]) / sum(histogram)
        histogram = image.convert("RGB").getchannel("R").histogram()
    return (sum(histogram) - histogram[0]) / sum(histogram)


def select_masks(root, count, rng, mode="resize"):
    by_level = {level: [] for level in LEVELS}
    unlabelled = []
    for path in images_in(root, recursive=True):
        tokens = re.findall(r"[a-z]+", path.relative_to(root).as_posix().lower())
        matches = [level for level in LEVELS if level in tokens]
        if len(matches) == 1:
            by_level[matches[0]].append(path)
        else:
            unlabelled.append(path)

    chosen = {level: rng.sample(paths, min(count, len(paths))) for level, paths in by_level.items()}
    if any(len(paths) < count for paths in chosen.values()):
        ranked = sorted(unlabelled, key=lambda path: (mask_density(path, mode), path))
        # Reserve enough distinct masks for each level before assigning density quantiles.
        missing = [count - len(chosen[level]) for level in LEVELS]
        if len(ranked) < sum(missing):
            raise ValueError("Need {} masks per level; too few labelled or unlabelled masks".format(count))
        remaining = len(ranked) - sum(missing)
        start = 0
        for index, level in enumerate(LEVELS):
            stop = start + missing[index] + (remaining + 2 - index) // 3
            chosen[level].extend(rng.sample(ranked[start:stop], missing[index]))
            start = stop

    return [(level, path) for level in LEVELS for path in chosen[level]]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_yaml(path, root, manifest, read_images):
    data_root = json.dumps(root.as_posix(), ensure_ascii=False)
    json_file = json.dumps(manifest.as_posix(), ensure_ascii=False)
    path.write_text(
        "data:\n"
        "  target: main.DataModuleFromConfig\n"
        "  params:\n"
        "    batch_size: 1\n"
        "    num_workers: 0\n"
        "    validation:\n"
        "      target: hrig_blender.data.rainReal.RainBlenderReal\n"
        "      params:\n"
        "        data_root: {}\n"
        "        json_file: {}\n"
        "        size: 512\n"
        "        readImg: {}\n".format(data_root, json_file, str(read_images).lower()),
        encoding="utf-8",
    )


def prepare(args):
    rng = random.Random(args.seed)
    if args.input_images_dir:
        image_root = args.input_images_dir.resolve()
        clear, rainy = images_in(image_root), []
    else:
        image_root = args.bdd_images_dir.resolve()
        clear, rainy = bdd_inputs(image_root, args.bdd_labels_json)
    if not clear:
        raise ValueError("No eligible input images")
    clear = rng.sample(clear, min(args.num_clear, len(clear)))
    rainy = rng.sample(rainy, min(args.num_rainy_ref, len(rainy)))

    mask_root = args.rain_streaks_dir.resolve()
    masks = select_masks(mask_root, args.masks_per_level, rng, args.mask_mode)
    root = args.output_dir.resolve()
    (root / "backgrounds").mkdir(parents=True, exist_ok=True)
    (root / "rain_streaks_512").mkdir(exist_ok=True)

    selected_masks = []
    for index, (level, source) in enumerate(masks, 1):
        relative = Path("rain_streaks_512") / "{:03d}_{}.png".format(index, source.stem)
        with Image.open(source) as image:
            mask_image = (alpha_crop_mask(image) if args.mask_mode == "alpha-crop"
                          else image.convert("RGB").resize((SIZE, SIZE), BICUBIC))
            save_clean_png(mask_image, root / relative)
        source_name = source.relative_to(mask_root).as_posix()
        selected_masks.append({
            "source": source_name,
            "intensity": level,
            "wind": parse_wind(source_name),
            "path": relative.as_posix(),
        })

    manifest, cropped_manifest = [], []
    if args.center_crop_512:
        (root / "backgrounds_512").mkdir(exist_ok=True)
    for index, source in enumerate(clear, 1):
        suffix = ".png" if source.suffix.lower() == ".png" else ".jpg"
        stem = "{:03d}_{}".format(index, source.stem)
        background = Path("backgrounds") / (stem + suffix)
        if suffix == ".png":
            with Image.open(source) as image:
                save_clean_png(image, root / background)
        else:
            shutil.copyfile(source, root / background)
        if args.center_crop_512:
            cropped = Path("backgrounds_512") / (stem + ".png")
            with Image.open(source) as image:
                save_clean_png(center_crop(image), root / cropped)
        for mask in selected_masks:
            record = {
                "wind": mask["wind"],
                "intensity": mask["intensity"],
                "background": background.as_posix(),
                "rain_mask": mask["path"],
                "rainy_image": mask["path"],
            }
            manifest.append(record)
            if args.center_crop_512:
                cropped_manifest.append(dict(record, background=cropped.as_posix()))

    manifest_path = root / "infer_manifest.json"
    write_json(manifest_path, manifest)
    write_yaml(root / "pred_bdd_night.yaml", root, manifest_path, False)
    write_yaml(root / "pred_bdd_night_resize.yaml", root, manifest_path, True)
    if args.center_crop_512:
        write_json(root / "infer_manifest_512.json", cropped_manifest)
    write_json(root / "input_list.json", {
        "seed": args.seed,
        "image_root": str(image_root),
        "clear": [path.relative_to(image_root).as_posix() for path in clear],
        "rainy_reference": [path.relative_to(image_root).as_posix() for path in rainy],
        "masks": selected_masks,
    })


def main():
    parser = argparse.ArgumentParser(description="Prepare HRIGNet Phase 1 night-rain inputs.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bdd-images-dir", type=Path)
    mode.add_argument("--input-images-dir", type=Path)
    parser.add_argument("--bdd-labels-json", type=Path)
    parser.add_argument("--rain-streaks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-clear", type=int, default=24)
    parser.add_argument("--num-rainy-ref", type=int, default=10)
    parser.add_argument("--masks-per-level", type=int, default=1)
    parser.add_argument("--mask-mode", choices=("resize", "alpha-crop"), default="resize")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--center-crop-512", action="store_true",
                        help="Also write infer_manifest_512.json for --data_json in predict_real.py.")
    args = parser.parse_args()
    if bool(args.bdd_images_dir) != bool(args.bdd_labels_json):
        parser.error("--bdd-images-dir and --bdd-labels-json must be supplied together")
    if args.num_clear < 1 or args.num_rainy_ref < 0 or args.masks_per_level < 1:
        parser.error("--num-clear and --masks-per-level must be positive; --num-rainy-ref may be zero")
    try:
        prepare(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, "{}\n".format(exc))


if __name__ == "__main__":
    main()
