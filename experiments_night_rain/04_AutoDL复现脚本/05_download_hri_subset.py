import argparse
import json
import math
import random
import shutil
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from PIL import Image


BASE_URL = "https://hf-mirror.com/datasets/Ian824/High-Resolution-Rainy-Image/resolve/main/HRIDataset/"
IMAGE_FIELDS = ("background", "rainy_image", "rain_layer")
DEPTH_FIELDS = ("depth", "rainy_depth")
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"


def read_manifest(path):
    with path.open(encoding="utf-8-sig") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty list of HRI records in {path}")
    required = {"scene", "sequence", "intensity", "wind", *IMAGE_FIELDS, *DEPTH_FIELDS}
    if any(not isinstance(row, dict) or not required.issubset(row) for row in rows):
        raise ValueError(f"Incomplete HRI records in {path}")
    return rows


def verify_image(path):
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()


def download(base_url, root, relative, verify):
    target = root / relative
    if target.is_file() and target.stat().st_size:
        try:
            verify(target)
        except (OSError, ValueError, SyntaxError):
            pass
        else:
            return False

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as stream:
        partial = Path(stream.name)
    try:
        url = base_url.rstrip("/") + "/" + quote(relative.as_posix(), safe="/")
        request = Request(url, headers={"User-Agent": USER_AGENT})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=90) as response, partial.open("wb") as stream:
                    expected_size = response.headers.get("Content-Length")
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
                size = partial.stat().st_size
                if not size or (expected_size is not None and size != int(expected_size)):
                    raise OSError("Empty or incomplete download")
                verify(partial)
                partial.replace(target)
                return True
            except (OSError, HTTPException) as exc:
                if isinstance(exc, HTTPError):
                    exc.close()
                    if exc.code not in (403, 408, 425, 429) and not 500 <= exc.code < 600:
                        raise
                if attempt == 2:
                    raise
                time.sleep(0.5 * 2 ** attempt)
    except (OSError, HTTPException, ValueError, SyntaxError) as exc:
        raise OSError(f"{relative.as_posix()}: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)


def balanced_rows(rows, count, seed, allow_fewer=False):
    buckets = defaultdict(list)
    for row in rows:
        buckets[(str(row["scene"]), str(row["intensity"]))].append(row)
    rng = random.Random(seed)
    selected = []
    for bucket, records in sorted(buckets.items()):
        if len(records) < count and not allow_fewer:
            raise ValueError(f"{bucket} contains {len(records)} records, fewer than {count}")
        selected.extend(rng.sample(records, min(count, len(records))))
    return selected, len(buckets)


def relative_image_path(value):
    if not isinstance(value, str) or any(char in value for char in "\\:\0"):
        raise ValueError(f"Invalid HRI file path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Invalid HRI file path: {value!r}")
    return path


def write_manifest(path, rows):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".part", delete=False) as stream:
        partial = Path(stream.name)
    try:
        partial.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def mean_luminance(path):
    with Image.open(path) as image:
        histogram = image.convert("RGB").histogram()
        pixels = image.width * image.height
    means = [sum(value * count for value, count in enumerate(histogram[start:start + 256])) / (255 * pixels)
             for start in (0, 256, 512)]
    return math.fsum(weight * mean for weight, mean in zip((0.2126, 0.7152, 0.0722), means))


def prepare(args):
    manifests = (("trainset", args.train_per_bucket), ("testset", args.val_per_bucket))
    selected = {}
    for index, (name, count) in enumerate(manifests):
        relative = PurePosixPath(name + ".json")
        download(args.base_url, args.out_dir, relative, read_manifest)
        rows, bucket_count = balanced_rows(read_manifest(args.out_dir / relative), count, args.seed + index,
                                           allow_fewer=getattr(args, "allow_fewer", False))
        selected[name] = rows
        print(f"{name}: {len(rows)} records across {bucket_count} buckets")

    fields = IMAGE_FIELDS + DEPTH_FIELDS if args.include_depth else IMAGE_FIELDS
    paths = sorted({relative_image_path(row[field]) for rows in selected.values()
                    for row in rows for field in fields})
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, args.base_url, args.out_dir, path, verify_image) for path in paths]
        downloaded = sum(future.result() for future in futures)
    for name, rows in selected.items():
        write_manifest(args.out_dir / (name + "_sub.json"), rows)
    print(f"Verified {len(paths)} files ({downloaded} downloaded, {len(paths) - downloaded} cached)")
    if getattr(args, "build_night_manifest", False):
        backgrounds = {relative_image_path(row["background"]) for rows in selected.values() for row in rows}
        night = {path for path in backgrounds if mean_luminance(args.out_dir / path) <= args.max_mean_y}
        for name, rows in selected.items():
            filtered = [row for row in rows if relative_image_path(row["background"]) in night]
            filename = name + "_night.json"
            write_manifest(args.out_dir / filename, filtered)
            print(f"{filename}: {len(filtered)}/{len(rows)} records (mean Y <= {args.max_mean_y:g})")


def main():
    parser = argparse.ArgumentParser(description="Download balanced train and validation subsets of HRIDataset.")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-per-bucket", type=int, default=2)
    parser.add_argument("--val-per-bucket", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-depth", action="store_true")
    parser.add_argument("--allow-fewer", action="store_true")
    parser.add_argument("--build-night-manifest", action="store_true")
    parser.add_argument("--max-mean-y", type=float, default=0.36)
    args = parser.parse_args()
    if min(args.train_per_bucket, args.val_per_bucket, args.workers) < 1:
        parser.error("Bucket sizes and workers must be positive")
    if not math.isfinite(args.max_mean_y) or not 0 <= args.max_mean_y <= 1:
        parser.error("--max-mean-y must be in [0, 1]")
    try:
        prepare(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
