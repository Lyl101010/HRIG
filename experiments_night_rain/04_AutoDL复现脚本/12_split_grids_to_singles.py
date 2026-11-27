import argparse
from collections import Counter
from pathlib import Path

from PIL import Image


DEFAULT_ROOT = Path(r"d:\Obsidian\天气合成\03_实验记录与结果")
PHASE1 = Path("01_HRIGNet首轮推理验证")
WIDESCREEN = Path("02_Step3训练摸底与宽屏验证/widescreen")
CYCLE = Path("02_横向推理对照/CycleGAN_Turbo")
NIGHT = Path("03_夜间光照改进实验")
V3 = NIGHT / "v3_scaleup_1500"
DETECTION = Path("04_下游目标检测验证")

CYCLE_LABELS = {
    2048: ("original", "cyclegan_turbo", "hrignet_base", "hrignet_stage2_v2"),
    2560: ("original", "cyclegan_turbo", "intrinsicweather", "hrignet_base", "hrignet_stage2_v2"),
}
NIGHT_LABELS = ("original", "b0_eta1", "b1_eta0", "stage1", "stage2")
RTEST_LABELS = ("gt", "d0", "d1_20", "d2", "d2_res20", "d3_res20")


def grid_files(directory, pattern):
    return sorted(path for path in directory.glob(pattern)
                  if path.is_file() and path.resolve() == path)


def split_results(root, *, include_spot_checks=False, remove_grids=False, dry_run=False):
    root = root.resolve(strict=True)
    counts = Counter()
    sources = []

    def export(source, image, folder, names, *, columns, tile_size=None,
               header=0, inset=0, aliases=None):
        rows = len(names) // columns
        if tile_size is None:
            width, remainder = divmod(image.width, columns)
            if remainder:
                raise ValueError(f"{source}: width {image.width} is not divisible by {columns}")
            tile_size = width, image.height
        width, height = tile_size
        expected = columns * width, header + rows * height + inset
        if image.size != expected:
            raise ValueError(f"{source}: expected {expected}, got {image.size}")

        for index, name in enumerate(names):
            row, col = divmod(index, columns)
            x, y = col * width, header + row * height
            destinations = [(folder, name)]
            if aliases and index in aliases:
                destinations.append(aliases[index])
            if not dry_run:
                with image.crop((x, y, x + width, y + height)).convert("RGB") as tile:
                    tile.info.clear()
                    for out_folder, relative_path in destinations:
                        target = out_folder / relative_path
                        if target.resolve() != target:
                            raise ValueError(f"{target}: redirected output path")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        tile.save(target, format="PNG")
            for out_folder, _ in destinations:
                counts[out_folder.relative_to(root)] += 1
        sources.append(source)

    for directory, labels in (
        (WIDESCREEN, ("input", "official", "overlap")),
        (V3 / "widescreen_adapted", ("input", "official", "overlap_base", "overlap_adapted")),
    ):
        for source in grid_files(root / directory, "*_comparison.png"):
            stem = source.stem.removesuffix("_comparison")
            with Image.open(source) as image:
                export(source, image, source.parent / "singles",
                       [f"{stem}_{label}.png" for label in labels], columns=len(labels))

    for source in grid_files(root / CYCLE / "grids", "*_compare.png"):
        stem = source.stem.removesuffix("_compare")
        with Image.open(source) as image:
            labels = CYCLE_LABELS.get(image.width)
            if labels is None:
                raise ValueError(f"{source}: expected a width of 2048 or 2560, got {image.width}")
            aliases = None
            if image.width == 2560:
                aliases = {
                    0: (root / PHASE1 / "singles" / "inputs", f"{stem}.png"),
                    2: (root / PHASE1 / "singles" / "intrinsicweather", f"{stem}.png"),
                }
            export(source, image, root / CYCLE / "singles",
                   [Path(stem) / f"{label}.png" for label in labels],
                   columns=len(labels), tile_size=(512, 512), header=28, aliases=aliases)

    night_grids = (
        NIGHT / "grids",
        NIGHT / "v2_raingated" / "grids",
        V3 / "eval_3seed_grids",
    )
    for directory in night_grids:
        folder = root / directory.with_name(directory.name.removesuffix("grids") + "singles")
        for source in grid_files(root / directory, "*.png"):
            with Image.open(source) as image:
                export(source, image, folder,
                       [Path(source.stem) / f"{label}.png" for label in NIGHT_LABELS],
                       columns=5, tile_size=(256, 256), header=28, inset=236)

    for source in grid_files(root / DETECTION / "rtest_qualitative", "*_rtest_pred.png"):
        stem = source.stem.removesuffix("_rtest_pred")
        with Image.open(source) as image:
            export(source, image, source.parent / "singles",
                   [Path(stem) / f"{label}.png" for label in RTEST_LABELS],
                   columns=6, tile_size=(640, 360), header=28)

    if include_spot_checks:
        for source in grid_files(root / DETECTION / "spot_checks", "*/contact_sheet_*.png"):
            names = [f"{source.stem}_r{row}_c{col}.png"
                     for row in range(1, 6) for col in range(1, 6)]
            with Image.open(source) as image:
                export(source, image, source.parent / "singles", names,
                       columns=5, tile_size=(320, 180))

    if remove_grids and not dry_run:
        sources.extend(grid_files(root / PHASE1 / "grids", "*.png"))
        for source in sources:
            source.unlink()
        for directory in (PHASE1 / "grids", CYCLE / "grids", *night_grids):
            path = root / directory
            if path.is_dir() and path.resolve() == path and not any(path.iterdir()):
                path.rmdir()
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description="Split archived grid PNGs into RGB tiles.")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--include-spot-checks", action="store_true")
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument("--remove-grids", action="store_true")
    retention.add_argument("--keep-grids", dest="remove_grids", action="store_false")
    parser.set_defaults(remove_grids=False)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    counts = split_results(args.results_root, include_spot_checks=args.include_spot_checks,
                           remove_grids=args.remove_grids, dry_run=args.dry_run)
    action = "Would write" if args.dry_run else "Wrote"
    for folder, count in sorted(counts.items()):
        print(f"{folder}: {count}")
    print(f"{action} {sum(counts.values())} single PNGs.")


if __name__ == "__main__":
    main()
