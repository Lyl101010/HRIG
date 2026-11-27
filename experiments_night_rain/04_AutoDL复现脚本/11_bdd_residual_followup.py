import argparse
import hashlib
import importlib
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


pipeline = importlib.import_module("10_bdd_night_detect_pipeline")
ARMS = ("D3_res50", "D3_res20", "D1_20", "D2_res20")
ARM_DIR_ARGS = dict(zip(ARMS, ("d3_res_dir", "d3_res_dir", "d1_dir", "d2_res_dir")))


def rain_mask(left, right, halo_radius, streak_boost):
    tile_shape = (pipeline.TILE, pipeline.TILE, 3)
    alpha = pipeline.stitch_tiles(np.broadcast_to(left[..., None], tile_shape),
                                  np.broadcast_to(right[..., None], tile_shape))[..., 0]
    seeds = Image.fromarray((alpha >= 3).astype(np.uint8) * 255)
    halo = seeds.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(halo_radius))
    halo = np.asarray(halo, dtype=np.float32) / 255.0
    halo[halo < 0.02] = 0.0
    return np.clip(np.maximum(alpha.astype(np.float32) / 255.0 * streak_boost, halo * 0.90),
                   0.0, 1.0)[..., None]


def synth_d3_res(args):
    started = time.perf_counter()
    rows = pipeline.read_bdd(args.bdd_dir)["C_train"]
    if not rows:
        raise ValueError("C_train is empty")
    pipeline.verify_synth_output(args.bdd_dir, args.out_dir)
    if args.out_dir.resolve() == args.d3_dir.resolve():
        raise ValueError("Residual output must be separate from D3")
    buckets = pipeline.rain_pool(args)
    covered, total_weight = 0, 0.0
    for row in rows:
        name = row["filename"]
        rng = pipeline.image_rng(args.seed, name)
        paths = buckets[int(rng.choice(list(buckets)))]
        left, right = pipeline.aligned_rain_tiles(paths[int(rng.integers(len(paths)))], rng)
        mask = rain_mask(left, right, args.halo_radius, args.streak_boost)
        original = np.asarray(pipeline.read_rgb(pipeline.bdd_image(args.bdd_dir, "C_train", row)),
                              dtype=np.float32)
        d3 = np.asarray(pipeline.read_rgb(args.d3_dir / name), dtype=np.float32)
        pixels = np.rint(original * (1.0 - mask) + d3 * mask).clip(0, 255).astype(np.uint8)
        pipeline.save_clean(Image.fromarray(pixels), args.out_dir / name)
        covered += np.count_nonzero(mask)
        total_weight += mask.sum(dtype=np.float64)

    total_pixels = len(rows) * math.prod(pipeline.SIZE)
    pipeline.write_json(args.out_dir / "synth_d3_res_metrics.json", {
        "seed": args.seed, "count": len(rows), "halo_radius": args.halo_radius, "streak_boost": args.streak_boost,
        "mean_mask_coverage": covered / total_pixels, "mean_mask_weight": total_weight / total_pixels,
        "exact_orig_pixel_fraction": (total_pixels - covered) / total_pixels,
        "total_seconds": time.perf_counter() - started,
    })


def stratified_synth_names(rows, split_seed):
    groups = {scene: [] for scene in pipeline.SCENES}
    for row in rows:
        groups[row["scene"]].append(row["filename"])
    proportions = np.array([len(names) for names in groups.values()]) / len(rows)
    _, quotas = pipeline.rounded_scene_targets([round(0.4 * len(rows))], proportions)
    rng = np.random.default_rng(split_seed)
    return {name for names, quota in zip(groups.values(), quotas[0])
            for name in rng.permutation(sorted(names))[:quota]}


def build_followup_dataset(bdd_dir, out_dir, arm, d3_res_dir=None, rows=None, split_seed=42,
                           *, d1_dir=None, d2_res_dir=None):
    if arm not in ARMS:
        raise ValueError(f"Unknown follow-up arm: {arm}")
    source_dirs = {"d3_res_dir": d3_res_dir, "d1_dir": d1_dir, "d2_res_dir": d2_res_dir}
    dir_arg = ARM_DIR_ARGS[arm]
    synth_dir = source_dirs[dir_arg]
    if synth_dir is None:
        raise ValueError(f"{arm} requires --{dir_arg.replace('_', '-')}")
    if rows is None:
        rows = pipeline.read_bdd(bdd_dir)["C_train"]
    if not rows:
        raise ValueError("C_train is empty")
    selected = ({row["filename"] for row in rows} if arm == "D3_res50"
                else stratified_synth_names(rows, split_seed))
    image_dir, label_dir = out_dir / "images" / "train", out_dir / "labels" / "train"
    train_images, train_labels = [], set()
    for row in rows:
        original = pipeline.bdd_image(bdd_dir, "C_train", row)
        label = bdd_dir / "labels" / "C_train" / original.with_suffix(".txt").name
        use_synth = original.name in selected
        second = synth_dir / original.name if use_synth else original
        if (not pipeline.valid_jpeg(original, pipeline.SIZE)
                or (use_synth and not pipeline.valid_jpeg(second, pipeline.SIZE))):
            raise OSError(f"Missing or invalid training JPEG for {arm}: {original} / {second}")
        for prefix, source in (("orig_a_", original), ("synth_" if use_synth else "orig_b_", second)):
            image_path = image_dir / (prefix + original.name)
            label_path = label_dir / image_path.with_suffix(".txt").name
            pipeline.link_file(source, image_path)
            pipeline.link_file(label, label_path)
            train_images.append(image_path)
            train_labels.add(label_path)
    expected = 2 * len(rows)
    if (len(train_images) != expected or len(train_labels) != expected
            or set(image_dir.glob("*.jpg")) != set(train_images) or set(label_dir.glob("*.txt")) != train_labels):
        raise ValueError(f"{arm} must contain exactly two images and two labels per C_train record")
    return train_images


def train_eval_followup(args):
    splits = pipeline.read_bdd(args.bdd_dir)
    rows = splits["C_train"]
    if not rows:
        raise ValueError("C_train is empty")
    root = args.out_dir.resolve()
    train_count = 2 * len(rows)
    lock_digest = hashlib.sha256((args.bdd_dir / "split_manifest.json").read_bytes()).hexdigest()
    weights = Path(args.weights)
    common = {"train_images": train_count, "bdd_dir": str(args.bdd_dir.resolve()), "split_sha256": lock_digest,
              "expected_optimizer_steps": args.epochs * math.ceil(train_count / args.batch),
              "weights": str(weights.resolve()) if weights.is_file() else args.weights,
              "epochs": args.epochs, "batch": args.batch, "imgsz": args.imgsz,
              "workers": args.workers, "device": args.device}
    runs, incomplete = {}, {}
    source_dirs = {ARM_DIR_ARGS[arm]: getattr(args, ARM_DIR_ARGS[arm]) for arm in args.arms}
    for arm in args.arms:
        config = {**common, "synth_dir": str(source_dirs[ARM_DIR_ARGS[arm]].resolve())}
        if arm != "D3_res50":
            config["split_seed"] = args.split_seed
        for seed in args.seeds:
            run_dir = root / f"{arm}_seed{seed}"
            result_path = run_dir / "eval_result.json"
            if args.resume and result_path.is_file():
                result = pipeline.read_json(result_path)
                if (result["config"] != config or result["arm"] != arm or result["seed"] != seed
                        or result["optimizer_steps"] != common["expected_optimizer_steps"]
                        or set(result["tests"]) != {"R_test", "C_test"}):
                    raise ValueError(f"Completed run does not match the current protocol: {result_path}")
                runs[arm, seed] = result
            else:
                incomplete[arm, seed] = (run_dir, config)

    if incomplete:
        datasets = root / "datasets"
        lists = pipeline.locked_yolo_lists(args.bdd_dir, datasets, splits)
        train_yamls, eval_yamls = {}, {}
        for arm, _ in incomplete:
            if arm in train_yamls:
                continue
            arm_dir = datasets / arm
            if arm != "D3_res50":
                arm_dir = arm_dir / f"split{args.split_seed}"
            images = build_followup_dataset(args.bdd_dir, arm_dir, arm, rows=rows,
                                            split_seed=args.split_seed, **source_dirs)
            train_yamls[arm] = arm_dir / "dataset.yaml"
            pipeline.write_yolo_yaml(train_yamls[arm], images[0].parent, lists["C_dev"])
        for split in ("R_test", "C_test"):
            eval_yamls[split] = datasets / f"{split}.yaml"
            pipeline.write_yolo_yaml(eval_yamls[split], lists["C_dev"], lists[split])
        for (arm, seed), (run_dir, config) in incomplete.items():
            result = pipeline.train_yolo_run(args, arm, seed, train_yamls[arm], eval_yamls, splits, config, run_dir)
            if result["optimizer_steps"] != config["expected_optimizer_steps"]:
                raise RuntimeError(f"{arm} seed {seed}: expected {config['expected_optimizer_steps']} optimizer "
                                   f"steps, got {result['optimizer_steps']}")
            pipeline.write_json(run_dir / "eval_result.json", result)
            runs[arm, seed] = result
    summary = {}
    for arm in args.arms:
        results = [runs[arm, seed] for seed in args.seeds]
        summary[arm] = {"per_seed": results,
                        "aggregate": pipeline.summarize_metrics([result["tests"] for result in results])}
    pipeline.write_json(root / getattr(args, "summary_name", "yolo_followup_summary.json"),
                        {"config": common, "arms": summary})


def select_rtest_rows(rows, count, seed):
    required = {pipeline.CLASSES.index(name) for name in ("pedestrian", "car")}
    traffic = {pipeline.CLASSES.index(name) for name in ("traffic light", "traffic sign")}

    def rank(row):
        classes = {box["class_id"] for box in row["boxes"]}
        return required <= classes and bool(classes & traffic), len(row["boxes"])

    ordered = sorted(rows, key=lambda row: row["filename"])
    random.Random(seed).shuffle(ordered)
    return sorted(ordered, key=rank, reverse=True)[:count]


def predict_rtest(detector, paths, args):
    expected = {Path(path).name for path in paths}
    predictions = {}
    for result in detector.predict(paths, stream=True, conf=args.conf, iou=args.iou,
                                   imgsz=args.imgsz, device=args.device, verbose=False):
        name = Path(result.path).name
        if name not in expected or name in predictions or tuple(result.orig_shape) != pipeline.SIZE[::-1]:
            raise RuntimeError(f"Unexpected prediction result: {result.path}")
        boxes = []
        for xywh, class_id, score in zip(result.boxes.xywhn.cpu().tolist(), result.boxes.cls.cpu().tolist(),
                                         result.boxes.conf.cpu().tolist()):
            cx, cy, w, h = xywh
            if w > 0 and h > 0 and score >= args.conf:
                boxes.append({"class_id": int(class_id), "bbox": [cx - w / 2, cy - h / 2, w, h],
                              "score": float(score)})
        predictions[name] = boxes
    if predictions.keys() != expected:
        raise RuntimeError("Predictions do not cover all selected R_test images")
    return predictions


def render_rtest_compare(args):
    rows = select_rtest_rows(pipeline.read_bdd(args.bdd_dir)["R_test"], args.num_images, args.seed)
    if not rows:
        raise ValueError("R_test is empty")
    from ultralytics import YOLO

    paths = [str(pipeline.bdd_image(args.bdd_dir, "R_test", row).absolute()) for row in rows]
    predictions = {}
    for label, weights in args.model_spec:
        predictions[label] = predict_rtest(YOLO(str(weights)), paths, args)

    width, height = pipeline.SIZE
    header = 28
    images = []
    for index, (row, path) in enumerate(zip(rows, paths), start=1):
        name = row["filename"]
        original = pipeline.read_rgb(Path(path))
        columns = [("GT", row["boxes"])]
        columns.extend((label, by_image[name]) for label, by_image in predictions.items())
        grid = Image.new("RGB", (width * len(columns), height + header), (24, 24, 24))
        heading = ImageDraw.Draw(grid)
        model_counts = {}
        for column, (label, boxes) in enumerate(columns):
            offset = width * column
            panel = original.copy()
            draw = ImageDraw.Draw(panel)
            for box in boxes:
                x1, y1, x2, y2 = pipeline.pixel_bounds(box, pipeline.SIZE)
                draw.rectangle((x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)),
                               outline=pipeline.BOX_COLORS[box["class_id"]], width=2)
            grid.paste(panel, (offset, header))
            heading.text((offset + 10, header // 2), f"{label} ({len(boxes)} boxes)",
                         fill="white", anchor="lm")
            if column:
                counts = Counter(box["class_id"] for box in boxes)
                model_counts[label] = {"detection_count": len(boxes),
                                       "per_class": {name: counts[i] for i, name in enumerate(pipeline.CLASSES)}}
        output = f"{index:02d}_{Path(name).stem}_rtest_pred.png"
        pipeline.save_clean(grid, args.out_dir / output, "PNG")
        images.append({"filename": name, "grid": output, "gt_box_count": len(row["boxes"]), "models": model_counts})

    pipeline.write_json(args.out_dir / "rtest_compare_summary.json",
                        {"seed": args.seed, "conf": args.conf, "iou": args.iou, "imgsz": args.imgsz,
                         "models": {label: str(weights) for label, weights in args.model_spec}, "images": images})


def parse_model_spec(value):
    label, _, weights = value.partition("=")
    label, weights = label.strip(), weights.strip()
    if not label or label == "GT" or not weights:
        raise argparse.ArgumentTypeError("Expected LABEL=WEIGHTS_PATH with a label other than GT")
    return label, Path(weights)


MODES = {"synth-d3-res": synth_d3_res, "train-eval-followup": train_eval_followup,
         "render-rtest-compare": render_rtest_compare}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="BDD100K D3 residual follow-up")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--bdd-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    synth = parser.add_argument_group("synth-d3-res")
    for name in ("d3-dir", "rain-manifest", "rain-root", "rain-pool-dir"):
        synth.add_argument("--" + name, type=Path)
    parser.add_argument("--seed", type=pipeline.nonnegative_int, default=42)
    synth.add_argument("--halo-radius", type=float, default=1.2)
    synth.add_argument("--streak-boost", type=float, default=1.35)

    yolo = parser.add_argument_group("train-eval-followup")
    yolo.add_argument("--d3-res-dir", type=Path)
    yolo.add_argument("--d1-dir", type=Path)
    yolo.add_argument("--d2-res-dir", type=Path)
    yolo.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS[:2]))
    yolo.add_argument("--seeds", type=pipeline.nonnegative_int, nargs="+", default=[42, 123, 2026])
    yolo.add_argument("--split-seed", type=pipeline.nonnegative_int, default=42)
    yolo.add_argument("--weights", default="yolov8s.pt")
    yolo.add_argument("--epochs", type=pipeline.positive_int, default=40)
    yolo.add_argument("--batch", type=pipeline.positive_int, default=16)
    parser.add_argument("--imgsz", type=pipeline.positive_int, default=640)
    yolo.add_argument("--workers", type=pipeline.nonnegative_int, default=4)
    parser.add_argument("--device", default="0")
    yolo.add_argument("--resume", action="store_true")
    yolo.add_argument("--summary-name", default="yolo_followup_summary.json")
    render = parser.add_argument_group("render-rtest-compare")
    render.add_argument("--model-spec", action="append", type=parse_model_spec)
    render.add_argument("--num-images", type=pipeline.positive_int, default=6)
    render.add_argument("--conf", type=float, default=0.25)
    render.add_argument("--iou", type=float, default=0.7)
    args = parser.parse_args(argv)
    if args.mode == "synth-d3-res":
        if args.d3_dir is None:
            parser.error("synth-d3-res requires --d3-dir")
        if args.rain_manifest is None and args.rain_pool_dir is None:
            parser.error("Supply --rain-manifest or --rain-pool-dir")
        if any(not math.isfinite(value) or value < 0 for value in (args.halo_radius, args.streak_boost)):
            parser.error("--halo-radius and --streak-boost must be finite and nonnegative")
    elif args.mode == "train-eval-followup":
        for arm in args.arms:
            dir_arg = ARM_DIR_ARGS[arm]
            if getattr(args, dir_arg) is None:
                parser.error(f"{arm} requires --{dir_arg.replace('_', '-')}")
        if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
            parser.error("Arms and seeds must be unique")
        if "," in args.device or args.device.startswith("["):
            parser.error("Equal-step training requires a single device")
        summary_name = Path(args.summary_name)
        if not summary_name.name or summary_name.name != args.summary_name or summary_name.name == "..":
            parser.error("--summary-name must be a filename")
    else:
        if not args.model_spec:
            parser.error("render-rtest-compare requires --model-spec")
        if len({label for label, _ in args.model_spec}) != len(args.model_spec):
            parser.error("Model labels must be unique")
        if not all(0 <= value <= 1 for value in (args.conf, args.iou)):
            parser.error("--conf and --iou must be between 0 and 1")
    if any(seed >= 2 ** 32 for seed in (args.seed, args.split_seed, *args.seeds)):
        parser.error("Seeds must be below 2^32")
    return parser, args


def main(argv=None):
    parser, args = parse_args(argv)
    try:
        MODES[args.mode](args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
