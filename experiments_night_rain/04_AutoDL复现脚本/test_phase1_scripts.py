import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parent
SNAPSHOTS = SCRIPTS.parent / "99_原始资料与源码快照" / "源码与配置快照" / "HRIGNet"
PREPARE = SCRIPTS / "02_prepare_phase1_data.py"
PATCH_GRID = SCRIPTS / "03_phase1_patch_and_grid.py"
DOWNLOAD = SCRIPTS / "05_download_hri_subset.py"
BENCHMARK = SCRIPTS / "06_bench_train_3090.py"
TILED = SCRIPTS / "07_eval_widescreen_tiled.py"
TURBO = SCRIPTS / "09_eval_cyclegan_turbo.py"
BDD_DETECT = SCRIPTS / "10_bdd_night_detect_pipeline.py"
BDD_FOLLOWUP = SCRIPTS / "11_bdd_residual_followup.py"
KEYS = {"wind", "intensity", "background", "rain_mask", "rainy_image"}


def load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Phase1Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_cli(self, script, *args):
        process = subprocess.run([sys.executable, str(script), *map(str, args)],
                                 capture_output=True, encoding="utf-8")
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    @staticmethod
    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def image_inputs(self, named_masks):
        from PIL import Image, ImageDraw

        images = self.root / "images"
        masks = self.root / "masks"
        images.mkdir()
        masks.mkdir()
        for index in range(6):
            Image.new("RGB", (620, 580), (index * 30, 20, 60)).save(images / "{}.jpg".format(index))
        for index, level in enumerate(("light", "medium", "heavy"), 1):
            for variant in range(2):
                name = "{}_wind_{}.png".format(level if named_masks else "mask{}".format(index), variant)
                image = Image.new("L", (96, 48))
                ImageDraw.Draw(image).rectangle((0, 0, index * 24 + variant, 47), fill=210)
                image.save(masks / name)
        return images, masks

    def assert_manifest(self, output, expected_count):
        from PIL import Image

        manifest = self.read_json(output / "infer_manifest.json")
        self.assertEqual(len(manifest), expected_count)
        for record in manifest:
            self.assertEqual(set(record), KEYS)
            self.assertEqual(record["rain_mask"], record["rainy_image"])
            self.assertTrue((output / record["background"]).is_file())
            self.assertTrue(record["rainy_image"].startswith("rain_streaks_512/"))
            with Image.open(output / record["rainy_image"]) as mask:
                self.assertEqual((mask.mode, mask.size), ("RGB", (512, 512)))
        self.assertEqual({row["intensity"] for row in manifest}, {"light", "medium", "heavy"})
        return manifest

    def test_prepare_bdd_labels_filters_and_crops(self):
        from PIL import Image

        images, masks = self.image_inputs(named_masks=True)
        colors = [("night", "clear"), ("night", "clear"), ("night", "rainy"),
                  ("daytime", "clear"), ("daytime", "rainy"), ("night", "overcast")]
        labels = self.root / "labels.json"
        labels.write_text(json.dumps([
            {"name": "{}.jpg".format(index), "attributes": {"timeofday": time, "weather": weather}}
            for index, (time, weather) in enumerate(colors)
        ]), encoding="utf-8")
        output = self.root / "bdd"
        self.run_cli(PREPARE, "--bdd-images-dir", images, "--bdd-labels-json", labels,
                     "--rain-streaks-dir", masks, "--output-dir", output, "--num-rainy-ref", 1,
                     "--center-crop-512")
        manifest = self.assert_manifest(output, 6)
        inputs = self.read_json(output / "input_list.json")
        self.assertEqual(set(inputs["clear"]), {"0.jpg", "1.jpg"})
        self.assertEqual(inputs["rainy_reference"], ["2.jpg"])
        self.assertEqual(inputs["seed"], 42)
        crops = self.read_json(output / "infer_manifest_512.json")
        self.assertEqual(len(crops), len(manifest))
        for full, cropped in zip(manifest, crops):
            self.assertEqual(full, dict(cropped, background=full["background"]))
            with Image.open(output / full["background"]) as original, \
                    Image.open(output / cropped["background"]) as crop:
                self.assertEqual(original.size, (620, 580))
                self.assertEqual(crop.size, (512, 512))
                self.assertEqual(crop.tobytes(), original.crop((54, 34, 566, 546)).tobytes())
        for name, read_img in [("pred_bdd_night.yaml", "false"), ("pred_bdd_night_resize.yaml", "true")]:
            config = (output / name).read_text(encoding="utf-8")
            self.assertIn("target: hrig_blender.data.rainReal.RainBlenderReal", config)
            self.assertIn("size: 512", config)
            self.assertIn("readImg: " + read_img, config)
            self.assertIn((output / "infer_manifest.json").as_posix(), config)

    def test_prepare_flat_seed_and_density_fallback(self):
        images, masks = self.image_inputs(named_masks=False)
        outputs = [self.root / "flat-a", self.root / "flat-b"]
        for output in outputs:
            self.run_cli(PREPARE, "--input-images-dir", images, "--rain-streaks-dir", masks,
                         "--output-dir", output, "--num-clear", 2, "--seed", 19)
        self.assertEqual(self.assert_manifest(outputs[0], 6), self.assert_manifest(outputs[1], 6))
        inputs = self.read_json(outputs[0] / "input_list.json")
        self.assertEqual(inputs, self.read_json(outputs[1] / "input_list.json"))
        self.assertEqual(inputs["seed"], 19)
        self.assertEqual(inputs["rainy_reference"], [])
        self.assertEqual(len(set(inputs["clear"])), 2)
        for index, mask in enumerate(inputs["masks"], 1):
            self.assertTrue(mask["source"].startswith("mask{}".format(index)))

    def test_prepare_preserves_signed_decimal_and_vector_wind(self):
        from PIL import Image

        images, masks = self.root / "images", self.root / "masks"
        images.mkdir()
        Image.new("RGB", (512, 512)).save(images / "scene.png")
        expected = {"light": "-0.9", "medium": "0_0_0_0", "heavy": "+1.5"}
        for level, filename in (("light", "wind_-0.9"), ("medium", "wind_0_0_0_0"), ("heavy", "wind+1.5")):
            directory = masks / level / filename
            directory.mkdir(parents=True)
            Image.new("L", (512, 512), 32).save(directory / "layer.png")
        output = self.root / "output"
        self.run_cli(PREPARE, "--input-images-dir", images, "--rain-streaks-dir", masks, "--output-dir", output)
        manifest = self.assert_manifest(output, 3)
        self.assertEqual({row["intensity"]: row["wind"] for row in manifest}, expected)

    def test_alpha_crop_uses_native_mask_threshold_and_strips_png_metadata(self):
        from PIL import Image, ImageDraw, PngImagePlugin

        images, masks = self.root / "images", self.root / "masks"
        images.mkdir()
        masks.mkdir()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("Software", "fixture")
        Image.new("RGB", (640, 520)).save(images / "scene.png", pnginfo=metadata)
        fills = (3, 85, 180)
        for index, fill in enumerate(fills):
            image = Image.new("RGBA", (2048, 1024), (240, 3, 9, 2))
            draw = ImageDraw.Draw(image)
            draw.rectangle((768, 256, 800 + 60 * index, 767), fill=(0, 200, 99, fill))
            draw.rectangle((0, 0, 100, 100), fill=(255, 255, 255, 255))
            image.save(masks / f"sample_{2 - index}.png", pnginfo=metadata)
        output = self.root / "output"
        self.run_cli(PREPARE, "--input-images-dir", images, "--rain-streaks-dir", masks,
                     "--output-dir", output, "--mask-mode", "alpha-crop", "--center-crop-512")
        for index, record in enumerate(self.assert_manifest(output, 3)):
            with Image.open(output / record["rain_mask"]) as actual, \
                    Image.open(masks / f"sample_{2 - index}.png") as source:
                expected = source.getchannel("A").crop((768, 256, 1280, 768))
                self.assertEqual(actual.tobytes(), expected.convert("RGB").tobytes())
                self.assertEqual(actual.getpixel((0, 0)), (fills[index],) * 3)
                self.assertEqual(actual.getpixel((511, 0)), (2, 2, 2))
        for path in output.rglob("*.png"):
            with Image.open(path) as image:
                self.assertEqual(image.info, {})

    def test_step3_cli_and_python38_syntax(self):
        flags = {
            DOWNLOAD: ("--base-url", "--out-dir", "--train-per-bucket", "--val-per-bucket", "--include-depth"),
            BENCHMARK: ("--hrig-repo", "--train-json", "--val-json", "--gdm-ckpt", "--hrig-ckpt",
                        "--vq-ckpt", "--gdm-config", "--hrig-config", "--stage", "--output-json"),
            TILED: ("--image", "--rain-mask", "--out-dir", "--ddim-eta", "--official-eta"),
        }
        for path, expected in flags.items():
            with self.subTest(script=path.name):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 8))
                result = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, encoding="utf-8")
                self.assertEqual(result.returncode, 0, result.stderr)
                for flag in expected:
                    self.assertIn(flag, result.stdout)

    def test_download_balanced_subset_and_verify_cached_images(self):
        from PIL import Image

        source = self.root / "source"
        source.mkdir()
        rows = []
        for scene in ("city street", "lane"):
            (source / scene).mkdir()
            for intensity in (10, 50):
                for frame in range(2):
                    stem = f"{scene}/{intensity}_{frame}"
                    row = {"scene": scene, "sequence": "front", "intensity": intensity, "wind": "wind_0_0_0_0"}
                    for field in ("background", "rainy_image", "rain_layer", "depth", "rainy_depth"):
                        row[field] = f"{stem}_{field}.png"
                        Image.new("RGBA", (8, 8), (20, 40, 60, 80)).save(source / row[field])
                    rows.append(row)
        for name in ("trainset.json", "testset.json"):
            (source / name).write_text(json.dumps(rows), encoding="utf-8")
        output = self.root / "subset"
        command = ("--base-url", source.as_uri(), "--out-dir", output,
                   "--train-per-bucket", 2, "--val-per-bucket", 1, "--workers", 2)
        self.run_cli(DOWNLOAD, *command)
        train = self.read_json(output / "trainset_sub.json")
        validation = self.read_json(output / "testset_sub.json")
        self.assertEqual(len(train), 8)
        self.assertEqual({(row["scene"], row["intensity"]) for row in validation},
                         {("city street", 10), ("city street", 50), ("lane", 10), ("lane", 50)})
        self.assertEqual(len(validation), 4)
        self.assertFalse((output / train[0]["depth"]).exists())
        cached = output / train[0]["rain_layer"]
        good = cached.read_bytes()
        cached.write_bytes(good[:30])
        self.run_cli(DOWNLOAD, *command, "--include-depth")
        self.assertEqual(cached.read_bytes(), good)
        self.assertEqual(train, self.read_json(output / "trainset_sub.json"))
        self.assertTrue((output / train[0]["depth"]).is_file())
        self.assertEqual(list(output.rglob("*.part")), [])

    def test_download_sends_user_agent_and_retries(self):
        import io
        from urllib.error import HTTPError, URLError
        from unittest.mock import patch

        downloader = load_script(DOWNLOAD)
        source = "https://hf-mirror.com/data/rain%20layer.png"
        response = io.BytesIO(b"fixture")
        response.headers = {"Content-Length": "7"}
        errors = (HTTPError(source, 403, "Forbidden", None, None), URLError("timeout"))
        file = self.root / "rain layer.png"
        with patch.object(downloader, "urlopen", side_effect=[*errors, response]) as get, \
                patch.object(downloader.time, "sleep") as delay:
            downloaded = downloader.download("https://hf-mirror.com/data/", self.root, file.relative_to(self.root),
                                             lambda path: self.assertEqual(path.read_bytes(), b"fixture"))
        self.assertTrue(downloaded)
        self.assertEqual(file.read_bytes(), b"fixture")
        self.assertEqual(get.call_count, 3)
        self.assertEqual(delay.call_count, 2)
        for call in get.call_args_list:
            request = call.args[0]
            self.assertEqual(request.full_url, source)
            self.assertTrue(request.get_header("User-agent").startswith("Mozilla/5.0"))
        self.assertEqual(list(self.root.glob("*.part")), [])

    def test_download_night_manifest_uses_rec709_and_allows_smaller_buckets(self):
        from PIL import Image

        downloader = load_script(DOWNLOAD)
        source, output = self.root / "source", self.root / "out"
        source.mkdir()
        rows = []
        for name, rgb in (("red", (255, 0, 0)), ("green", (0, 255, 0))):
            row = dict(scene="lane", intensity=25, sequence=name, wind="0")
            for field in downloader.IMAGE_FIELDS + downloader.DEPTH_FIELDS:
                row[field] = f"{name}_{field}.png"
                Image.new("RGBA", (8, 8), (*rgb, 2)).save(source / row[field])
            rows.append(row)
        for name in ("trainset", "testset"):
            (source / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "fewer than 100"):
            downloader.balanced_rows(rows, 100, 42)
        self.run_cli(DOWNLOAD, "--base-url", source.as_uri(), "--out-dir", output, "--allow-fewer",
                     "--train-per-bucket", 100, "--val-per-bucket", 100,
                     "--build-night-manifest", "--max-mean-y", 0.25)
        for name in ("trainset", "testset"):
            self.assertCountEqual(self.read_json(output / f"{name}_sub.json"), rows)
            self.assertEqual(self.read_json(output / f"{name}_night.json"), [rows[0]])
        self.assertEqual(list(output.glob("*.part")), [])

    def test_adapter_tiling_cli_and_comparison_columns(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np
        import torch
        from PIL import Image

        tiled = load_script(TILED)
        ablation = load_script(SCRIPTS / "08_train_night_illum_ablation.py")
        path = self.root / "scene.png"
        Image.new("RGB", (600, 6), (10, 10, 10)).save(path)
        options = ["--image", str(path), "--out-dir", str(self.root), "--window", "linear",
                   "--precision", "32", "--save-individual"]
        for flag in ("hrig-ckpt", "gdm-ckpt", "vq-ckpt", "rain-mask", "stage1-ckpt", "stage2-ckpt"):
            file = self.root / flag
            file.touch()
            options.extend((f"--{flag}", str(file)))
        common = SimpleNamespace(HRIG_CONFIG=Path("config.yaml"))
        _, args = tiled.parse_args(common, options)
        self.assertEqual(args.stage1_ckpt, self.root / "stage1-ckpt")
        self.assertEqual(args.stage2_ckpt, self.root / "stage2-ckpt")
        self.assertEqual(args.precision, 32)
        self.assertTrue(args.save_individual)
        self.assertFalse(args.adapted_only)
        output = self.root / "01_scene_comparison.png"
        rain = np.zeros((tiled.TILE, tiled.TILE, 3), dtype=np.float32)
        mask = rain[..., 0] > 0
        mask[:, 0] = True

        def mocked_mode(torch, model, bg, rain, mask, opts, stride, eta, adapters=None):
            value = 90 if adapters else (30 if stride == tiled.TILE else 60)
            window = "cosine" if adapters else opts.window
            return tiled.render_tiled(bg, stride, window, lambda tile: (np.full_like(tile, value), {}))

        with patch.object(tiled, "evaluate_mode", side_effect=mocked_mode) as render:
            report = tiled.evaluate_scene(torch, None, path, output, rain, mask, args, (ablation, None, None))
            self.assertEqual(tiled.comparison_order(args), ["input", "official", "overlap", "overlap_adapted"])
            self.assertEqual(render.call_count, 3)
            self.assertEqual(report["overlap_adapted"]["window"], "cosine")
            self.assertIn("rain_detail_energy", report["overlap_adapted"])
            self.assertEqual(report["official"]["rain_pixels"], 12)
            self.assertEqual(report["overlap"]["rain_pixels"], 6)
            with Image.open(output) as grid:
                self.assertEqual(grid.size, (2400, 6))
                self.assertEqual(grid.info, {})
                self.assertEqual([grid.getpixel((600 * i + 5, 5))[0] for i in range(4)], [10, 30, 60, 90])
            for mode in tiled.comparison_order(args)[1:]:
                with Image.open(self.root / f"01_scene_{mode}.png") as image:
                    self.assertEqual(image.size, (600, 6))
                    self.assertEqual(image.info, {})
            _, only = tiled.parse_args(common, [*options, "--adapted-only"])
            render.reset_mock()
            tiled.evaluate_scene(torch, None, path, output, rain, mask, only, (ablation, None, None))
            self.assertEqual(tiled.comparison_order(only), ["input", "overlap_adapted"])
            render.assert_called_once()
            with Image.open(output) as grid:
                self.assertEqual(grid.size, (1200, 6))

    def test_turbo_grid_only_matches_stems_and_strips_metadata(self):
        from PIL import Image, PngImagePlugin

        original = self.root / "street.png"
        raw = self.root / "raw"
        base, adapted = self.root / "base", self.root / "adapted"
        for directory in (raw, base, adapted):
            directory.mkdir()
        info = PngImagePlugin.PngInfo()
        for key in ("Software", "Comment", "Description"):
            info.add_text(key, "fixture")
        for path, color in ((original, "red"), (raw / "street.png", "green"), (adapted / "street.png", "white")):
            Image.new("RGB", (72, 64), color).save(path, pnginfo=info)
        Image.new("RGB", (64, 64), "blue").save(base / "street.jpg")
        self.run_cli(TURBO, "--grid-only", "--image", original, "--out-dir", self.root, "--resize", 64,
                     "--compare-dir", f"HRIGNet Base={base}", "--compare-dir", f"Stage2 v2={adapted}")
        turbo = load_script(TURBO)
        with Image.open(self.root / "grids" / "street_compare.png") as grid:
            self.assertEqual(grid.size, (256, 64 + turbo.HEADER))
            self.assertEqual(grid.info, {})
            self.assertEqual(grid.getpixel((4, 40)), (255, 0, 0))
            self.assertEqual(grid.getpixel((68, 40)), (0, 128, 0))
            self.assertGreater(grid.getpixel((132, 40))[2], 250)
            self.assertEqual(grid.getpixel((196, 40)), (255, 255, 255))
        self.assertFalse((self.root / "cyclegan_turbo_metrics.json").exists())

    def test_turbo_loader_uses_local_checkpoint_and_sd_turbo_components(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        turbo = load_script(TURBO)
        repo = self.root / "repo"
        (repo / "src").mkdir(parents=True)
        (repo / "src" / "cyclegan_turbo.py").touch()
        checkpoint = self.root / "clear2rainy.pkl"
        checkpoint.touch()
        sd_turbo = self.root / "sd-turbo"
        sd_turbo.mkdir()
        components = [type("Component", (), {"from_pretrained": Mock()}) for _ in range(5)]
        subfolders = ("tokenizer", "text_encoder", "vae", "unet", "scheduler")
        model = Mock()

        def init(**kwargs):
            self.assertEqual(kwargs, {"pretrained_path": str(checkpoint)})
            for component, subfolder in zip(components, subfolders):
                component.from_pretrained(turbo.SD_TURBO, subfolder=subfolder)
            return model

        upstream = SimpleNamespace(CycleGAN_Turbo=init, AutoTokenizer=components[0], CLIPTextModel=components[1],
                                   AutoencoderKL=components[2], UNet2DConditionModel=components[3])
        args = SimpleNamespace(repo_dir=repo, pretrained_path=checkpoint, sd_turbo_path=str(sd_turbo))
        with patch.dict(sys.modules, {"cyclegan_turbo": upstream,
                                      "diffusers": SimpleNamespace(DDPMScheduler=components[4])}):
            self.assertIs(turbo.load_cyclegan(args), model.eval.return_value)
        for component, subfolder in zip(components, subfolders):
            component.from_pretrained.assert_called_once_with(str(sd_turbo), subfolder=subfolder)

    def test_tiling_restores_dimensions_and_feather_reduces_boundary_jump(self):
        import numpy as np

        spec = importlib.util.spec_from_file_location("step3_tiled", TILED)
        tiled = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tiled)
        background = np.zeros((720, 1280, 3), dtype=np.uint8)
        background[:, :, 0] = np.arange(1280, dtype=np.uint16) % 256
        for stride, window, padding in ((512, "cosine", (256, 304)), (384, "linear", (0, 176))):
            result, metrics = tiled.render_tiled(background, stride, window, lambda patch: (patch, {}))
            np.testing.assert_allclose(result, background, atol=1e-4)
            self.assertEqual((metrics["pad_right"], metrics["pad_bottom"]), padding)
            self.assertEqual(len(metrics["tiles"]), 6)

        blank = np.full_like(background, 10)
        for stride in (512, 384):
            levels = iter((10, 30, 50, 10, 30, 50))
            result, _ = tiled.render_tiled(blank, stride, "cosine", lambda patch: (np.full_like(patch, next(levels)), {}))
            seam = tiled.seam_metrics(result)
            if stride == 512:
                self.assertGreater(seam["boundary_mae"], 0)
                self.assertEqual(seam["interior_mae"], 0)
                baseline_jump = seam["boundary_mae"]
            else:
                self.assertLess(seam["boundary_mae"], baseline_jump / 10)

    def test_patch_real_snapshots_and_preserve_backups(self):
        predictor = self.root / "predict_real.py"
        loader = self.root / "rainReal.py"
        config = self.root / "model.yaml"
        fixtures = {
            predictor: SNAPSHOTS / "hrig_predict_real.txt",
            loader: SNAPSHOTS / "hrig_loader.txt",
            config: SNAPSHOTS / "hrig_config.txt",
        }
        for output, snapshot in fixtures.items():
            shutil.copyfile(snapshot, output)
        gdm = self.root / "GDM #1.ckpt"
        vq = self.root / "VQ model.ckpt"
        command = ("patch-hrig", "--predict-real", predictor, "--rain-real", loader,
                   "--config", config, "--gdm-ckpt", gdm, "--vq-ckpt", vq)
        self.run_cli(PATCH_GRID, *command)
        first = {path: path.read_bytes() for path in fixtures}
        self.run_cli(PATCH_GRID, *command)
        for path, snapshot in fixtures.items():
            self.assertEqual(path.read_bytes(), first[path])
            self.assertEqual(path.with_name(path.name + ".bak").read_bytes(), snapshot.read_bytes())

        for path in (predictor, loader):
            source = path.read_text(encoding="utf-8-sig")
            ast.parse(source)
            self.assertNotIn("import ipdb", source)
        predictor_code = predictor.read_text(encoding="utf-8")
        for expected in ('"--seed", type=int, default=42', "random.seed(opt.seed)", "np.random.seed(opt.seed)",
                         "torch.manual_seed(opt.seed)", "model.eval()", "os.path.normpath(opt.resume)",
                         "rain_layer.shape[:2] != (patch_size, patch_size)", '"run_metrics.json"',
                         "torch.cuda.max_memory_allocated"):
            self.assertIn(expected, predictor_code)
        self.assertIn('getattr(PIL.Image, "Resampling", PIL.Image)', loader.read_text(encoding="utf-8"))
        patched_config = config.read_text(encoding="utf-8")
        self.assertEqual(patched_config.count("ckpt_path: " + json.dumps(str(vq), ensure_ascii=False)), 2)
        self.assertEqual(patched_config.count("ckpt_path: " + json.dumps(str(gdm), ensure_ascii=False)), 1)

    def test_make_grid_output_dimensions(self):
        from PIL import Image, ImageDraw

        data = self.root / "data"
        predictions = self.root / "predictions"
        output = self.root / "grids"
        data.mkdir()
        predictions.mkdir()
        original = Image.new("RGB", (640, 360), "#202020")
        draw = ImageDraw.Draw(original)
        draw.ellipse((90, 90, 125, 125), fill="white")
        draw.ellipse((480, 200, 515, 235), fill="#ffeeaf")
        original.save(data / "scene.jpeg")
        Image.new("RGB", (512, 512), "#a0a0a0").save(data / "streak.png")
        Image.new("RGB", (512, 512), "#306080").save(predictions / "light_0_scene_streak.jpg")
        record = {"intensity": "light", "wind": "0", "background": "scene.jpeg",
                  "rain_mask": "streak.png", "rainy_image": "streak.png"}
        manifest = self.root / "infer_manifest.json"
        manifest.write_text(json.dumps([dict(record, intensity="missing"), record]), encoding="utf-8")
        self.run_cli(PATCH_GRID, "make-grid", "--manifest", manifest, "--data-root", data,
                     "--pred-dir", predictions, "--output-dir", output, "--max-images", 1)
        grids = list(output.glob("*.png"))
        self.assertEqual([grid.name for grid in grids], ["light_0_scene_streak.png"])
        with Image.open(grids[0]) as grid:
            self.assertEqual((grid.format, grid.mode, grid.size), ("PNG", "RGB", (1322, 276)))

        baseline_dir = self.root / "baseline"
        baseline_dir.mkdir()
        Image.new("RGB", (512, 512), "#504060").save(baseline_dir / "scene.png")
        output_base = self.root / "grids_with_base"
        self.run_cli(PATCH_GRID, "make-grid", "--manifest", manifest, "--data-root", data,
                     "--pred-dir", predictions, "--output-dir", output_base,
                     "--baseline-dir", baseline_dir, "--max-images", 1)
        base_grids = list(output_base.glob("*.png"))
        self.assertEqual([g.name for g in base_grids], ["light_0_scene_streak.png"])
        with Image.open(base_grids[0]) as grid:
            self.assertEqual((grid.format, grid.mode, grid.size), ("PNG", "RGB", (1804, 276)))

    def test_setup_shell_syntax_and_lf(self):
        source = (SCRIPTS / "01_setup_autodl.sh").read_bytes()
        self.assertTrue(source.startswith(b"#!/usr/bin/env bash\n"))
        self.assertTrue(source.endswith(b"\n"))
        self.assertNotIn(b"\r", source)
        for required in (b"MAX_MASKS_PER_DIR", b"KEEP_RAIN_ARCHIVE",
                         b"rain-mask-wind.tar.gz", b"hf_hub_download",
                         b"/root/miniconda3/bin", b"/opt/conda/bin",
                         b'ENV_PREFIX="${ENV_PREFIX:-$EXP_ROOT/conda_envs/$ENV_NAME}"',
                         b'export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$EXP_ROOT/.conda_pkgs}"',
                         b'export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$EXP_ROOT/.pip_cache}"',
                         b'mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"',
                         b'FORCE_REINSTALL="${FORCE_REINSTALL:-0}"',
                         b'conda create -y -p "$ENV_PREFIX"', b'conda install -y -p "$ENV_PREFIX"',
                         b'conda run --no-capture-output -p "$ENV_PREFIX"',
                         b'import torch, torchvision, pytorch_lightning, omegaconf, cv2, PIL, '
                         b'einops, kornia, clip, taming, huggingface_hub'):
            self.assertIn(required, source)
        self.assertNotIn(b"rain-streak-database.zip", source)
        process = subprocess.run(["bash", "-n"], input=source, capture_output=True)
        self.assertEqual(process.returncode, 0, process.stderr.decode(errors="replace"))
        process = subprocess.run(["bash", "-s"], input=source, capture_output=True,
                                 env=dict(os.environ, FORCE_REINSTALL="2",
                                          MAX_MASKS_PER_DIR="30", KEEP_RAIN_ARCHIVE="0"))
        self.assertEqual(process.returncode, 2, process.stderr.decode(errors="replace"))
        self.assertIn(b"FORCE_REINSTALL must be 0 or 1", process.stderr)

    def test_3scenes_shell_syntax_and_lf(self):
        source = (SCRIPTS / "04_run_3scenes_autodl.sh").read_bytes()
        self.assertTrue(source.startswith(b"#!/usr/bin/env bash\n"))
        self.assertTrue(source.endswith(b"\n"))
        self.assertNotIn(b"\r", source)
        for required in (b"02_prepare_phase1_data.py", b"03_phase1_patch_and_grid.py",
                         b"baseline_intrinsic_weather", b"--prepare-only", b"--infer-only",
                         b"/root/miniconda3/bin", b"/opt/conda/bin",
                         b'ENV_PREFIX="${ENV_PREFIX:-$EXP_ROOT/conda_envs/$ENV_NAME}"',
                         b'run_py=("$ENV_PREFIX/bin/python")',
                         b'conda run --no-capture-output -p "$ENV_PREFIX" python',
                         b'conda run --no-capture-output -n "$ENV_NAME" python',
                         b"RainBlenderReal(**pred_cfg.data.params.validation.params)",
                         b"PREFLIGHT_OK", b"torch.cuda.is_available()"):
            self.assertIn(required, source)
        process = subprocess.run(["bash", "-n"], input=source, capture_output=True)
        self.assertEqual(process.returncode, 0, process.stderr.decode(errors="replace"))
        for flags in (("--unknown",), ("--prepare-only", "--infer-only")):
            with self.subTest(flags=flags):
                process = subprocess.run(["bash", "-s", "--", *flags],
                                         input=source, capture_output=True)
                self.assertEqual(process.returncode, 2, process.stderr.decode(errors="replace"))
                self.assertIn(b"Usage:", process.stderr)


class NightIllumAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        path = SCRIPTS / "08_train_night_illum_ablation.py"
        spec = importlib.util.spec_from_file_location("night_illum_ablation", path)
        cls.ablation = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ablation)

    def guide_sensitive_adapter(self):
        torch = self.torch
        adapter = self.ablation.Stage2GDMDecoupleAdapter()
        with torch.no_grad():
            for param in adapter.parameters():
                param.zero_()
            for index in (1, 4):
                adapter.features[index].weight.fill_(1)
            for layer in (adapter.features[0], adapter.features[3], adapter.zero_conv):
                layer.weight[0, 0, 1, 1] = 1
        return adapter

    def test_adapters_initially_preserve_epsilon_exactly(self):
        torch = self.torch
        stage1 = self.ablation.Stage1IllumAdapter()
        stage2 = self.ablation.Stage2GDMDecoupleAdapter()
        eps, noisy, concat, guide = (torch.randn(1, 3, 128, 128) for _ in range(4))
        gate = torch.rand(1, 1, 128, 128)
        with torch.no_grad():
            first = stage1(eps, noisy, concat)
            second = stage2(first, guide, concat, noisy, gate)
        self.assertEqual((first - eps).abs().max().item(), 0.0)
        self.assertEqual((second - first).abs().max().item(), 0.0)
        for adapter in (stage1, stage2):
            self.assertEqual(adapter.zero_conv.weight.count_nonzero().item(), 0)
            self.assertEqual(adapter.zero_conv.bias.count_nonzero().item(), 0)

    def test_stage2_guide_has_stronger_effect_near_lamps(self):
        torch = self.torch
        adapter = self.guide_sensitive_adapter()
        zeros = torch.zeros(1, 3, 128, 128)
        gate = zeros[:, :1].clone()
        gate[..., 64:] = 1
        with torch.no_grad():
            before = adapter(zeros, zeros, zeros, zeros, gate)
            after = adapter(zeros, torch.ones_like(zeros), zeros, zeros, gate)
        effect = (after - before).abs()
        dark, bright = effect[..., :64].mean(), effect[..., 64:].mean()
        self.assertGreater(bright.item(), 0.1)
        torch.testing.assert_close(dark, bright * 0.15)

    def test_masks_losses_and_evaluation_metrics(self):
        torch, ablation = self.torch, self.ablation
        bg = torch.full((1, 3, 512, 512), -1.0)
        bg[..., 240:272, 240:272] = 1
        rain = torch.zeros((1, 1, 512, 512), dtype=torch.bool)
        rain[..., 64:96, 64:96] = True
        lamp, dark = ablation.region_masks(bg, rain)
        gate = ablation.lamp_gate(lamp)
        self.assertEqual(tuple(gate.shape), (1, 1, 128, 128))
        self.assertGreater(lamp[0, 0, 256, 256].item(), 0.99)
        self.assertGreater(dark[0, 0, 0, 0].item(), 0.99)
        self.assertEqual(dark[0, 0, 80, 80].item(), 0)
        halo = gate[0, 0, 64, [64, 71, 105]].tolist()
        self.assertTrue(0 <= halo[2] < halo[1] < halo[0] <= 1)
        self.assertTrue(all(loss.item() == 0 for loss in ablation.image_losses(bg, bg, bg, rain, lamp, dark, True)))
        pred = bg.clone()
        pred[..., 70:90, 70:90] = 0
        metrics = ablation.evaluation_metrics(pred, bg, rain, gt=bg)
        self.assertEqual(metrics["dark_luma_drift_mae"], 0)
        self.assertEqual(metrics["lamp_luma_mae"], 0)
        self.assertEqual(metrics["nonrain_psnr"], "inf")
        self.assertGreater(metrics["rain_detail_energy"], 0)
        self.assertGreater(metrics["rain_gt_mae"], 0)
        lamp_loss, ambient_loss, rain_loss = ablation.image_losses(pred, bg, bg, rain, lamp, dark, True)
        self.assertGreater(rain_loss.item(), 0)
        self.assertTrue(all(torch.isfinite(loss).item() for loss in (lamp_loss, ambient_loss, rain_loss)))

    def test_training_forward_uses_decoder_gradient_and_timestep_cutoff(self):
        from functools import partial
        from types import SimpleNamespace

        torch, ablation = self.torch, self.ablation

        class Decoder(torch.nn.Conv2d):
            def decode(self, z, force_not_quantize=False):
                self.calls += 1
                self.force_not_quantize = force_not_quantize
                return self(z)

        class Diffusion(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Conv2d(3, 3, 1, bias=False)
                self.first_stage_model = Decoder(3, 3, 1, bias=False)
                self.first_stage_model.calls = 0
                self.alphas_cumprod = torch.tensor([0.75, 0.5])
                self.scale_factor = 1.0
                self.t = torch.tensor([0])

            def q_sample(self, x_start, t, noise):
                alpha = self.alphas_cumprod[t].view(-1, 1, 1, 1)
                return alpha.sqrt() * x_start + (1 - alpha).sqrt() * noise

            def apply_model(self, x_noisy, t, cond, return_ids=False):
                return self.model(x_noisy)

            def forward(self, z, cond):
                return self.p_losses(z, cond, self.t, noise=torch.zeros_like(z))

        model = Diffusion().requires_grad_(False)
        with torch.no_grad():
            model.first_stage_model.weight.copy_(torch.eye(3).view(3, 3, 1, 1))
        stage1 = ablation.Stage1IllumAdapter()
        z = torch.zeros(1, 3, 32, 32)
        crop = {"bg": torch.full_like(z, -0.5), "gt": z, "rain_mask": torch.zeros_like(z[:, :1])}
        lamp, dark = ablation.region_masks(crop["bg"], crop["rain_mask"])
        args = SimpleNamespace(x0_max_t=0, w_lamp=0.25, w_amb=0.35)
        objective = partial(ablation.adapter_losses, model, args, False, crop, lamp, dark)
        with ablation.use_adapters(model, stage1), ablation.temporary_method(model, "p_losses", objective):
            loss, components = model(z, {"c_concat": [z]})
            self.assertEqual(components["diff"].item(), 0)
            loss.backward()
            model.t.fill_(1)
            _, late_components = model(z, {"c_concat": [z]})
        self.assertEqual(model.first_stage_model.calls, 1)
        self.assertTrue(model.first_stage_model.force_not_quantize)
        self.assertGreater(stage1.zero_conv.bias.grad.abs().sum().item(), 0)
        self.assertTrue(all(param.grad is None for param in model.parameters()))
        self.assertEqual(late_components["lamp"].item(), 0)
        self.assertEqual(late_components["ambient"].item(), 0)
        self.assertNotIn("apply_model", vars(model))
        self.assertNotIn("p_losses", vars(model))

    def test_zero_guide_keeps_upstream_conditioning_and_restores_hook(self):
        from types import SimpleNamespace

        torch, ablation = self.torch, self.ablation
        z = torch.zeros(1, 3, 16, 16)
        guide = torch.ones_like(z)
        cond = {"c_concat": [z], "c_crossattn": [guide]}

        def base(x_noisy, t, conditioning, return_ids=False):
            self.assertIs(conditioning["c_crossattn"][0], guide)
            return conditioning["c_crossattn"][0]

        model = SimpleNamespace(apply_model=base)
        stage1, stage2 = ablation.Stage1IllumAdapter(), self.guide_sensitive_adapter()
        with ablation.use_adapters(model, stage1, stage2, guide[:, :1]):
            guided = model.apply_model(z, None, cond)
        with ablation.use_adapters(model, stage1, stage2, guide[:, :1], zero_guide=True):
            ablated = model.apply_model(z, None, cond)
        self.assertGreater((guided - ablated).abs().max().item(), 0.1)
        self.assertTrue(torch.equal(ablated, guide))
        self.assertIs(model.apply_model, base)

    def test_cache_reuses_frozen_ema_samples_and_preserves_crop(self):
        from contextlib import contextmanager
        from types import SimpleNamespace

        from PIL import Image

        torch, ablation = self.torch, self.ablation
        denoiser = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
        ema = SimpleNamespace(m_name2s_name={"weight": "weight"}, collected_params=[])
        calls = []

        @contextmanager
        def ema_scope():
            self.assertTrue(denoiser.weight.requires_grad)
            ema.collected_params.append(denoiser.weight.clone())
            yield

        def get_output(batch, N, ddim_steps, ddim_eta):
            self.assertFalse(denoiser.weight.requires_grad)
            self.assertEqual((N, ddim_steps, ddim_eta), (1, 20, 0.0))
            self.assertEqual(tuple(batch["masked_background"].shape), (1, 512, 512, 3))
            calls.append(torch.randn(1, 3, 128, 128))
            return None, calls[-1]

        gdm = SimpleNamespace(first_stage_key="rain_layer", model=denoiser, model_ema=ema,
                              use_ema=True, ema_scope=ema_scope, get_output=get_output)
        model = SimpleNamespace(first_stage_key="rainy_image", cond_stage_key="masked_background",
                                gdm=gdm, device=torch.device("cpu"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {"background": "bg.png", "rainy_image": "gt.png", "rain_layer": "rain.png",
                   "scene": "japanesestreet", "intensity": 10}
            for name, color in (("bg.png", (9, 13, 21, 255)), ("gt.png", (11, 15, 23, 255)),
                                ("rain.png", (120, 130, 135, 2))):
                Image.new("RGBA", (512, 512), color).save(root / name)
            manifest = root / "train.json"
            manifest.write_text(json.dumps([row]), encoding="utf-8")
            args = SimpleNamespace(train_json=manifest, scene_filter="japanesestreet", seed=42,
                                   data_root=root, cache_dir=root / "cache", precision=32, num_crops=1)
            source = {"checkpoint": "fixture"}
            with ablation.frozen_ema(gdm):
                ablation.cache_gdm(model, args, source)
                ablation.cache_gdm(model, args, source)
            import random

            cached = next(ablation.stage2_crops(args, source, random.Random(1)))
            self.assertEqual(len(calls), 1)
            self.assertTrue(torch.equal(cached["z_gdm"], calls[0]))
            self.assertFalse(cached["z_gdm"].requires_grad)
            self.assertFalse(cached["rain_mask"].any())
            self.assertEqual(tuple(cached["bg"].shape), (1, 3, 512, 512))
            self.assertFalse(denoiser.weight.requires_grad)
            self.assertEqual(ema.collected_params, [])

    def test_eval_saves_paired_arms_and_clean_comparison_grid(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from PIL import Image

        torch, ablation = self.torch, self.ablation
        noises = []

        class Sampler:
            def __init__(self, model):
                self.model = model

            def sample(self, steps, batch_size, shape, cond, eta, verbose):
                noise = torch.randn(batch_size, *shape)
                noises.append((noise, eta))
                return self.model.apply_model(noise, None, cond), None

        z = torch.zeros(1, 3, 128, 128)
        guide = torch.ones_like(z)
        model = SimpleNamespace(
            apply_model=lambda x, t, cond, return_ids=False: z,
            device=torch.device("cpu"),
            get_input=lambda batch, key: (z, z),
            decode_first_stage=lambda latent: torch.nn.functional.interpolate(latent, scale_factor=4),
        )
        bg = torch.zeros(1, 3, 512, 512)
        rain = torch.ones_like(bg[:, :1], dtype=torch.bool)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(stage1_ckpt=root / "stage1_adapter.pt", stage2_ckpt=root / "stage2_adapter.pt",
                                   arms=list(ablation.ARMS), precision=32, seed=42, ddim_steps=50, out_dir=root)
            torch.save(ablation.Stage1IllumAdapter().state_dict(), str(args.stage1_ckpt))
            torch.save(self.guide_sensitive_adapter().state_dict(), str(args.stage2_ckpt))
            sample = {"id": "fixture_50mm", "source": "real", "intensity": "50"}
            crop = {"bg": bg, "gt": bg, "rain_mask": rain}
            with patch.dict(sys.modules, {"ldm.models.diffusion.ddim": SimpleNamespace(DDIMSampler=Sampler)}), \
                    patch.object(ablation, "evaluation_crops", return_value=[(sample, crop)]), \
                    patch.object(ablation, "upstream_batch", return_value={}), \
                    patch.object(ablation, "sample_guide", return_value=guide) as sample_guide:
                model.first_stage_key = "rainy_image"
                ablation.evaluate(model, args, {"ddim_steps": 20, "ddim_eta": 0.0})
            sample_guide.assert_called_once()
            self.assertEqual([eta for _, eta in noises], [1.0, 0.0, 0.0, 0.0, 0.0])
            self.assertTrue(all(torch.equal(noise, noises[0][0]) for noise, _ in noises))
            report = json.loads((root / "ablation_metrics.json").read_text(encoding="utf-8"))
            record = report["samples"][0]
            self.assertEqual(set(record["arms"]), set(ablation.ARMS))
            self.assertGreater(record["stage2_vs_zero_guide_rain_diff"], 0)
            self.assertEqual(report["by_intensity"]["real"]["50"]["rain_detail_energy"]["Stage2"],
                             record["arms"]["Stage2"]["rain_detail_energy"])
            with Image.open(root / record["comparison_png"]) as grid:
                self.assertEqual(grid.width, 5 * 256)
                self.assertEqual(grid.info, {})

    def test_validation_all_scenes_accepts_luminance_filtered_manifest(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        ablation = self.ablation
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene_intensities = (("lane", 25), ("citystreet", 100), ("japanesestreet", 10))
            records = [{"scene": scene, "intensity": intensity, "background": f"{scene}.png",
                        "rainy_image": "gt.png", "rain_layer": "mask.png"}
                       for scene, intensity in scene_intensities]
            manifest = root / "testset_night.json"
            manifest.write_text(json.dumps(records), encoding="utf-8")
            ckpt = root / "model.pt"
            ckpt.touch()
            options = ["--mode", "eval", "--real-scenes-dir", str(root), "--rain-masks", str(root),
                       "--val-json", str(manifest), "--arms", "B1_eta0"]
            for flag in ("hrig-ckpt", "gdm-ckpt", "vq-ckpt"):
                options.extend((f"--{flag}", str(ckpt)))
            common = SimpleNamespace(HRIG_CONFIG=Path("config.yaml"))
            args = ablation.parse_args(common, [*options, "--scene-filter", "all"])
            with patch.object(ablation, "intensity_masks", return_value={}), \
                    patch.object(ablation, "REAL_SCENES", ()), \
                    patch.object(ablation, "load_pair", return_value=({}, (0, 0))):
                samples = [info for info, _ in ablation.evaluation_crops(args)]
                self.assertEqual([row["intensity"] for row in samples], ["25", "100", "10"])
                self.assertEqual(args.data_root, root)
                for selection in ([], ["--scene-filter", "all", "--val-night-only"]):
                    explicit = ablation.parse_args(common, [*options, *selection])
                    samples = [info for info, _ in ablation.evaluation_crops(explicit)]
                    self.assertEqual([row["background"] for row in samples], ["japanesestreet.png"])

    def test_training_cosine_lr_and_periodic_checkpoints(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        ablation, torch = self.ablation, self.torch
        z = torch.zeros((1, 3, 4, 4))
        crop = {"bg": z, "gt": z, "rain_mask": torch.zeros_like(z[:, :1], dtype=torch.bool)}

        class Model:
            device = torch.device("cpu")
            first_stage_key = "rainy_image"
            gdm = object()

            def get_input(self, batch, key):
                return z, z

            def apply_model(self, x, t, cond, return_ids=False):
                return torch.ones_like(x)

            def __call__(self, x, cond):
                loss = self.apply_model(x, None, cond).square().mean()
                return loss, {"loss": loss.detach()}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = root / "fixture"
            fixture.touch()
            options = ["--mode", "train-stage1", "--out-dir", str(root), "--precision", "32",
                       "--lr-schedule", "cosine", "--lr", "0.001", "--steps", "4", "--save-every", "2"]
            for flag in ("hrig-ckpt", "gdm-ckpt", "vq-ckpt", "train-json"):
                options.extend((f"--{flag}", str(fixture)))
            args = ablation.parse_args(SimpleNamespace(HRIG_CONFIG=Path("config.yaml")), options)
            self.assertEqual(args.lr_schedule, "cosine")
            with patch.object(ablation, "stage1_crops", return_value=iter([crop] * args.steps)), \
                    patch.object(ablation, "upstream_batch", return_value={}), \
                    patch.object(ablation, "training_guide", return_value=z), \
                    patch.object(torch.cuda, "synchronize"), \
                    patch.object(torch.cuda, "reset_peak_memory_stats"), \
                    patch.object(torch.cuda, "get_device_name", return_value="fixture"):
                ablation.train(Model(), args, {}, stage2=False)
            self.assertCountEqual([path.name for path in root.glob("*.pt")],
                                  ["stage1_adapter.pt", "stage1_adapter_step00002.pt",
                                   "stage1_adapter_step00004.pt"])
            self.assertEqual(list(root.glob("*.part")), [])
            report = json.loads((root / "stage1_train_metrics.json").read_text(encoding="utf-8"))
            rates = [step["lr"] for step in report["history"]]
            self.assertAlmostEqual(rates[0], 0.001)
            self.assertAlmostEqual(rates[2], 0.00055)
            self.assertTrue(all(before > after for before, after in zip(rates, rates[1:])))

    def test_eval_seeds_summarize_every_metric_and_save_first_seed(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from PIL import Image

        ablation, torch = self.ablation, self.torch
        bg = torch.full((1, 3, 512, 512), -1.0)
        bg[..., :32, :32] = 1
        rain = torch.zeros_like(bg[:, :1], dtype=torch.bool)
        rain[..., 256:] = True
        crop = {"bg": bg, "gt": bg, "rain_mask": rain}
        z = torch.zeros((1, 3, 128, 128))
        model = SimpleNamespace(device=torch.device("cpu"), first_stage_key="rainy_image",
                                get_input=lambda *args: (z, z),
                                apply_model=lambda x, t, cond, return_ids=False: cond["c_crossattn"][0],
                                decode_first_stage=lambda x: torch.nn.functional.interpolate(x, scale_factor=4))

        class Sampler:
            def __init__(self, model):
                self.model = model

            def sample(self, steps, n, shape, cond, eta, verbose):
                return self.model.apply_model(z, None, cond), None

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(arms=["Stage2", "Stage2_zero_guide"], seed=42, eval_seeds=[11, 22, 33],
                                   stage1_ckpt=root / "s1", stage2_ckpt=root / "s2", precision=32,
                                   ddim_steps=50, out_dir=root, save_raw_dir=root / "raw")
            sources = [("real", "10"), ("hri", "25"), ("hri", "100")]
            samples = [(dict(id=f"{source}_{intensity}", source=source, intensity=intensity), crop)
                       for source, intensity in sources]
            first = lambda eps, *_: eps
            second = lambda eps, guide, *_: eps + guide * 0.25
            with patch.dict(sys.modules, {"ldm.models.diffusion.ddim": SimpleNamespace(DDIMSampler=Sampler)}), \
                    patch.object(ablation, "evaluation_crops", return_value=samples), \
                    patch.object(ablation, "upstream_batch", return_value={}), \
                    patch.object(ablation, "load_adapter", side_effect=[first, second]), \
                    patch.object(ablation, "sample_guide", side_effect=lambda m, b, seed: z + seed / 100):
                ablation.evaluate(model, args, {})
            report = json.loads((root / "ablation_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["eval_seeds"], [11, 22, 33])
            self.assertEqual(list(report["per_seed"]), ["11", "22", "33"])
            expected_metrics = set(ablation.CORE_METRICS)
            for source, intensity in sources:
                metrics = expected_metrics if source == "hri" else expected_metrics - {"rain_gt_mae"}
                overall = report["overall"][source]["arms"]["Stage2"]
                by_intensity = report["by_intensity"][source][intensity]
                self.assertEqual(set(overall), metrics)
                self.assertEqual(set(by_intensity), metrics | {"samples", ablation.GUIDE_DIFF})
                for result in (overall["dark_luma_drift_mae"], by_intensity["dark_luma_drift_mae"]["Stage2"]):
                    self.assertAlmostEqual(result["mean"], 0.6375, places=5)
                    self.assertAlmostEqual(result["std"], 0.06875, places=5)
                self.assertAlmostEqual(by_intensity[ablation.GUIDE_DIFF]["mean"], 0.0275, places=5)
                self.assertAlmostEqual(by_intensity[ablation.GUIDE_DIFF]["std"], 0.01375, places=5)
            for seed, per_seed in report["per_seed"].items():
                self.assertEqual(per_seed["hrig_seed"], int(seed) + 1)
                self.assertEqual(per_seed["overall"]["real"]["arms"]["Stage2"]["lamp_luma_mae"]["std"], 0.0)
                for sample in per_seed["samples"]:
                    self.assertEqual("comparison_png" in sample, seed == "11")
            self.assertEqual(len(list(root.glob("*.png"))), 3)
            self.assertEqual(len(list(args.save_raw_dir.glob("*.png"))), 6)
            with Image.open(args.save_raw_dir / "hri_25_Stage2.png") as prediction:
                self.assertEqual(prediction.info, {})
                self.assertEqual(prediction.getpixel((0, 0)), (145, 145, 145))

    def test_turbo_illumination_metrics_match_ablation(self):
        from PIL import Image

        turbo = load_script(TURBO)
        bg = Image.new("RGB", (5, 1))
        pred = Image.new("RGB", bg.size)
        bg.putdata([(0, 0, 0), (32, 32, 32), (100, 100, 100), (184, 184, 184), (255, 255, 192)])
        pred.putdata([(9, 10, 11), (12, 13, 14), (250, 250, 250), (190, 175, 180), (245, 240, 200)])
        report = turbo.illumination_metrics(pred, bg)
        ablation, torch = self.ablation, self.torch
        expected = ablation.evaluation_metrics(ablation.rgb_tensor(pred), ablation.rgb_tensor(bg),
                                               torch.zeros((1, 1, 1, 5), dtype=torch.bool))
        for key in ("dark_luma_drift_mae", "dark_luma_drift_median", "lamp_luma_mae", "lamp_chroma_mae"):
            self.assertAlmostEqual(report[key], expected[key], places=6)
        self.assertGreater(report["lamp_chroma_mae"], 0)
        neutral = Image.new("RGB", (4, 4), (128, 128, 128))
        self.assertTrue(all(value is None for value in turbo.illumination_metrics(neutral, neutral).values()))

    def test_cli_and_python38_syntax(self):
        path = SCRIPTS / "08_train_night_illum_ablation.py"
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 8))
        result = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        for mode in ("train-stage1", "cache-gdm", "train-stage2", "eval"):
            self.assertIn(mode, result.stdout)


class BDDNightDetectionTests(unittest.TestCase):
    run_cli = Phase1Tests.run_cli
    read_json = staticmethod(Phase1Tests.read_json)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pipeline = load_script(BDD_DETECT)

    @staticmethod
    def sample(name, scene="city street", weather="clear", time="night"):
        return {"filepath": f"data/{name}.jpg", "weather": {"label": weather},
                "scene": {"label": scene}, "timeofday": {"label": time},
                "detections": {"detections": [
                    {"label": "car", "bounding_box": [0.25, 0.25, 0.25, 0.5]},
                    {"label": "traffic sign", "bounding_box": [-0.1, 0.8, 0.2, 0.4]},
                    {"label": "other vehicle", "bounding_box": [0, 0, 1, 1]},
                    {"label": "bus", "bounding_box": [0.1, 0.1, 0, 0.3]},
                    {"label": "truck", "bounding_box": [0.1, 0.1, 0.2, -0.3]},
                ]}}

    def bdd_fixture(self, count=2):
        from PIL import Image, ImageDraw

        bdd = self.root / "bdd"
        splits = {split: [] for split in self.pipeline.SPLITS}
        for split in splits:
            for i in range(count if split == "C_train" else 1):
                row = self.pipeline.bdd_records([self.sample(f"{split}{i}-frame")])[0]
                splits[split].append(row)
                path = self.pipeline.bdd_image(bdd, split, row)
                image = Image.new("RGB", self.pipeline.SIZE, (14 + i, 17, 22))
                ImageDraw.Draw(image).rectangle((180, 120, 295, 232), fill=(234, 227, 216))
                self.pipeline.save_clean(image, path)
                self.pipeline.write_text(bdd / "labels" / split / path.with_suffix(".txt").name,
                                         "".join(map(self.pipeline.yolo_label, row["boxes"])))
        self.pipeline.write_json(bdd / "split_manifest.json",
                                 {"width": 640, "height": 360, "classes": self.pipeline.CLASSES,
                                  "splits": splits})
        return bdd, splits

    def test_prepare_filters_and_balances_whole_prefix_groups(self):
        import numpy as np
        from PIL import Image

        out = self.root / "bdd"
        raw = out / "raw_1280x720"
        raw.mkdir(parents=True)
        samples = [self.sample("tripR-1", weather="rainy"),
                   self.sample("tripR-2", "highway", "rainy"),
                   self.sample("tripR-3", "residential", "rainy"),
                   self.sample("tripR-clear")]
        accepted = ["tripR-1", "tripR-2", "tripR-3"]
        # The counts force at least one complete multi-frame prefix into each clear split.
        for index in range(3):
            for frame, scene in enumerate(self.pipeline.SCENES):
                name = f"clear{index}-{frame}"
                accepted.append(name)
                samples.append(self.sample(name, scene))
        for time in ("dawn/dusk", "undefined", "daytime"):
            samples.append(self.sample("excluded-time", time=time))
        for weather in ("snowy", "foggy", "overcast", "partly cloudy", "undefined"):
            samples.append(self.sample("excluded-weather", weather=weather))
        for scene in ("parking lot", "gas stations", "tunnel", "undefined"):
            samples.append(self.sample("excluded-scene", scene=scene, weather="rainy"))
        original = Image.new("RGB", (1280, 720), (19, 24, 32))
        exif = original.getexif()
        exif[315] = "test source metadata"
        for name in accepted:
            original.save(raw / (name + ".jpg"), exif=exif)
        samples_json = self.root / "samples.json"
        self.pipeline.write_json(samples_json, {"samples": list(reversed(samples))})
        self.run_cli(BDD_DETECT, "--mode", "prepare-bdd", "--samples-json", samples_json,
                     "--out-dir", out, "--ctest-count", 3, "--dev-count", 3, "--train-count", 3,
                     "--workers", 2, "--skip-download")
        manifest = self.read_json(out / "split_manifest.json")
        self.assertEqual(manifest["counts"], dict.fromkeys(self.pipeline.SPLITS, 3))
        self.assertEqual((manifest["prefix_overlap"], manifest["filename_overlap"]), (0, 0))
        self.assertEqual({r["filename"] for rows in manifest["splits"].values() for r in rows},
                         {name + ".jpg" for name in accepted})
        for split, rows in manifest["splits"].items():
            self.assertEqual(len({r["prefix"] for r in rows}), 1)
            self.assertEqual(manifest["scene_distributions"][split], dict.fromkeys(self.pipeline.SCENES, 1))
        item = manifest["splits"]["C_train"][0]
        filename = Path(item["filename"])
        labels = np.loadtxt(out / "labels" / "C_train" / filename.with_suffix(".txt"))
        np.testing.assert_allclose(labels, [[2, 0.375, 0.5, 0.25, 0.5], [9, 0.05, 0.9, 0.1, 0.2]])
        np.testing.assert_allclose(item["boxes"][1]["bbox"], [0, 0.8, 0.1, 0.2])
        with Image.open(out / "images" / "C_train" / filename) as resized:
            self.assertEqual(resized.size, (640, 360))
            self.assertFalse(resized.getexif())

    def test_d1_deterministic_streaks_and_metadata(self):
        import numpy as np
        from PIL import Image

        bdd, splits = self.bdd_fixture()
        default_output, second_output = bdd / "synth_d1", self.root / "second"
        for extra_args in ((), ("--out-dir", second_output)):
            self.run_cli(BDD_DETECT, "--mode", "synth-d1", "--bdd-dir", bdd, "--seed", 67, *extra_args)
        for row in splits["C_train"]:
            name = row["filename"]
            self.assertEqual((default_output / name).read_bytes(), (second_output / name).read_bytes())
            with Image.open(default_output / name) as rain, Image.open(bdd / "images" / "C_train" / name) as clear:
                self.assertEqual((rain.size, rain.mode), ((640, 360), "RGB"))
                self.assertFalse(rain.getexif())
                self.assertLessEqual(set(rain.info), {"jfif", "jfif_version", "jfif_unit", "jfif_density"})
                delta = np.asarray(rain, dtype=float)[:100] - np.asarray(clear, dtype=float)[:100]
                self.assertGreater(delta.std(), 1)
        self.assertEqual(self.read_json(default_output / "synth_d1_metrics.json")["count"], 2)

    def test_clear_group_solver_supports_autodl_scipy(self):
        from unittest.mock import patch

        import numpy as np
        import scipy.optimize

        groups = {}
        for prefix, size, scene in (("a", 2, "city street"), ("b", 2, "highway"), ("c", 1, "residential")):
            groups[prefix] = self.pipeline.bdd_records([self.sample(f"{prefix}-{i}", scene) for i in range(size)])
        proportions = np.array([0.5, 0.5, 0.0])
        with patch.object(scipy.optimize, "milp", None, create=True):
            train, dev = self.pipeline.assign_clear_groups(groups, (3, 2), proportions, 42)
            self.assertEqual([len(train), len(dev)], [3, 2])
            self.assertIn("c", {row["prefix"] for row in train})
            self.assertFalse({row["prefix"] for row in train} & {row["prefix"] for row in dev})
            with self.assertRaisesRegex(ValueError, "allocate whole prefixes"):
                self.pipeline.assign_clear_groups({"a": groups["a"], "b": groups["b"]}, (1, 3), proportions, 42)
        for index in range(6):
            scene = self.pipeline.SCENES[index % 2]
            groups[f"single{index}"] = self.pipeline.bdd_records([self.sample(f"single{index}-a", scene)])
        with patch.object(self.pipeline, "solve_group_allocation", side_effect=AssertionError("unneeded solver")):
            result = self.pipeline.assign_clear_groups(groups, (2, 4), proportions, 42)
            self.assertEqual([self.pipeline.scene_counts(rows) for rows in result], [[1, 1, 0], [2, 2, 0]])
            reversed_groups = dict(reversed(list(groups.items())))
            self.assertEqual(self.pipeline.assign_clear_groups(reversed_groups, (2, 4), proportions, 42), result)

    def test_reflect_padding_and_cosine_stitching(self):
        import numpy as np

        y, x = np.mgrid[:360, :640]
        pixels = np.stack((x / 4, y / 2, (x + y) / 5), axis=-1)
        left, right = self.pipeline.split_tiles(pixels)
        self.assertEqual(left.shape, (512, 512, 3))
        np.testing.assert_array_equal(left[360:, :, :], pixels[358:206:-1, :512, :])
        np.testing.assert_array_equal(left[:, 128:], right[:, :384])
        restored = self.pipeline.stitch_tiles(left, right)
        self.assertEqual(restored.shape, (360, 640, 3))
        np.testing.assert_array_equal(restored, pixels)
        profile = self.pipeline.stitch_tiles(np.full_like(left, 30), np.full_like(right, 50))[0, :, 0]
        self.assertEqual((profile[127], profile[128], profile[511], profile[512]), (30, 30, 50, 50))
        self.assertTrue(np.all(np.diff(profile) >= 0))
        self.assertLess(np.diff(profile).max(), 0.1)

    def test_spot_check_boxes_contact_sheet_and_visibility(self):
        import shutil
        from PIL import Image

        bdd, splits = self.bdd_fixture()
        synth, out = self.root / "synth", self.root / "audit"
        synth.mkdir()
        for row in splits["C_train"]:
            shutil.copyfile(bdd / "images" / "C_train" / row["filename"], synth / row["filename"])
        self.run_cli(BDD_DETECT, "--mode", "spot-check", "--bdd-dir", bdd, "--synth-dir", synth,
                     "--out-dir", out, "--count", 200, "--label", "D2")
        summary = self.read_json(out / "spot_check_summary.json")
        self.assertEqual((summary["label"], summary["count"]), ("D2", 2))
        self.assertEqual(summary["mean"], {"dark_region_drift_mae": 0.0, "bright_lamp_drift_mae": 0.0,
                                           "bbox_sharpness_ratio": 1.0, "bbox_contrast_ratio": 1.0})
        with Image.open(out / summary["sheets"][0]) as sheet:
            self.assertEqual((sheet.size, sheet.format, sheet.info), ((1600, 900), "PNG", {}))
            self.assertEqual(sheet.getpixel((80, 45)), self.pipeline.BOX_COLORS[2])
            self.assertEqual(sheet.getpixel((0, 144)), self.pipeline.BOX_COLORS[9])

    def test_coco_interpolation_and_small_area_rules(self):
        def box(class_id, xywh):
            return {"class_id": class_id, "bbox": [v / d for v, d in zip(xywh, (640, 360, 640, 360))]}

        car_small = box(2, [10, 10, 20, 20])
        car_large = box(2, [50, 50, 80, 90])
        person = box(0, [220, 90, 20, 30])
        gt = {"one": [car_small, car_large], "two": [person], "empty": []}
        preds = {"one": [dict(car_large, score=0.9), dict(car_small, score=0.8)],
                 "two": [dict(person, score=0.7)], "empty": []}
        perfect = self.pipeline.compute_coco_metrics(gt, preds)
        for key in ("AP", "AP50", "AP75", "AP_small"):
            self.assertEqual(perfect[key], 1)
        self.assertEqual(perfect["per_class"]["car"], {"AP": 1, "AP50": 1, "AP75": 1})
        self.assertIsNone(perfect["per_class"]["bus"]["AP"])
        preds["one"].pop()
        missed = self.pipeline.compute_coco_metrics(gt, preds)
        for key in ("AP", "AP50", "AP75"):
            self.assertAlmostEqual(missed[key], (1 + 51 / 101) / 2)
        self.assertEqual(missed["AP_small"], 0.5)
        self.assertAlmostEqual(missed["per_class"]["car"]["AP50"], 51 / 101)

        preds["one"].append(dict(car_small, score=0.6))
        preds["empty"] = [dict(box(2, [0, 0, 32, 32]), score=0.99)]
        ignored_large = self.pipeline.compute_coco_metrics(gt, preds)
        self.assertEqual(ignored_large["AP_small"], 1)
        self.assertLess(ignored_large["AP"], 1)
        preds["empty"] = [dict(car_small, score=0.99)]
        self.assertEqual(self.pipeline.compute_coco_metrics(gt, preds)["AP_small"], 0.75)

    def test_yolo_dataset_equal_examples_and_inherited_labels(self):
        bdd, splits = self.bdd_fixture()
        rows = splits["C_train"]
        for arm in self.pipeline.ARMS:
            with self.subTest(arm=arm):
                synth = None
                if arm != "D0":
                    synth = self.root / f"synth_{arm}"
                    synth.mkdir()
                    for row in rows:
                        shutil.copyfile(bdd / "images" / "C_train" / row["filename"], synth / row["filename"])
                out = self.root / arm
                paths = self.pipeline.build_yolo_dataset(bdd, out, arm, synth)
                self.assertEqual(len(paths), 2 * len(rows))
                self.assertEqual(len(list((out / "images" / "train").glob("*.jpg"))), 2 * len(rows))
                for row in rows:
                    name = row["filename"]
                    original = bdd / "images" / "C_train" / name
                    second = "orig_b_" if arm == "D0" else "synth_"
                    label = bdd / "labels" / "C_train" / Path(name).with_suffix(".txt")
                    self.assertTrue((out / "images" / "train" / ("orig_a_" + name)).samefile(original))
                    self.assertTrue((out / "images" / "train" / (second + name)).samefile(
                        original if arm == "D0" else synth / name))
                    for prefix in ("orig_a_", second):
                        self.assertTrue((out / "labels" / "train" / (prefix + label.name)).samefile(label))
                self.assertEqual(self.pipeline.build_yolo_dataset(bdd, out, arm, synth), paths)

    def test_hrig_batches_use_batched_guides_and_adapter_gates(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np

        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is unavailable")
        ablation = load_script(SCRIPTS / "08_train_night_illum_ablation.py")
        device = torch.device("cpu")
        latent = (2, 3, 128, 128)
        background = np.full((512, 512, 3), 30, dtype=np.uint8)
        alpha = np.zeros((512, 512), dtype=np.uint8)
        alpha[:64, :64] = 255
        batch_tiles = [(("a.jpg", 0), background, alpha), (("a.jpg", 1), background, alpha)]
        guide = torch.ones(latent)
        concat = torch.zeros(latent)
        stage1_adapter = ablation.Stage1IllumAdapter().eval()
        stage2_adapter = ablation.Stage2GDMDecoupleAdapter().eval()

        def first_stage(batch, key):
            self.assertEqual(batch[key].shape, (2, 512, 512, 3))
            self.assertTrue((batch["masked_background"][:, :64, :64] == -1).all())
            return concat, concat

        def gdm_sample(**kwargs):
            self.assertIs(kwargs["cond"], concat)
            self.assertEqual((kwargs["batch_size"], kwargs["ddim_steps"], kwargs["eta"]), (2, 20, 0.0))
            self.assertEqual(kwargs["x_T"].shape, latent)
            return guide, None

        def stage1(eps, noisy, conditioning):
            self.assertIs(conditioning, concat)
            return stage1_adapter(eps, noisy, conditioning)

        def stage2(eps, input_guide, conditioning, noisy, lamp, rain):
            self.assertIs(input_guide, guide)
            self.assertEqual(lamp.shape, (2, 1, 128, 128))
            self.assertEqual(rain.shape, lamp.shape)
            return stage2_adapter(eps, input_guide, conditioning, noisy, lamp, rain)

        gdm = SimpleNamespace(device=device, first_stage_key="rain_layer", cond_stage_key="masked_background",
                              get_input=first_stage, sample_log=gdm_sample)
        model = SimpleNamespace(device=device, gdm=gdm, first_stage_key="rainy_image",
                                cond_stage_key="masked_background", get_input=first_stage,
                                decode_first_stage=lambda z: z.repeat_interleave(4, 2).repeat_interleave(4, 3),
                                apply_model=lambda x, t, cond, return_ids=False: torch.zeros_like(x))

        def hrig_sample(steps, count, shape, cond, *, eta, x_T, verbose):
            self.assertEqual((steps, count, shape, eta, verbose), (20, 2, latent[1:], 0.0, False))
            self.assertFalse(torch.equal(x_T[0], x_T[1]))
            return model.apply_model(x_T, None, cond), None

        args = SimpleNamespace(precision=32, seed=42, ddim_steps=20, ddim_eta=0.0)
        with patch.object(torch.cuda.amp, "autocast", return_value=nullcontext()), torch.no_grad():
            output = self.pipeline.infer_hrig_batch(torch, model, SimpleNamespace(sample=hrig_sample),
                                                    ablation, (stage1, stage2), batch_tiles, args)
        self.assertEqual(output.shape, (2, 512, 512, 3))
        np.testing.assert_array_equal(output, 127.5)

    def test_hrig_manifest_selects_vertical_alpha_layers(self):
        from types import SimpleNamespace

        import numpy as np
        from PIL import Image

        entries = []
        for intensity, wind in [(10, "wind_0_0_0_0"), (25, "wind_0_0_0_0"), (50, "wind_0_0_0_0"),
                                (100, "wind_0_0_0_0"), (50, "wind_1_0_0_0")]:
            path = Path(f"rainy/scene/{intensity}mm/{wind}/rain_layer/one.png")
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            layer = Image.new("RGBA", (690, 520), (230, 120, 60, 0))
            layer.putalpha(Image.fromarray(np.tile((np.arange(690) % 200).astype(np.uint8), (520, 1))))
            layer.save(target)
            entries.append({"rain_layer": path.as_posix(), "intensity": intensity, "wind": wind})
        manifest = self.root / "trainset_night.json"
        self.pipeline.write_json(manifest, entries)
        arms = self.pipeline.rain_pool(SimpleNamespace(rain_manifest=manifest, rain_root=self.root,
                                                      rain_pool_dir=None))
        self.assertEqual(list(arms), [10, 25, 50, 100])
        self.assertEqual(len(arms[50]), 1)
        first, second = self.pipeline.aligned_rain_tiles(arms[50][0], np.random.default_rng(42))
        self.assertEqual(first.shape, (512, 512))
        self.assertEqual(second.shape, first.shape)
        np.testing.assert_array_equal(first[:, 128:], second[:, :384])
        self.assertEqual((first.min(), first.max()), (0, 199))

    def test_yolo_train_step_count_eval_summary_and_resume(self):
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch

        import numpy as np

        bdd, _ = self.bdd_fixture()
        out = self.root / "yolo"
        train_calls, eval_calls = [], []
        pipeline = self.pipeline
        image_box = [0.375, 0.5, 0.25, 0.5]

        class DetectionTrainer:
            def optimizer_step(self):
                pass

        class Array:
            def __init__(self, value):
                self.value = np.asarray(value)

            def cpu(self):
                return self

            def numpy(self):
                return self.value

            def tolist(self):
                return self.value.tolist()

        class FakeYOLO:
            def __init__(self, weights):
                self.weights = weights

            def train(self, trainer, **opts):
                self.trainer = trainer()
                train_calls.append(opts)
                self.trainer.train_loader = SimpleNamespace(dataset=[None] * 4)
                for _ in range(4):
                    self.trainer.optimizer_step()
                self.trainer.best = Path(opts["project"]) / opts["name"] / "weights" / "best.pt"
                pipeline.write_text(self.trainer.best, "test checkpoint")

            def predict(self, paths, **opts):
                for filename in paths:
                    yield SimpleNamespace(path=filename, orig_shape=(360, 640), boxes=SimpleNamespace(
                        xywhn=Array([image_box]), cls=Array([2]), conf=Array([0.9])))

            def val(self, data, **opts):
                eval_calls.append((self.weights, Path(data).stem))
                return SimpleNamespace(box=SimpleNamespace(map=0.81, map50=0.92))

        modules = {name: ModuleType(name) for name in
                   ("ultralytics", "ultralytics.models", "ultralytics.models.yolo", "ultralytics.models.yolo.detect")}
        modules["ultralytics"].YOLO = FakeYOLO
        modules["ultralytics.models.yolo.detect"].DetectionTrainer = DetectionTrainer
        cli = ["--mode", "train-eval-yolo", "--bdd-dir", str(bdd), "--out-dir", str(out),
               "--arms", "D0", "--seeds", "42", "123", "--batch", "2", "--epochs", "2"]
        with patch.dict(sys.modules, modules):
            pipeline.train_eval_yolo(pipeline.parse_args(cli)[1])
        self.assertEqual(len(train_calls), 2)
        for opts in train_calls:
            self.assertEqual((opts["batch"], opts["nbs"], opts["patience"]), (2, 2, 0))
            self.assertEqual((opts["mosaic"], opts["mixup"], opts["copy_paste"], opts["amp"]), (0, 0, 0, False))
        self.assertEqual([name for _, name in eval_calls], ["R_test", "C_test"] * 2)
        self.assertTrue(all(Path(weights).name == "best.pt" for weights, _ in eval_calls))
        path = out / "yolo_ablation_summary.json"
        before = self.read_json(path)
        for split in ("R_test", "C_test"):
            report = before["arms"]["D0"]["aggregate"][split]
            self.assertEqual(report["AP"], {"mean": 0.5, "std": 0, "n": 2})
            self.assertEqual(report["map50"], {"mean": 0.92, "std": 0, "n": 2})
        with patch.object(pipeline, "train_yolo_run", side_effect=AssertionError("retrained completed run")):
            pipeline.train_eval_yolo(pipeline.parse_args([*cli, "--resume"])[1])
        self.assertEqual(self.read_json(path), before)


class BDDResidualFollowupTests(unittest.TestCase):
    bdd_fixture = BDDNightDetectionTests.bdd_fixture
    sample = staticmethod(BDDNightDetectionTests.sample)
    read_json = staticmethod(Phase1Tests.read_json)

    def setUp(self):
        Phase1Tests.setUp(self)
        self.followup = load_script(BDD_FOLLOWUP)
        self.pipeline = self.followup.pipeline

    def synth_fixture(self, bdd, rows):
        from PIL import Image

        synth = self.root / "synth_d3"
        for row in rows:
            original = self.pipeline.bdd_image(bdd, "C_train", row)
            self.pipeline.save_clean(Image.new("RGB", self.pipeline.SIZE, (225, 178, 117)), synth / original.name)
        return synth

    def test_residual_synthesis_replays_hrig_tiles_and_preserves_unmasked_pixels(self):
        from unittest.mock import patch

        import numpy as np
        from PIL import Image, ImageFilter

        bdd, splits = self.bdd_fixture()
        rows = splits["C_train"]
        d3 = self.synth_fixture(bdd, rows)
        layers = []
        for intensity in (10, 50):
            for variant in range(2):
                path = Path(f"rainy/{intensity}mm/wind_0_0_0_0/rain_layer/{variant}.png")
                target = self.root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                alpha = np.zeros((560, 700), dtype=np.uint8)
                x = 200 + intensity + 100 * variant
                alpha[80:180, x:x + 12] = 255
                alpha[220:320, x + 24:x + 28] = 65
                alpha[185, x] = 2
                layer = Image.new("RGBA", (700, 560))
                layer.putalpha(Image.fromarray(alpha))
                layer.save(target)
                layers.append({"rain_layer": path.as_posix(), "wind": "wind_0_0_0_0"})
        manifest = self.root / "trainset_night.json"
        self.pipeline.write_json(manifest, layers)
        out = self.root / "synth_d3_res"
        cli = ["--mode", "synth-d3-res", "--bdd-dir", str(bdd), "--out-dir", str(out),
               "--d3-dir", str(d3), "--rain-manifest", str(manifest), "--rain-root", str(self.root)]
        _, args = self.followup.parse_args(cli)
        jobs = list(self.pipeline.hrig_jobs(bdd, rows, self.pipeline.rain_pool(args), 42))
        with patch.object(self.followup, "rain_mask", wraps=self.followup.rain_mask) as make_mask, \
                patch.object(self.pipeline, "save_clean", wraps=self.pipeline.save_clean) as save:
            self.followup.main(cli)
        self.assertEqual(make_mask.call_count, len(rows))
        self.assertEqual(save.call_count, len(rows))
        coverage, weights = [], []
        for i, row in enumerate(rows):
            name = row["filename"]
            (left_key, _, left), (right_key, _, right) = jobs[2 * i:2 * i + 2]
            self.assertEqual((left_key, right_key), ((name, 0), (name, 1)))
            replay_left, replay_right, radius, boost = make_mask.call_args_list[i].args
            np.testing.assert_array_equal(replay_left, left)
            np.testing.assert_array_equal(replay_right, right)
            self.assertEqual((radius, boost), (1.2, 1.35))
            height = self.pipeline.SIZE[1]
            offset = self.pipeline.TILE_OFFSET
            alpha = np.concatenate((left[:height, :offset], right[:height]), axis=1)
            halo = Image.fromarray((alpha >= 3).astype(np.uint8) * 255)
            halo = np.asarray(halo.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1.2)),
                              dtype=np.float32) / 255
            mask = np.clip(np.maximum(alpha.astype(np.float32) / 255 * 1.35,
                                      np.where(halo >= 0.02, halo, 0.0) * 0.90), 0, 1)
            coverage.append(np.mean(mask > 0))
            weights.append(mask.mean(dtype=np.float64))
            original = np.asarray(self.pipeline.read_rgb(self.pipeline.bdd_image(bdd, "C_train", row)))
            synthesized = np.asarray(self.pipeline.read_rgb(d3 / name))
            image, path = save.call_args_list[i].args
            pixels = np.asarray(image)
            self.assertTrue(np.any(mask == 0))
            self.assertTrue(np.any((alpha == 0) & (halo > 0) & (halo < 0.02)))
            np.testing.assert_array_equal(pixels[mask == 0], original[mask == 0])
            np.testing.assert_array_equal(pixels[alpha == 255], synthesized[alpha == 255])
            blended = (alpha == 65) & (mask < 1)
            self.assertTrue(np.any(blended))
            low = np.minimum(original[blended], synthesized[blended])
            high = np.maximum(original[blended], synthesized[blended])
            self.assertTrue(np.all((low < pixels[blended]) & (pixels[blended] < high)))
            expected = np.rint(original * (1 - mask[..., None]) + synthesized * mask[..., None]).astype(np.uint8)
            np.testing.assert_array_equal(pixels, expected)
            self.assertEqual(path, out / name)
            with Image.open(path) as saved:
                self.assertEqual((saved.size, saved.format, saved.mode), ((640, 360), "JPEG", "RGB"))
                self.assertFalse(saved.getexif())
                self.assertTrue({"icc_profile", "comment", "xmp", "exif"}.isdisjoint(saved.info))
        report = self.read_json(out / "synth_d3_res_metrics.json")
        self.assertEqual((report["seed"], report["count"], report["halo_radius"], report["streak_boost"]),
                         (42, len(rows), 1.2, 1.35))
        self.assertAlmostEqual(report["mean_mask_coverage"], sum(coverage) / len(rows))
        self.assertAlmostEqual(report["mean_mask_weight"], sum(weights) / len(rows))
        self.assertAlmostEqual(report["exact_orig_pixel_fraction"], 1 - report["mean_mask_coverage"])
        self.assertGreater(report["total_seconds"], 0)

    def test_followup_datasets_have_exact_mix_and_matching_label_links(self):
        from collections import Counter

        bdd, splits = self.bdd_fixture(10)
        rows = splits["C_train"]
        city, highway, residential = self.pipeline.SCENES
        for row, scene in zip(rows, [city] * 5 + [highway] * 3 + [residential] * 2):
            row["scene"] = scene
        synth = self.synth_fixture(bdd, rows)
        for arm, synth_count in (("D3_res50", 10), ("D3_res20", 4)):
            with self.subTest(arm=arm):
                out = self.root / arm
                paths = self.followup.build_followup_dataset(bdd, out, arm, synth, rows=rows, split_seed=123)
                images, labels = out / "images" / "train", out / "labels" / "train"
                synthetic = {path.name[len("synth_"):] for path in paths if path.name.startswith("synth_")}
                self.assertEqual(len(synthetic), synth_count)
                self.assertEqual(len(paths), 20)
                self.assertEqual(set(images.glob("*.jpg")), set(paths))
                self.assertEqual(len(list(labels.glob("*.txt"))), 20)
                if arm == "D3_res20":
                    self.assertEqual(Counter(row["scene"] for row in rows if row["filename"] in synthetic),
                                     {city: 2, highway: 1, residential: 1})
                    replay = self.followup.build_followup_dataset(bdd, out, arm, synth,
                                                                  rows=rows[::-1], split_seed=123)
                    self.assertEqual(set(replay), set(paths))
                for row in rows:
                    original = self.pipeline.bdd_image(bdd, "C_train", row)
                    label = bdd / "labels" / "C_train" / original.with_suffix(".txt").name
                    second = ("synth_", synth / original.name) if original.name in synthetic else ("orig_b_", original)
                    for prefix, source in (("orig_a_", original), second):
                        self.assertTrue((images / (prefix + original.name)).samefile(source))
                        self.assertTrue((labels / (prefix + label.name)).samefile(label))

    def test_followup_training_cli_aggregates_exact_steps_and_resumes(self):
        from unittest.mock import patch

        bdd, splits = self.bdd_fixture(400)
        synth = self.synth_fixture(bdd, splits["C_train"])
        out = self.root / "followup"
        legacy_arms = ("D3_res50", "D3_res20")
        cli = ["--mode", "train-eval-followup", "--bdd-dir", str(bdd), "--d3-res-dir", str(synth),
               "--out-dir", str(out), "--seeds", "42", "123", "--split-seed", "7"]

        def mock_train(args, arm, seed, data_path, eval_yamls, locked_splits, config, run_dir):
            self.assertFalse(args.resume)
            self.assertEqual(config["expected_optimizer_steps"], 2000)
            self.assertEqual(config["train_images"], 800)
            self.assertEqual((args.epochs, args.batch, args.imgsz, args.workers, args.device, args.weights),
                             (40, 16, 640, 4, "0", "yolov8s.pt"))
            self.assertEqual(locked_splits, splits)
            self.assertEqual(set(eval_yamls), {"R_test", "C_test"})
            self.assertTrue(data_path.is_file())
            for split, yaml_path in eval_yamls.items():
                locked_image = self.pipeline.bdd_image(bdd, split, splits[split][0])
                self.assertIn(f'val: "{(yaml_path.parent / (split + ".txt")).as_posix()}"',
                              yaml_path.read_text(encoding="utf-8"))
                self.assertEqual(yaml_path.with_suffix(".txt").read_text(encoding="utf-8").splitlines(),
                                 [locked_image.as_posix()])
            metrics = {"AP": 0.25 if seed == 42 else 0.75, "AP50": 0.8, "AP75": 0.4, "AP_small": None,
                       "per_class": {"car": 0.5}, "map50_95": 0.6, "map50": 0.7}
            return {"arm": arm, "seed": seed, "config": config, "optimizer_steps": 2000,
                    "tests": {split: metrics for split in eval_yamls}}

        with patch.object(self.pipeline, "train_yolo_run", side_effect=mock_train) as train:
            self.followup.main(cli)
        self.assertEqual([(call.args[1], call.args[2]) for call in train.call_args_list],
                         [(arm, seed) for arm in legacy_arms for seed in (42, 123)])
        summary = out / "yolo_followup_summary.json"
        report = self.read_json(summary)
        self.assertEqual(set(report), {"config", "arms"})
        self.assertEqual(report["config"]["expected_optimizer_steps"], 2000)
        self.assertEqual(report["arms"]["D3_res20"]["per_seed"][0]["config"]["split_seed"], 7)
        for arm in legacy_arms:
            result = report["arms"][arm]
            self.assertEqual([run["optimizer_steps"] for run in result["per_seed"]], [2000, 2000])
            for split in ("R_test", "C_test"):
                aggregate = result["aggregate"][split]
                self.assertEqual(aggregate["AP"]["mean"], 0.5)
                self.assertEqual(aggregate["AP"]["n"], 2)
                self.assertEqual(aggregate["AP_small"], {"mean": None, "std": None, "n": 0})
                self.assertEqual(aggregate["per_class"]["car"], {"mean": 0.5, "std": 0, "n": 2})
        with patch.object(self.pipeline, "train_yolo_run") as train:
            self.followup.main([*cli, "--resume"])
            train.assert_not_called()
        self.assertEqual(self.read_json(summary), report)

    def test_twenty_percent_controls_match_d3_filenames_and_source_links(self):
        from unittest.mock import patch

        bdd, splits = self.bdd_fixture(400)
        rows = splits["C_train"]
        for index, row in enumerate(rows):
            row["scene"] = self.pipeline.SCENES[index % len(self.pipeline.SCENES)]
        manifest_path = bdd / "split_manifest.json"
        manifest = self.read_json(manifest_path)
        manifest["splits"] = splits
        self.pipeline.write_json(manifest_path, manifest)
        seed = 123
        expected = self.followup.stratified_synth_names(rows, seed)
        self.assertEqual(len(expected), 160)
        d3 = self.synth_fixture(bdd, rows)
        d3_paths = self.followup.build_followup_dataset(bdd, self.root / "D3_res20", "D3_res20",
                                                        d3, rows=rows, split_seed=seed)
        self.assertEqual({path.name[6:] for path in d3_paths if path.name.startswith("synth_")}, expected)
        source_dirs = {arm: self.root / arm for arm in ("D1_20", "D2_res20")}
        for source in source_dirs.values():
            source.mkdir()
            for name in expected:
                shutil.copyfile(d3 / name, source / name)
        out = self.root / "followup"
        cli = ["--mode", "train-eval-followup", "--bdd-dir", str(bdd), "--out-dir", str(out),
               "--arms", *source_dirs, "--d1-dir", str(source_dirs["D1_20"]),
               "--d2-res-dir", str(source_dirs["D2_res20"]), "--seeds", "42", "--split-seed", str(seed),
               "--summary-name", "controls.json"]

        def mock_train(args, arm, seed, data_path, eval_yamls, locked_splits, config, run_dir):
            self.assertIsNone(args.d3_res_dir)
            self.assertEqual(config["synth_dir"], str(source_dirs[arm].resolve()))
            self.assertEqual((config["train_images"], config["expected_optimizer_steps"]), (800, 2000))
            self.assertEqual(config["split_seed"], 123)
            images = data_path.parent / "images" / "train"
            labels = data_path.parent / "labels" / "train"
            self.assertEqual(len(list(images.glob("*.jpg"))), 800)
            self.assertEqual(len(list(labels.glob("*.txt"))), 800)
            self.assertEqual({path.name[6:] for path in images.glob("synth_*.jpg")}, expected)
            for row in rows:
                original = self.pipeline.bdd_image(bdd, "C_train", row)
                name = original.name
                label = bdd / "labels" / "C_train" / original.with_suffix(".txt").name
                second = ("synth_", source_dirs[arm] / name) if name in expected else ("orig_b_", original)
                for prefix, source in (("orig_a_", original), second):
                    self.assertTrue((images / (prefix + name)).samefile(source))
                    self.assertTrue((labels / (prefix + label.name)).samefile(label))
            return {"arm": arm, "seed": seed, "config": config, "optimizer_steps": 2000,
                    "tests": {split: {"AP": 0.5} for split in eval_yamls}}

        with patch.object(self.pipeline, "train_yolo_run", side_effect=mock_train) as train:
            self.followup.main(cli)
        self.assertEqual([call.args[1] for call in train.call_args_list], list(source_dirs))
        self.assertEqual(set(self.read_json(out / "controls.json")["arms"]), set(source_dirs))

    def test_render_rtest_compare_prioritizes_rich_scenes_and_writes_clean_grids(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from PIL import Image

        bdd, splits = self.bdd_fixture()
        rain_rows = []
        for name, classes in (("sign", ["car", "pedestrian", "traffic sign"]),
                              ("light", ["car", "pedestrian", "traffic light"]),
                              ("many", ["car", "pedestrian"] + ["car"] * 4),
                              ("few", ["car", "traffic light"])):
            sample = self.sample(name, weather="rainy")
            sample["detections"]["detections"] = [
                {"label": label, "bounding_box": [0.25 + index / 16, 0.25, 0.125, 0.125]}
                for index, label in enumerate(classes)
            ]
            row, = self.pipeline.bdd_records([sample])
            rain_rows.append(row)
            image = Image.new("RGB", self.pipeline.SIZE, (14, 17, 22))
            exif = image.getexif()
            exif[315] = "fixture metadata"
            image.save(self.pipeline.bdd_image(bdd, "R_test", row), exif=exif)
        manifest_path = bdd / "split_manifest.json"
        manifest = self.read_json(manifest_path)
        splits["R_test"] = rain_rows
        manifest["splits"] = splits
        self.pipeline.write_json(manifest_path, manifest)
        out = self.root / "comparison"
        cli = ["--mode", "render-rtest-compare", "--bdd-dir", str(bdd), "--out-dir", str(out),
               "--model-spec", "D0=/models/base/best.pt", "--model-spec", "D3_res20=/models/res/best.pt",
               "--num-images", "3", "--conf", "0.4", "--iou", "0.6", "--imgsz", "512", "--device", "cpu",
               "--seed", "123"]

        def predict(paths, detections):
            for path in reversed(paths):
                xywh, classes, scores = zip(*detections) if detections else ([], [], [])
                boxes = SimpleNamespace(xywhn=Mock(), cls=Mock(), conf=Mock())
                for tensor, values in zip((boxes.xywhn, boxes.cls, boxes.conf), (xywh, classes, scores)):
                    tensor.cpu.return_value.tolist.return_value = values
                yield SimpleNamespace(path=path, orig_shape=(360, 640), boxes=boxes)

        xywh = [0.5, 0.5, 0.25, 0.25]
        base = Mock()
        base.predict.side_effect = lambda paths, **_: predict(paths, [(xywh, 2, 0.9), (xywh, 0, 0.2)])
        residual = Mock()
        residual.predict.side_effect = lambda paths, **_: predict(paths, [])
        yolo = Mock(side_effect=[base, residual])
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=yolo)}):
            self.followup.main(cli)
        summary = self.read_json(out / "rtest_compare_summary.json")
        self.assertEqual((summary["conf"], summary["iou"], summary["imgsz"], summary["seed"]), (0.4, 0.6, 512, 123))
        self.assertEqual(list(summary["models"]), ["D0", "D3_res20"])
        self.assertEqual([Path(call.args[0]).parent.name for call in yolo.call_args_list], ["base", "res"])
        names = [entry["filename"] for entry in summary["images"]]
        self.assertEqual(set(names[:2]), {"sign.jpg", "light.jpg"})
        self.assertEqual(names[2:], ["many.jpg"])
        self.assertEqual(names, [row["filename"] for row in self.followup.select_rtest_rows(rain_rows[::-1], 3, 123)])
        paths = [str((bdd / "images" / "R_test" / name).absolute()) for name in names]
        for model in (base, residual):
            model.predict.assert_called_once_with(paths, stream=True, conf=0.4, iou=0.6, imgsz=512,
                                                  device="cpu", verbose=False)
        self.assertEqual(len(list(out.glob("*.png"))), 3)
        for index, entry in enumerate(summary["images"], start=1):
            self.assertEqual(entry["grid"], f"{index:02d}_{Path(entry['filename']).stem}_rtest_pred.png")
            self.assertEqual(entry["gt_box_count"], 3 if index < 3 else 6)
            self.assertEqual(entry["models"]["D0"]["detection_count"], 1)
            self.assertEqual(entry["models"]["D0"]["per_class"]["car"], 1)
            self.assertEqual(entry["models"]["D0"]["per_class"]["pedestrian"], 0)
            self.assertEqual(entry["models"]["D3_res20"]["detection_count"], 0)
            with Image.open(out / entry["grid"]) as grid:
                self.assertEqual((grid.size, grid.format, grid.mode), ((1920, 388), "PNG", "RGB"))
                self.assertFalse(grid.info)
                self.assertEqual(grid.getpixel((160, 118)), self.pipeline.BOX_COLORS[2])
                self.assertEqual(grid.getpixel((880, 163)), self.pipeline.BOX_COLORS[2])
                self.assertEqual(grid.getpixel((881, 164)), self.pipeline.BOX_COLORS[2])
                self.assertEqual(grid.getpixel((882, 165)), grid.getpixel((1522, 165)))


if __name__ == "__main__":
    unittest.main()
