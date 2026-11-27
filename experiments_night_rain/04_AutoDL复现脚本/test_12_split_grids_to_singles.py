import importlib.util
import io
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image, PngImagePlugin


SPEC = importlib.util.spec_from_file_location(
    "split_grids", Path(__file__).with_name("12_split_grids_to_singles.py")
)
splitter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(splitter)

PHASE1 = Path("01_HRIGNet首轮推理验证")
WIDE = Path("02_Step3训练摸底与宽屏验证/widescreen")
CYCLE = Path("02_横向推理对照/CycleGAN_Turbo")
NIGHT = Path("03_夜间光照改进实验")
V2 = NIGHT / "v2_raingated"
V3 = NIGHT / "v3_scaleup_1500"
RTEST = Path("04_下游目标检测验证/rtest_qualitative")
SPOT = Path("04_下游目标检测验证/spot_checks/d2")

CYCLE_FOUR = ("original", "cyclegan_turbo", "hrignet_base", "hrignet_stage2_v2")
CYCLE_FIVE = ("original", "cyclegan_turbo", "intrinsicweather", "hrignet_base", "hrignet_stage2_v2")
NIGHT_LABELS = ("original", "b0_eta1", "b1_eta0", "stage1", "stage2")
RTEST_LABELS = ("gt", "d0", "d1_20", "d2", "d2_res20", "d3_res20")


class SplitGridTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def save_grid(self, relative, tile_size, columns, *, rows=1, header=0, inset=0):
        width, height = tile_size
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("Software", "fixture")
        metadata.add_text("Comment", "fixture", zip=True)
        metadata.add_itxt("Description", "测试")
        exif = Image.Exif()
        exif[305] = "fixture"
        grid = Image.new("RGBA", (columns * width, header + rows * height + inset),
                         (251, 0, 251, 255))
        tiles = []
        for index in range(columns * rows):
            row, col = divmod(index, columns)
            tile = Image.new("RGBA", tile_size, (index + 1, index * 3, 26, 147))
            tile.putpixel((0, 0), (253, 21, index, 150))
            tile.putpixel((width - 1, height - 1), (31, 253, index, 152))
            grid.paste(tile, (col * width, header + row * height))
            tiles.append(tile.convert("RGB"))
        grid.save(path, format="PNG", pnginfo=metadata, exif=exif, dpi=(72, 72),
                  icc_profile=b"fixture")
        return tiles

    def assert_tiles(self, expected):
        self.assertEqual(
            {path.relative_to(self.root) for path in self.root.rglob("*.png")
             if {"singles", "eval_3seed_singles"}.intersection(path.parts)},
            expected.keys(),
        )
        for relative, reference in expected.items():
            with self.subTest(path=relative):
                path = self.root / relative
                with Image.open(path) as tile:
                    self.assertEqual(tile.format, "PNG")
                    self.assertEqual(tile.mode, "RGB")
                    self.assertEqual(tile.size, reference.size)
                    self.assertEqual(tile.tobytes(), reference.tobytes())
                    self.assertEqual(tile.info, {})
                with path.open("rb") as file:
                    self.assertEqual(file.read(8), b"\x89PNG\r\n\x1a\n")
                    while chunk := file.read(8):
                        length, kind = struct.unpack(">I4s", chunk)
                        self.assertIn(kind, {b"IHDR", b"IDAT", b"IEND"})
                        file.seek(length + 4, io.SEEK_CUR)

    def run_cli(self, *flags):
        with redirect_stdout(io.StringIO()) as output:
            splitter.main(["--results-root", str(self.root), *flags])
        return output.getvalue()

    def test_widescreen_panels(self):
        expected = {}
        for folder, labels in (
            (WIDE, ("input", "official", "overlap")),
            (V3 / "widescreen_adapted", ("input", "official", "overlap_base", "overlap_adapted")),
        ):
            tiles = self.save_grid(folder / "scene_comparison.png", (13, 7), len(labels))
            expected.update({folder / "singles" / f"scene_{label}.png": tile
                             for label, tile in zip(labels, tiles)})
        self.assertIn("Wrote 7 single PNGs.", self.run_cli("--keep-grids"))
        self.assert_tiles(expected)

    def test_cyclegan_both_widths_and_phase1_exports(self):
        expected = {}
        for stem, labels in (("synthetic", CYCLE_FOUR), ("real", CYCLE_FIVE)):
            tiles = self.save_grid(CYCLE / "grids" / f"{stem}_compare.png",
                                   (512, 512), len(labels), header=28)
            expected.update({CYCLE / "singles" / stem / f"{label}.png": tile
                             for label, tile in zip(labels, tiles)})
            if stem == "real":
                expected[PHASE1 / "singles/inputs/real.png"] = tiles[0]
                expected[PHASE1 / "singles/intrinsicweather/real.png"] = tiles[2]
        self.run_cli()
        self.assert_tiles(expected)

    def test_night_grids_skip_insets(self):
        expected = {}
        for parent, grid_dir, singles_dir in (
            (NIGHT, "grids", "singles"), (V2, "grids", "singles"),
            (V3, "eval_3seed_grids", "eval_3seed_singles"),
        ):
            tiles = self.save_grid(parent / grid_dir / "scene.png", (256, 256), 5,
                                   header=28, inset=236)
            expected.update({parent / singles_dir / "scene" / f"{label}.png": tile
                             for label, tile in zip(NIGHT_LABELS, tiles)})
        self.run_cli()
        self.assert_tiles(expected)

    def test_rtest_panels(self):
        tiles = self.save_grid(RTEST / "scene_rtest_pred.png", (640, 360), 6, header=28)
        self.run_cli()
        self.assert_tiles({RTEST / "singles/scene" / f"{label}.png": tile
                           for label, tile in zip(RTEST_LABELS, tiles)})

    def test_spot_checks_require_opt_in_and_use_row_major_order(self):
        tiles = self.save_grid(SPOT / "contact_sheet_01.png", (320, 180), 5, rows=5)
        self.run_cli()
        self.assert_tiles({})
        self.run_cli("--include-spot-checks")
        self.assert_tiles({
            SPOT / "singles" / f"contact_sheet_01_r{row + 1}_c{col + 1}.png": tiles[row * 5 + col]
            for row in range(5) for col in range(5)
        })

    def test_bad_dimensions(self):
        for relative, size, flags in (
            (WIDE / "bad_comparison.png", (10, 7), ()),
            (V3 / "widescreen_adapted/bad_comparison.png", (15, 7), ()),
            (CYCLE / "grids/bad_compare.png", (2047, 540), ()),
            (CYCLE / "grids/bad_compare.png", (2560, 539), ()),
            (NIGHT / "grids/bad.png", (1280, 519), ()),
            (V2 / "grids/bad.png", (1279, 520), ()),
            (V3 / "eval_3seed_grids/bad.png", (1280, 521), ()),
            (RTEST / "bad_rtest_pred.png", (3841, 388), ()),
            (SPOT / "contact_sheet_bad.png", (1600, 899), ("--include-spot-checks",)),
        ):
            with self.subTest(path=relative, size=size):
                path = self.root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", size).save(path)
                with self.assertRaisesRegex(ValueError, r"expected|divisible"):
                    self.run_cli("--remove-grids", *flags)
                self.assertTrue(path.is_file())
                self.assert_tiles({})
                path.unlink()

    def test_removal_is_opt_in_and_limited_to_grid_pngs(self):
        grids = (
            (PHASE1 / "grids/phase1.png", (12, 7)),
            (WIDE / "scene_comparison.png", (12, 7)),
            (V3 / "widescreen_adapted/scene_comparison.png", (12, 7)),
            (CYCLE / "grids/scene_compare.png", (2048, 540)),
            (NIGHT / "grids/scene.png", (1280, 520)),
            (V2 / "grids/scene.png", (1280, 520)),
            (V3 / "eval_3seed_grids/scene.png", (1280, 520)),
            (RTEST / "scene_rtest_pred.png", (3840, 388)),
            (SPOT / "contact_sheet_01.png", (1600, 900)),
        )
        for relative, size in grids:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", size).save(path)
        preserved = (
            PHASE1 / "grids/note.md",
            PHASE1 / "grids/raw_outputs/scene.png",
            CYCLE / "grids/raw/scene_compare.png",
            CYCLE / "grids/unrelated.png",
            NIGHT / "grids/manifests/run.json",
            V3 / "eval_3seed_grids/stats.json",
            V3 / "adapter.pt",
            WIDE / "raw_outputs/scene_comparison.png",
            RTEST / "notes.md",
            RTEST / "preview.png",
            SPOT / "raw/contact_sheet_01.png",
        )
        for relative in preserved:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"preserved")
        self.assertIn("Would write", self.run_cli("--dry-run", "--remove-grids", "--include-spot-checks"))
        self.assert_tiles({})
        self.run_cli()
        self.assertTrue(all((self.root / relative).is_file() for relative, _ in grids))

        self.run_cli("--remove-grids")
        for relative, _ in grids[:-1]:
            self.assertFalse((self.root / relative).exists(), relative)
        self.assertFalse((self.root / V2 / "grids").exists())
        self.assertTrue((self.root / SPOT / "contact_sheet_01.png").is_file())
        self.run_cli("--remove-grids", "--include-spot-checks")
        self.assertFalse((self.root / SPOT / "contact_sheet_01.png").exists())
        self.assertEqual(len(list((self.root / SPOT / "singles").glob("*.png"))), 25)
        for relative in preserved:
            self.assertEqual((self.root / relative).read_bytes(), b"preserved")


if __name__ == "__main__":
    unittest.main()
