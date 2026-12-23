"""Offline tests using temporary arrays and archives."""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for module in (".", "experiments/europe", "experiments/analysis", "tools"):
    sys.path.insert(0, str(ROOT / module))

from extract_strata import fractional_bins
from extract_scores import grid_metrics
from experiments.basins.basin_severity import summarise
from data import INPUTS, archive_root, catalogue, relative, stage
from experiments.preprocessing.project_paths import inventory, native_maps
from experiments.sensitivity_checks.verify import REQUIRED, data_root


class NumericalWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.work = Path(cls.temp.name)
        schema = cls.work / "europe/tables"
        schema.mkdir(parents=True)
        shutil.copyfile(ROOT / "configs/fields.json", schema / "fields.json")
        cls.old = os.environ.get("FLOOD_NEXT")
        os.environ["FLOOD_NEXT"] = str(cls.work / "next")
        import settings

        cls.cache = settings.C

    @classmethod
    def tearDownClass(cls):
        if cls.old is None:
            os.environ.pop("FLOOD_NEXT", None)
        else:
            os.environ["FLOOD_NEXT"] = cls.old
        cls.temp.cleanup()

    def test_verification_selective_archive_read(self):
        archive = self.work / "derived_data.zip"
        root = self.work / "replay_data"
        prefix = "derived_data/"
        with zipfile.ZipFile(archive, "w") as package:
            for name in REQUIRED:
                package.writestr(prefix + name, name)
            package.writestr(prefix + "verify.py", "unneeded")
        extracted = data_root(archive, root)
        files = {f.relative_to(extracted).as_posix() for f in extracted.rglob("*") if f.is_file()}
        self.assertEqual(files, set(REQUIRED))
        self.assertEqual(data_root(extracted, None), extracted)
        self.assertEqual((extracted / REQUIRED[0]).read_text(), REQUIRED[0])

    def test_verification_missing_input(self):
        with tempfile.TemporaryDirectory(dir=self.work) as empty:
            with self.assertRaisesRegex(FileNotFoundError, "Missing validation input"):
                data_root(Path(empty), None)

    def test_remap_at_raster_edges(self):
        from settings import remap

        corners = np.array([0, 12399, 11799 * 12400, 11800 * 12400 - 1])
        for m in (500, 1000, 2000, 5000):
            h, w = 11800 // (m // 500), 12400 // (m // 500)
            np.testing.assert_array_equal(remap(corners, m), [0, w - 1, (h - 1) * w, h * w - 1])

    def test_target_support(self):
        from targets import aggregate

        z = pd.DataFrame(
            {
                "e": [0, 0, 0, 1],
                "gid": [0, 1, 4, 0],
                "a": [1.0, 3.0, 2.0, 2.0],
                "v": [1.0, 6.0, 4.0, 8.0],
                "deep20": [1.0, 6.0, 4.0, 8.0],
            }
        )
        t = aggregate(z, 1000)
        self.assertEqual(t.shape[0], 3)
        self.assertEqual(t.v.sum(), z.v.sum())
        self.assertEqual(t.a.sum(), z.a.sum())
        self.assertAlmostEqual(t.v.iloc[0] / t.a.iloc[0], 1.75)
        self.assertEqual(t.e.tolist(), [0, 0, 1])

    def test_fractional_selection(self):
        from evaluate import cutoffs, choose

        scores = np.array([5, 4, 4, 1, 0], dtype="f4")
        support = np.array([1, 2, 2, 5, 0])
        cut = next(cutoffs(scores, support, [0.30]))
        selected = choose(scores, cut)
        np.testing.assert_allclose(selected, [1, 0.5, 0.5, 0, 0])
        self.assertEqual(np.dot(selected, support), 3.0)

    def test_depth_ties(self):
        x = np.array([1.0, 1.0, 1.0, 2.0])
        w = np.array([2.0, 1.0, 3.0, 2.0])
        bins = list(fractional_bins(x, w, 4))
        parts = np.zeros((4, len(x)))
        for j, (ix, weight) in enumerate(bins):
            parts[j, ix] = weight
        np.testing.assert_allclose(parts.sum(axis=0), w)
        np.testing.assert_allclose(parts.sum(axis=1), 2.0)
        np.testing.assert_allclose(parts[:3, :3], np.tile(w[:3] / 3, (3, 1)))

    def test_depth_differences_weight_floods_equally(self):
        # Flood a spans two susceptibility intervals (differences 1 m and 3 m).
        # Flood b spans one interval (-1 m). Their equally weighted mean is 0.5 m.
        df = pd.DataFrame(
            {
                "basin": ["Rhine", "Rhine", "Rhine", "East_joint"],
                "event_id": ["a", "a", "b", "a"],
                "P_interval": [1, 2, 1, 1],
                "area_low_m2": [1, 2, 2, 1],
                "volume_low_m3": [1, 2, 4, 1],
                "area_high_m2": [2, 1, 4, 1],
                "volume_high_m3": [4, 4, 4, 1],
            }
        )
        result = summarise(df).set_index("basin")
        self.assertAlmostEqual(result.loc["Rhine", "mean_contrast_m"], 0.5)
        self.assertEqual(result.loc["Rhine", "paired_events"], 2)
        self.assertEqual(result.loc["Rhine", "positive_events"], 1)
        self.assertEqual(result.loc["East_joint", "positive_events"], 0)
        with self.assertRaises(AssertionError):
            summarise(pd.concat([df, df.iloc[:1]], ignore_index=True))

    def test_pair_concordance(self):
        # Positives {0.9,0.3} vs negatives {0.3,0.1} give 3.5 of 4 wins.
        with redirect_stdout(io.StringIO()):
            rows, cuts = grid_metrics(
                np.array([0.9, 0.3, 0.3, 0.1]), np.array([0.9, 0.3]), "P", "all"
            )
        self.assertEqual(rows.concordance_x2.sum(), 7)
        self.assertAlmostEqual(rows.sum_precision.sum() / 2, (1 + 2 / 3) / 2)
        self.assertEqual(len(cuts), 6)

    def test_residential_curve(self):
        from labels_extra import damage

        np.testing.assert_allclose(
            damage([0, 0.5, 1.0, 1.25, 6.0, 10.0]), [0, 0.25, 0.40, 0.45, 1.0, 1.0]
        )

    def test_fit_and_reopen(self):
        from fit import train
        from evaluate import pred
        import xgboost as xgb

        rng = np.random.default_rng(42)
        from settings import cols
        self.assertEqual(len(cols), 19)
        x = rng.normal(size=(240, len(cols))).astype("f4")
        np.save(self.cache / "X_500.npy", x)
        frame = pd.DataFrame(
            {
                "ix": np.arange(60),
                "freq": rng.integers(1, 10, 60),
                "depth": rng.uniform(0.2, 3, 60),
                "depth_four": rng.choice([0.25, 0.75, 1.5, 3.0], 60),
            }
        )
        frame.to_parquet(self.cache / "train_500.parquet", index=False)
        with redirect_stdout(io.StringIO()):
            train(500, [17], 1, False)
        folder = self.work / "next/models/500"
        self.assertFalse(np.intersect1d(frame.ix, np.load(folder / "bg_17.npy")).size)
        for head in ("P", "D", "D4", "F"):
            model = xgb.Booster()
            model.load_model(folder / (head + "_17.ubj"))
            self.assertEqual(model.num_boosted_rounds(), 400)
            self.assertEqual(model.num_features(), len(cols))
            np.testing.assert_array_equal(
                model.inplace_predict(x), np.load(self.cache / f"pred_500_17_{head}.npy")
            )
        score = pred(500, 17, "")
        self.assertTrue(np.all((score["Binary"] >= 0) & (score["Binary"] <= 1)))
        self.assertTrue(all(np.isfinite(v).all() for v in score.values()))


class Launcher(unittest.TestCase):
    def test_numbered_source_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rasters = root / "data/01_native_depth/JRC_Flood_Depth_Maps"
            events = root / "data/02_records/03_inventory/event_inventory.csv"
            events.parent.mkdir(parents=True)
            events.touch()
            rasters.mkdir(parents=True)
            self.assertEqual(native_maps(root), rasters)
            self.assertEqual(inventory(root), events)
            other = root / "data/02_release/03_events/event_inventory.csv"
            other.parent.mkdir(parents=True)
            other.touch()
            with self.assertRaises(ValueError):
                inventory(root)
            rasters.rmdir()
            self.assertIsNone(native_maps(root, required=False))
            with self.assertRaises(FileNotFoundError):
                native_maps(root)

    def test_archive_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            example = parent / "05_experiments"
            data = parent / "05_archive"
            data.mkdir()
            (data / "01_samples.zip").touch()
            for source in (parent, example, data):
                self.assertEqual(archive_root(source), data)
            duplicate = parent / "05_copy"
            duplicate.mkdir()
            (duplicate / "01_samples.zip").touch()
            with self.assertRaises(ValueError):
                archive_root(parent)
            self.assertEqual(archive_root(data), data)

    def test_paths(self):
        for unsafe in ("../x.csv", "/x.npy", "nested/../../x.csv", "run.py", "a\\b.csv", "/x.tif"):
            with self.assertRaises(ValueError):
                relative(unsafe)
        self.assertEqual(str(relative("cache/x.npy")), "cache/x.npy")

    def test_replay_keeps_regional_reference_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "replay_data.zip"
            folder = root / "derived_data"
            with zipfile.ZipFile(archive, "w") as z:
                for key in INPUTS:
                    path = folder / key
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(key)
                    z.write(path, path.relative_to(root))
                z.writestr("derived_data/other.csv", "unused")
            for i, source in enumerate((archive, folder)):
                out = root / f"run_{i}"
                records = catalogue(root, source, {"replay"})
                stage(records, out)
                self.assertEqual(len(records), 10)
                for name in ("area_volume.csv", "basin_contrasts.csv"):
                    key = "basin_severity/" + name
                    self.assertEqual((out / "inputs" / key).read_text(), key)
                    self.assertFalse((out / "reanalysis" / key).exists())
                self.assertTrue((out / "reanalysis/matched/thresholds.csv").is_file())

    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "output"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    ROOT / "tools/run_all.py",
                    "--config",
                    ROOT / "configs/local.example.json",
                    "--groups",
                    "full",
                    "basins",
                    "hydraulic",
                    "terrain",
                    "--output",
                    d,
                    "--dry-run",
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertFalse(d.exists())
            for name in (
                "analysis/refit.py",
                "code/more.py",
                "code/fit.py",
                "replay.py terrain",
                "replay.py transfer",
                "code/basin_severity.py --run .. --tag replica",
            ):
                self.assertIn(name, proc.stdout)
