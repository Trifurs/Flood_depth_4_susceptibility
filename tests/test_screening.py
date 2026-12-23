"""Check model-independent screening rules against small constructed examples."""

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from scripts.screen_predictors import FIELDS, PRIORITY, diagnostics, maximum_sets, variance_inflation


def matrix(names, pairs=()):
    a = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for i, j, value in pairs:
        a.loc[i, j] = a.loc[j, i] = value
    return a


class Screen(unittest.TestCase):
    def test_common_grid_and_equality(self):
        names = ["A", "B", "C"]
        x = matrix(names, [("A", "B", -0.8)])
        y = matrix(names, [("C", "B", 0.81)])
        self.assertEqual(maximum_sets({500: (x, x), 5000: (y, y)})[0][0], ["A", "C"])

    def test_vif_without_pairwise_conflict(self):
        x = matrix(["A", "B", "C"], [("A", "C", 0.7), ("B", "C", 0.7)])
        self.assertAlmostEqual(variance_inflation(x, list(x))["C"], 50.0)
        valid = maximum_sets({500: (x, x)})
        self.assertEqual(len(valid), 3)
        self.assertTrue(all(len(f) == 2 and v < 10 for f, v in valid))

    def test_hydrological_preference(self):
        a = matrix([PRIORITY[0], "TRI"], [(PRIORITY[0], "TRI", 0.9)])
        self.assertEqual(maximum_sets({1000: (a, a)})[0][0], [PRIORITY[0]])

    def test_rank_correlation_and_imputation(self):
        f = pd.DataFrame({"a": [1, 2, 3, 4], "b": [1, 2, 3, 100]})
        r, p = diagnostics(f)
        self.assertEqual(r.loc["a", "b"], 1)
        self.assertLess(p.loc["a", "b"], 0.80)
        f.loc[1, "a"] = np.nan
        with self.assertRaises(ValueError):
            diagnostics(f)

    def test_frozen_design(self):
        loc = Path(__file__).resolve().parents[1] / "experiments/europe/retained.json"
        removed = {"SOC_0_5", "Curv_mean", "TRI_500m", "HAND_fstd3"}
        self.assertEqual(json.loads(loc.read_text()), [k for k in FIELDS if k not in removed])
