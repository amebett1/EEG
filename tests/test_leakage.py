"""Unit tests for data-leakage prevention and checkpoint selection consistency."""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ml.leakage_overfitting_audit import simulate_best_epoch
from src.ml.train_baseline import get_models


class LeakagePreventionTests(unittest.TestCase):
    def test_groupkfold_has_zero_participant_overlap(self):
        groups = np.repeat(np.arange(39), 50)
        y = np.tile([0, 0, 0, 0, 0, 0, 1], len(groups) // 7 + 1)[: len(groups)]
        seen_test = []
        for tr, te in GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups):
            tr_subs = set(np.unique(groups[tr]))
            te_subs = set(np.unique(groups[te]))
            self.assertEqual(len(tr_subs & te_subs), 0)
            seen_test.extend(te_subs)
        self.assertEqual(sorted(seen_test), list(range(39)))

    def test_baseline_scalers_are_inside_sklearn_pipelines(self):
        models = get_models()
        for name in ("LDA", "Logistic Regression", "RBF SVM"):
            pipe = models[name]
            self.assertIsInstance(pipe, Pipeline)
            self.assertIn("scaler", pipe.named_steps)
            self.assertIsInstance(pipe.named_steps["scaler"], StandardScaler)

    def test_simulate_best_epoch_respects_min_delta(self):
        # Improvement of 5e-5 (< 1e-4) at index 2 must NOT overwrite index 1
        losses = [0.30, 0.20000, 0.19995, 0.21000]
        self.assertEqual(simulate_best_epoch(losses, min_delta=1e-4), 1)
        # Improvement of 2e-4 (> 1e-4) at index 2 MUST overwrite index 1
        losses_better = [0.30, 0.20000, 0.19980, 0.21000]
        self.assertEqual(simulate_best_epoch(losses_better, min_delta=1e-4), 2)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_eegnet_scale_depends_strictly_on_training_subset(self):
        import torch
        from src.dl.train_eegnet import train_eegnet

        rng = np.random.default_rng(7)
        X_tr = rng.normal(0, 5.0, size=(12, 3, 301)).astype(np.float32)
        y_tr = np.tile([0, 1], 6)
        X_va_1 = rng.normal(0, 5.0, size=(6, 3, 301)).astype(np.float32)
        X_va_2 = X_va_1 * 100.0  # Extreme shift in validation set must not alter training scale
        y_va = np.tile([0, 1], 3)

        _, _, scale_1 = train_eegnet(
            X_tr, y_tr, X_va_1, y_va, epochs=1, batch_size=4,
            eval_batch_size=3, device=torch.device("cpu"), seed=42,
        )
        _, _, scale_2 = train_eegnet(
            X_tr, y_tr, X_va_2, y_va, epochs=1, batch_size=4,
            eval_batch_size=3, device=torch.device("cpu"), seed=42,
        )
        self.assertAlmostEqual(scale_1, float(X_tr.std()), places=5)
        self.assertAlmostEqual(scale_1, scale_2, places=6)


if __name__ == "__main__":
    unittest.main()
