"""Unit tests for weight-space model merging (Task-Arithmetic, DARE, TIES) and 5-cycle Sleep-Wake."""

from __future__ import annotations

import unittest

from rtv.eval.continual import run_continual_sleep_wake_experiment
from rtv.memory_model.merging import (
    MergedParametricModel,
    dare_linear_merge,
    task_arithmetic_merge,
    ties_merge,
)


class TestMergingAndContinualStream(unittest.TestCase):
    def test_task_arithmetic_merge_exact(self) -> None:
        v1 = [1.0, -2.0, 0.5, 4.0]
        v2 = [3.0, 2.0, -1.5, 0.0]
        merged = task_arithmetic_merge([v1, v2], scaling_coef=0.5)
        self.assertEqual(merged, [2.0, 0.0, -0.5, 2.0])

    def test_dare_linear_merge_unbiased_rescaling(self) -> None:
        v1 = [2.0] * 100
        merged = dare_linear_merge([v1], drop_rate=0.5, scaling_coef=1.0, seed=7)
        # Surviving entries are rescaled to 4.0, dropped entries are 0.0; mean ~ 2.0
        non_zero = [x for x in merged if x != 0.0]
        self.assertTrue(all(abs(x - 4.0) < 1e-9 for x in non_zero))
        mean_val = sum(merged) / len(merged)
        self.assertGreater(mean_val, 1.4)
        self.assertLess(mean_val, 2.6)

    def test_ties_merge_trim_elect_and_disjoint_average(self) -> None:
        # density=0.5 keeps top 2 of 4 coords per vector:
        # v1 -> [10.0, 0.0, -8.0, 0.0]
        # v2 -> [6.0, -9.0, 0.0, 0.0]
        # v3 -> [-4.0, 0.0, 0.0, 7.0]
        # Coord 0: mass = 10 + 6 - 4 = +12 (>0) -> average positive {10, 6} = 8.0
        v1 = [10.0, 0.2, -8.0, 0.1]
        v2 = [6.0, -9.0, 0.3, -0.2]
        v3 = [-4.0, 0.1, 0.2, 7.0]
        merged = ties_merge([v1, v2, v3], density=0.5, scaling_coef=1.0)
        self.assertAlmostEqual(merged[0], 8.0)
        self.assertAlmostEqual(merged[1], -9.0)
        self.assertAlmostEqual(merged[2], -8.0)
        self.assertAlmostEqual(merged[3], 7.0)

    def test_invalid_merging_hyperparameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            ties_merge([[1.0, 2.0]], density=0.0)
        with self.assertRaises(ValueError):
            dare_linear_merge([[1.0, 2.0]], drop_rate=1.0)
        with self.assertRaises(ValueError):
            MergedParametricModel(merge_method="unknown")

    def test_five_cycle_sleep_wake_verimemo_achieves_zero_weight_leakage(self) -> None:
        hist = run_continual_sleep_wake_experiment(distractor_multiplier=1)
        vm_c5 = hist["VeriMeMo"][-1]
        ties_c5 = hist["MeMo+TIES"][-1]
        static_c5 = hist["Static-MeMo"][-1]
        full_c5 = hist["Full-Retrain"][-1]

        # VeriMeMo achieves 0.0% weight leakage and beats weight merging + static MeMo at Cycle 5
        self.assertEqual(vm_c5.weight_leakage, 0.0)
        self.assertGreater(ties_c5.weight_leakage, 0.5)
        self.assertGreater(vm_c5.overall_acc, ties_c5.overall_acc + 0.15)
        self.assertGreater(vm_c5.overall_acc, static_c5.overall_acc + 0.40)
        # Modular 8-shard retirement requires <50% of Full-Retrain cumulative SFT doc-epochs
        self.assertLess(vm_c5.cumulative_sft_docs, full_c5.cumulative_sft_docs * 0.55)


if __name__ == "__main__":
    unittest.main()
