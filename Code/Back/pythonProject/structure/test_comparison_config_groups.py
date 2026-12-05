"""Comparison rows pair AA and EA only when the shared configuration matches."""
import unittest

from structure.comparison_config_signature import comparison_signature


class SignatureTests(unittest.TestCase):
    def test_different_attributes_are_different_rows(self):
        base = {
            "enhanced_pool_id": "enhanced_r004",
            "config_id": "cfg-a",
            "algorithm_input_path": "algorithm_input/cfg-a",
            "attributes": ["year", "price"],
            "candidate_pool_strategy": "near_skyline",
            "sample_n": 100,
            "seed": 42,
            "epsilon": 0.25,
            "epochs": 1000,
            "action_space": 5,
        }
        other = dict(base)
        other["attributes"] = ["year", "comfort_score"]
        other["config_id"] = "cfg-b"
        self.assertNotEqual(comparison_signature(base), comparison_signature(other))

    def test_same_shared_fields_pair_even_when_algorithm_differs(self):
        shared = {
            "enhanced_pool_id": "enhanced_r004",
            "config_id": "cfg-a",
            "algorithm_input_path": "algorithm_input/cfg-a",
            "attributes": ["year", "price", "mileage", "tax"],
            "candidate_pool_strategy": "near_skyline",
            "sample_n": 100,
            "seed": 42,
            "epsilon": 0.25,
            "epochs": 1000,
            "action_space": 5,
        }
        aa = dict(shared, algorithm="AA", model_run_id="train_aa")
        ea = dict(shared, algorithm="EA", model_run_id="train_ea")
        self.assertEqual(comparison_signature(aa), comparison_signature(ea))


if __name__ == "__main__":
    unittest.main()
