"""Check the simplified entry point's three exposed choices and early errors."""

import unittest
from unittest.mock import patch

import demo_defog_simplified
import demo_defog


class SimplifiedDemoTests(unittest.TestCase):
    def test_detailed_demo_only_exposes_raw_image_toggle(self):
        for include, expected in ((False, None), (True, "full")):
            with self.subTest(include=include), patch("demo_defog.run_demo", return_value={}) as run:
                demo_defog.main(include_image=include)
                self.assertEqual(run.call_args.kwargs["input_image"], expected)

    def test_fixed_setting_maps_to_exact_node_count(self):
        for setting, pixels in ((8, 32), (16, 64), (32, 128), (64, 128)):
            with self.subTest(setting=setting), patch(
                "demo_defog_simplified.run_demo", return_value={}
            ) as run:
                demo_defog_simplified.main(setting=setting, n_graphs=20, input_type="fingerprint")
                self.assertEqual(run.call_args.kwargs["n_pixels"], pixels)
                self.assertEqual(run.call_args.kwargs["n_nodes_min"], setting)
                self.assertEqual(run.call_args.kwargs["n_nodes_max"], setting)

    def test_missing_large_encoders_fail_before_generation(self):
        for setting in (32, 64):
            for mode in ("embedding", "concat"):
                with self.subTest(setting=setting, mode=mode), patch("demo_defog_simplified.run_demo") as run:
                    with self.assertRaisesRegex(ValueError, "No pretrained image encoder"):
                        demo_defog_simplified.main(setting=setting, n_graphs=20, input_type=mode)
                    run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
