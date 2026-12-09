"""Checks for DeFoG-compatible split exports and safe source cleanup."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch
    from defog_conversion import convert_to_defog_pt
except ModuleNotFoundError:  # The core COLORING environment need not contain PyG.
    torch = None


@unittest.skipIf(torch is None, "PyTorch and PyG are optional converter dependencies")
class DeFoGConversionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name) / "source"
        self.output = Path(self.directory.name) / "output"
        self.source.mkdir()

        images = np.tile(np.array([[0, 0], [1, 1]], dtype=np.uint8), (6, 1, 1))
        adjacency = np.tile(
            np.array([[False, True], [True, False]]), (6, 1, 1)
        )
        colors = np.tile(np.array([0, 1], dtype=np.uint8), (6, 1))
        for name, array in (
            ("images", images),
            ("adjacency_matrices", adjacency),
            ("node_colors", colors),
            ("n_nodes", np.full(6, 2, dtype=np.uint8)),
        ):
            np.save(self.source / f"{name}.npy", array)
        (self.source / "summary.json").write_text("{}\n", encoding="utf-8")
        (self.source / "notes.txt").write_text("keep me\n", encoding="utf-8")

    def test_csv_split_exports_images_and_node_colors(self):
        folds = self.source / "folds.csv"
        folds.write_text("train\ntrain\nvalid\nvalid\ntest\ntest\n", encoding="utf-8")
        paths = convert_to_defog_pt(
            self.source, self.output, folds=folds, input_image="full", delete_source=True
        )

        self.assertEqual(paths["valid"].name, "val.pt")
        for path in paths.values():
            data, slices = torch.load(path, weights_only=False)
            self.assertEqual(data.image.shape, (2, 2, 2))
            self.assertEqual(data.x.shape, (4, 2))
            self.assertTrue(torch.equal(data.x[:2], torch.eye(2)))
            self.assertEqual(data.edge_index.shape, (2, 4))
            self.assertTrue(torch.all(data.edge_attr[:, 1] == 1))
            self.assertEqual(slices["n_nodes"].tolist(), [0, 1, 2])
        self.assertFalse(folds.exists())
        self.assertTrue((self.source / "notes.txt").exists())

    def test_explicit_none_splits_and_deletes_only_source_files(self):
        np.save(self.source / "fingerprints.npy", np.zeros((6, 274), dtype=np.float32))
        np.save(self.source / "image_embeddings.npy", np.zeros((6, 128), dtype=np.float32))
        paths = convert_to_defog_pt(
            self.source,
            self.output,
            folds=None,
            include_image=False,
            delete_source=True,
            train_fraction=0.5,
            valid_fraction=1 / 3,
            test_fraction=1 / 6,
            seed=7,
        )
        for path in paths.values():
            data, _ = torch.load(path, weights_only=False)
            self.assertNotIn("image", data)
        self.assertTrue((self.source / "notes.txt").exists())
        self.assertEqual(sorted(path.name for path in self.source.iterdir()), ["notes.txt"])

    def test_single_graph_fold_and_external_csv_retained(self):
        folds = Path(self.directory.name) / "external_folds.csv"
        folds.write_text("train\ntrain\ntrain\ntrain\nvalid\ntest\n", encoding="utf-8")
        paths = convert_to_defog_pt(
            self.source, self.output, folds=folds, input_image="full", delete_source=True
        )
        data, slices = torch.load(paths["test"], weights_only=False)
        self.assertIsNone(slices)
        self.assertEqual(data.image.shape, (1, 2, 2))
        self.assertTrue(folds.exists())

    def test_failed_validation_keeps_source_files(self):
        with patch("defog_conversion._verify_pt", side_effect=ValueError("bad export")):
            with self.assertRaisesRegex(ValueError, "bad export"):
                convert_to_defog_pt(
                    self.source,
                    self.output,
                    folds=None,
                    delete_source=True,
                    train_fraction=0.5,
                    valid_fraction=1 / 3,
                    test_fraction=1 / 6,
                    seed=7,
                )
        self.assertTrue((self.source / "images.npy").exists())
        self.assertFalse((self.output / "train.pt").exists())

    def test_precomputed_modes_preserve_sample_order_and_feature_layout(self):
        folds = self.source / "folds.csv"
        folds.write_text("train\ntrain\nvalid\nvalid\ntest\ntest\n", encoding="utf-8")
        fingerprints = np.arange(12, dtype=np.float32).reshape(6, 2)
        embeddings = (100 + np.arange(18, dtype=np.float32)).reshape(6, 3)
        np.save(self.source / "fingerprints.npy", fingerprints)
        np.save(self.source / "image_embeddings.npy", embeddings)
        expected = {
            "fingerprint": fingerprints[:2],
            "embedding": embeddings[:2],
            "concat": np.concatenate((embeddings[:2], fingerprints[:2]), axis=1),
        }
        for mode, first_two in expected.items():
            with self.subTest(mode=mode):
                paths = convert_to_defog_pt(
                    self.source, self.output / mode, folds=folds, input_image=mode
                )
                data, _ = torch.load(paths["train"], weights_only=False)
                np.testing.assert_array_equal(data.image.numpy(), first_two)
                self.assertEqual(data.image.dtype, torch.float32)

    def test_default_none_omits_image(self):
        paths = convert_to_defog_pt(
            self.source, self.output, folds=None,
            train_fraction=0.5, valid_fraction=1 / 3, test_fraction=1 / 6,
            seed=7,
        )
        for path in paths.values():
            data, _ = torch.load(path, weights_only=False)
            self.assertNotIn("image", data)


if __name__ == "__main__":
    unittest.main()
