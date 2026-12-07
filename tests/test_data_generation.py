"""Regression checks for image/graph consistency during generation."""

import unittest
from unittest.mock import patch

import numpy as np

from data_generation import (
    adjacency_from_regions,
    color_graph,
    exact_color_graph,
    generate_coloring_sample,
    rasterize_voronoi,
    regions_are_four_connected,
    sample_centroids,
)
from metrics import is_same, is_valid
from utils import get_graph


class RegionConnectivityTests(unittest.TestCase):
    def test_rejects_corner_only_and_missing_regions(self):
        corner_only = np.array([[0, 1], [1, 0]], dtype=np.intp)
        self.assertFalse(regions_are_four_connected(corner_only, 2))
        self.assertFalse(regions_are_four_connected(corner_only, 3))

    def test_accepts_side_connected_regions(self):
        regions = np.array([[0, 0], [1, 1]], dtype=np.intp)
        self.assertTrue(regions_are_four_connected(regions, 2))

    def test_debug_seed_retries_before_building_graph(self):
        seed = np.random.SeedSequence(1234).spawn(1)[0]
        rng = np.random.default_rng(seed)
        rng.integers(64, 65)
        first_draw = rasterize_voronoi(sample_centroids(64, rng), 128)
        self.assertFalse(regions_are_four_connected(first_draw, 64))

        with (
            patch(
                "data_generation.adjacency_from_regions",
                wraps=adjacency_from_regions,
            ) as adjacency,
            patch("data_generation.color_graph", wraps=color_graph) as coloring,
        ):
            sample = generate_coloring_sample(128, 64, 64, 4, seed)

        self.assertEqual(adjacency.call_count, 1)
        self.assertEqual(coloring.call_count, 1)
        self.assertEqual(sample.n_nodes, 64)
        reconstructed = get_graph(sample.image, return_node_pos=False)
        self.assertEqual(len(reconstructed.node_colors), sample.n_nodes)
        self.assertEqual(is_valid((sample.adjacency_matrix, sample.node_colors)), 1)
        self.assertEqual(
            is_same(
                reconstructed,
                (sample.adjacency_matrix, sample.node_colors),
            ),
            1,
        )

    def test_coloring_search_limit_and_hard_dataset_seed(self):
        triangle = np.array(
            [[False, True, True], [True, False, True], [True, True, False]]
        )
        self.assertIsNone(exact_color_graph(triangle, 3, max_search_steps=1))
        self.assertIsNotNone(exact_color_graph(triangle, 3))

        seed = np.random.SeedSequence(1234).spawn(8_142)[8_141]
        sample = generate_coloring_sample(128, 64, 64, 4, seed)
        self.assertEqual(len(get_graph(sample.image, False).node_colors), 64)

    def test_coloring_ties_follow_seed(self):
        complete_four = np.ones((4, 4), dtype=bool)
        np.fill_diagonal(complete_four, False)
        first = color_graph(complete_four, 4, np.random.default_rng(1))
        repeated = color_graph(complete_four, 4, np.random.default_rng(1))
        second = color_graph(complete_four, 4, np.random.default_rng(2))
        np.testing.assert_array_equal(first, repeated)
        self.assertFalse(np.array_equal(first, second))
        self.assertEqual(len(np.unique(first)), 4)


if __name__ == "__main__":
    unittest.main()
