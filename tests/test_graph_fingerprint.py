"""Invariant and complete-vocabulary checks for the fixed graph fingerprint."""

import unittest

import numpy as np

from graph_fingerprint import (
    GraphFingerprint, VOCABULARIES,
    generate_vocabulary, load_vocabulary,
)


class GraphFingerprintTests(unittest.TestCase):
    def test_vocabulary_is_complete_and_matches_tracked_file(self):
        for nodes, dimension, motifs in ((8, 242, 204), (16, 274, 204), (32, 338, 204), (64, 296, 34)):
            with self.subTest(nodes=nodes):
                expected = generate_vocabulary(nodes)
                self.assertEqual(expected, load_vocabulary(VOCABULARIES[nodes]))
                self.assertEqual(len(expected["motifs"]), motifs)
                self.assertEqual(expected["fingerprint_dim"], dimension)
        self.assertEqual(GraphFingerprint().dimension, 274)

    def test_vertex_permutation_preserves_fingerprint(self):
        adjacency = np.array([
            [0, 1, 1, 0], [1, 0, 1, 0],
            [1, 1, 0, 1], [0, 0, 1, 0],
        ], dtype=bool)
        colors = np.array([0, 1, 2, 3], dtype=np.uint8)
        permutation = np.array([2, 0, 3, 1])
        fingerprint = GraphFingerprint()
        original = fingerprint(adjacency, colors)
        reordered = fingerprint(adjacency[np.ix_(permutation, permutation)], colors[permutation])
        np.testing.assert_array_equal(original, reordered)
        self.assertEqual(original.dtype, np.float32)
        self.assertEqual(original.shape, (274,))

    def test_different_colored_edges_have_distinct_coordinates(self):
        fingerprint = GraphFingerprint()
        edge = np.array([[0, 1], [1, 0]], dtype=bool)
        first = fingerprint(edge, np.array([0, 1]))[:204]
        second = fingerprint(edge, np.array([0, 2]))[:204]
        self.assertEqual(np.count_nonzero(first), 1)
        self.assertEqual(np.count_nonzero(second), 1)
        self.assertFalse(np.array_equal(first, second))

    def test_64_node_vocabulary_is_permutation_invariant(self):
        adjacency = np.zeros((64, 64), dtype=bool)
        for index in range(63):
            adjacency[index, index + 1] = adjacency[index + 1, index] = True
        colors = np.arange(64) % 4
        permutation = np.random.default_rng(4).permutation(64)
        fingerprint = GraphFingerprint(VOCABULARIES[64])
        original = fingerprint(adjacency, colors)
        reordered = fingerprint(adjacency[np.ix_(permutation, permutation)], colors[permutation])
        np.testing.assert_array_equal(original, reordered)
        self.assertEqual(original.shape, (296,))


if __name__ == "__main__":
    unittest.main()
