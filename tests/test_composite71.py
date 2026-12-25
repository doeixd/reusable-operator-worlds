import unittest
import numpy as np
from row.experiments.composite71 import passing, rank, nmse


class CompositeTest(unittest.TestCase):
    def test_partial_bound(self):
        x = np.random.default_rng(1).normal(size=(256, 16))
        lib = [lambda x: x, lambda x: -x, lambda x: x * 1.5]
        hits, n = passing(lib, [(0,), (1,), (2,)], x, x)
        self.assertEqual(hits, [(0,)])
        self.assertEqual(n, 2)
        self.assertGreater(nmse(lib[2](x), x), .2)
        with self.assertRaises(ValueError):
            passing(lib, [(0,)], x, x*0)

    def test_rank(self):
        z = np.random.default_rng(2).normal(size=(4, 128, 16))
        self.assertEqual(rank(z, z[2])[0], 2)
        self.assertEqual(rank(z[::-1], z[2])[0], 1)
