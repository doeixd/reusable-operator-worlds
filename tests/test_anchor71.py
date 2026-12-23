import unittest

import numpy as np


from row.experiments.anchor71 import base, data, groups, measure, panel
from row.experiments.score_anchor71 import check


class Anchor71(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib, cls.x, cls.y, cls.teacher, cls.exclude = data()

    def test_grouping(self):
        self.assertEqual(sorted(len(g) for g in groups(self.x, self.y)), [5, 7, 9, 9, 14, 16])
        with self.assertRaises(ValueError):
            groups(self.x, self.y*0)

    def test_exclusion(self):
        keys = [key for key, _, _ in panel(self.teacher, self.exclude)]
        self.assertEqual(len(set(keys)-self.exclude), 24)
        self.assertEqual(sorted(map(len, keys)), [3]*12 + [4]*12)

    def test_prefix_and_scorer(self):
        x = np.random.default_rng(41).normal(size=(264, 16))
        for path in ([4], [0, 2, 8, 1]):
            y = base.execute(self.lib, path, x).astype(float)
            row = measure(self.lib, x, y)
            self.assertEqual(row["routes"][-1], path)
            check(self.lib, x, y, row)
            y[2:] *= -1
            self.assertEqual(measure(self.lib, x, y)["routes"][:2], row["routes"][:2])
            y[2:] *= -1
            row["routes"][0] = [11]
            with self.assertRaisesRegex(ValueError, "selection"):
                check(self.lib, x, y, row)
