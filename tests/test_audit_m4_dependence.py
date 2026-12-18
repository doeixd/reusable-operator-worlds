import math
import unittest

from row.experiments.audit_m4_dependence import confirmation, world_pmf


class DependenceTest(unittest.TestCase):
    def test_moments(self):
        for p in (.8, .95):
            for r in (0, .025, .1, .5, 1):
                pmf = world_pmf(p, r)
                self.assertAlmostEqual(sum(pmf), 1)
                self.assertAlmostEqual(sum(i*x for i, x in enumerate(pmf)), 3*p)
                joint = sum(i*(i-1)*x for i, x in enumerate(pmf))/6
                self.assertAlmostEqual((joint-p*p)/(p*(1-p)), r)

    def test_limits(self):
        for p in (.8, .95):
            tail = sum(math.comb(30, k)*p**k*(1-p)**(30-k) for k in (28, 29, 30))
            self.assertAlmostEqual(confirmation(p, 0, 1), tail)
            self.assertAlmostEqual(confirmation(p, 1, 1), p**10)
            self.assertEqual(confirmation(p, .25, 0), 0)
        self.assertLess(confirmation(.8, 0), .05)
        self.assertGreater(confirmation(.95, 0), .80)
        self.assertGreater(confirmation(.8, .25), .05)
        self.assertLess(confirmation(.95, .25), .80)
