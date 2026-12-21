import unittest
import numpy as np
import score
import transfer as t


class Checks(unittest.TestCase):
    def test_paths(self):
        t.gates()

    def test_panel(self):
        panel = score.read(t.PANEL)['inputs'][0]
        seen = set(panel['words']+[panel['probe']])
        rows = [dict(pair=i,side=side,program=w) for i,pair in enumerate(t.pairs())
                for side,w in zip(('motif','shift'),pair,strict=True)]
        score.screen(rows,seen)
        with self.assertRaisesRegex(ValueError,'exposure'):
            score.screen(rows,seen|{rows[0]['program']})
        with self.assertRaises(ValueError):
            score.screen(rows[:-1],seen)
        rows[1]['program'] = rows[0]['program'][3:]+rows[0]['program'][:3]
        with self.assertRaises(ValueError):
            score.screen(rows,seen)

    def test_scoring(self):
        b = t.libraries()['whole']
        x = np.random.default_rng(0).normal(size=(128,16))
        q = np.random.default_rng(1).normal(size=(256,16))
        route = [2,0,4]
        y,v = t.execute(b,route,x),t.execute(b,route,q)
        a = t.evaluate(b,route,x,y,q,v)
        a.update(search_s=.1,scoring_s=.1)
        self.assertEqual(a['query_nmse'],0)
        score.check_metrics(a,b,x,y,q,v)
        a['gaussian_nats'] = 0
        with self.assertRaises(AssertionError):
            score.check_metrics(a,b,x,y,q,v)


if __name__ == '__main__':
    unittest.main()
