"""Independent recount of two forked M3 streams and unit checks for audit.py."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median
import hashlib
import json
import unittest
import audit


class AuditChecks(unittest.TestCase):
    def test_diagnostics(self):
        self.assertTrue(audit.consistent([0,1,0], [2,2,2]))
        self.assertFalse(audit.consistent([0,1,0], [2,2,3]))
        p = (0,1,2,3,4,5,0,1,2)
        with self.assertRaisesRegex(ValueError, 'leakage'):
            audit.predict([(p,p)], p, 'motif')
        self.assertIsNone(audit.predict([], p, 'motif'))
        other = (0,1,2,3,4,5,1,2,3)
        self.assertEqual(audit.predict([(other,other)], p, 'motif'), p)
        self.assertIsNone(audit.predict([(other,other)], p, 'motif', True))

    def test_raw_recount(self):
        path = Path('reports/m3_fork_cycle.json')
        report = json.loads(path.read_bytes())
        result = json.loads((Path(__file__).parent/'audit.json').read_bytes())
        inputs = {k.replace('\\','/'): v for k,v in result['inputs'].items()}
        self.assertEqual(hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest(), inputs[path.as_posix()])
        self.assertEqual(audit.digest(Path(audit.__file__)), result['script_sha256'])
        observed = set()
        for key, cell in report['cells'].items():
            plain = cell['branches']['CYC']
            fork = cell['branches']['FCYC']
            if not fork['fork']['forks']:
                self.assertEqual(plain['deep_routes'], fork['deep_routes'])
                continue
            observed.add(key)
            ids = cell['deep_ids']
            self.assertEqual(len(set(ids)), 48)
            self.assertTrue(all(fork['deep'][t] < plain['deep'][t] < .20 for t in ids))
            ratio = {t: fork['deep'][t] / plain['deep'][t] for t in ids}
            groups = {True: [], False: []}
            for t in ids:
                same = plain['deep_routes'][t]['route'] == fork['deep_routes'][t]['route']
                groups[same].append(ratio[t])
            self.assertLess(max(groups[False]), min(groups[True]))
            self.assertEqual(median(ratio.values()), result['paired'][key]['median_paired_ratio'])
            for label, b in [('CYC', plain), ('FCYC', fork)]:
                counts = Counter()
                records = {}
                for p, t in zip(cell['deep_programs'], ids, strict=True):
                    route = b['deep_routes'][t]['route']
                    clashes = [(i,j) for i,j in combinations(range(9),2) if p[i]==p[j] and route[i]!=route[j]]
                    counts['conflict'] += bool(clashes)
                    counts['phase_conflict'] += any((j-i)%3==0 for i,j in clashes)
                    counts['anchor_exact'] += route == [b['mining']['slot_of'][str(v)] for v in p]
                    records.setdefault(tuple(p), tuple(route))
                for field,n in counts.items():
                    self.assertEqual(n, result['streams'][key][label]['summary']['all'][field])
                self.assertEqual(len(records), result['paired'][key]['distinct_programs'])
                exact = 0
                for p, r in records.items():
                    pred = []
                    for i in (0,3,6):
                        votes = Counter(s[j:j+3] for q,s in records.items() if p!=q for j in (0,3,6)
                                        if j!=i and p[i:i+3]==q[j:j+3])
                        self.assertTrue(votes)
                        pred.extend(min(x for x in votes if votes[x] == max(votes.values())))
                    exact += tuple(pred)==r
                self.assertEqual(exact, result['streams'][key][label]['distinct']['all']['other_positions'])
        self.assertEqual(observed, {'w87_s0','w89_s2'})


if __name__ == '__main__':
    unittest.main()
