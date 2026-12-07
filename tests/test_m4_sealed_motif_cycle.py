import copy
import unittest

import numpy as np

from row.experiments import m4_sealed_motif_cycle as m
from row.experiments import score_m4_sealed_motif_cycle as sc


def synthetic_report(seed, scenario):
    recs = m._synthetic(np.random.default_rng(seed), 30, *m.DISCRIMINATION_SCENARIOS[scenario])
    cells = {}
    for (_, rec), key in zip(sorted(recs.items()), m.sealed_keys()):
        for branch in rec['branches'].values():
            branch['deep'] = {f't{j}': v for j, v in branch['deep'].items()}
            branch['shallow'] = {f's{j}': branch['shallow'][0] for j in range(sc.N_SHALLOW)}
        cells[key] = rec
    anchor = {'record': {'x': 1}, 'seconds': 123.0}
    cells[m.key_of(*m.ANCHOR)] = anchor
    protocol = {'worlds': list(m.WORLDS), 'streams': list(m.STREAMS), 'anchor': list(m.ANCHOR),
                'solved': m.SOLVED, 'formed': m.FORMED,
                'need_streams': [m.NEED_FORMED, m.NEED_INC, m.NEED_SOLVE, m.HARM_MAX],
                'failures_to_stop': m.FAILURES_TO_STOP, 'scale': 1}
    summary = m.summarize(cells, anchor)
    return ({'complete': True, 'early_stop': [], 'cells': cells, 'protocol': protocol,
             'protocol_sha256': 'x', 'summary': summary},
            {'cells': {m.key_of(*m.ANCHOR): copy.deepcopy(anchor)}})


class SummaryTest(unittest.TestCase):
    def test_registered_labels(self):
        self.assertEqual(synthetic_report(0, 'effect_sizing')[0]['summary']['label'],
                         'SEALED_REPAIRED_CYCLE_SOLVES')
        self.assertEqual(synthetic_report(0, 'null_incumbent_also')[0]['summary']['label'], 'NO_NECESSITY')
        report, dev = synthetic_report(0, 'effect_sizing')
        anchor = report['cells'][m.key_of(*m.ANCHOR)]
        for key in m.sealed_keys():
            report['cells'][key]['branches']['FCYC']['shallow'] = {f's{j}': 0.5 for j in range(sc.N_SHALLOW)}
        self.assertEqual(m.summarize(report['cells'], {})['label'], 'UNINTERPRETABLE')  # anchor gate first
        self.assertEqual(m.summarize(report['cells'], anchor)['label'], 'FORMATION_BROKEN')

    def test_positive_requires_all_thirty(self):
        report, _ = synthetic_report(0, 'effect_sizing')
        report['cells'].pop(m.sealed_keys()[-1])
        summary = m.summarize(report['cells'], report['cells'][m.key_of(*m.ANCHOR)])
        self.assertEqual(summary['label'], 'PARTIAL')

    def test_anchor_comparison_excludes_only_timing(self):
        old = {'seconds': 1.0, 'wake_seconds': 2.0, 'nested': {'search_seconds': 3.0, 'x': [1, 2]}}
        new = {'seconds': 9.0, 'wake_seconds': 8.0, 'nested': {'search_seconds': 7.0, 'x': [1, 2]}}
        self.assertTrue(m.reproduces(new, old))
        new['nested']['x'][1] = 3
        self.assertFalse(m.reproduces(new, old))

    def test_discrimination_runs_actual_rule(self):
        out = m.discrimination(draws=30)
        self.assertEqual(out['effect_sizing']['SEALED_REPAIRED_CYCLE_SOLVES'], 1.0)
        self.assertGreater(out['null_incumbent_also']['NO_NECESSITY'], 0.5)


class ScorerTest(unittest.TestCase):
    def test_agrees_with_runner_on_every_scenario(self):
        for seed, scenario in enumerate(m.DISCRIMINATION_SCENARIOS):
            report, dev = synthetic_report(seed, scenario)
            self.assertTrue(sc.score(report, dev)['agrees_with_runner'], scenario)

    def test_refuses_incomplete_without_stop(self):
        report, dev = synthetic_report(0, 'effect_sizing')
        report['cells'].pop(m.sealed_keys()[0])
        with self.assertRaises(ValueError):
            sc.score(report, dev)

    def test_primary_futility_stop_cannot_be_positive(self):
        report, dev = synthetic_report(0, 'effect_sizing')
        for key in m.sealed_keys()[:3]:
            report['cells'][key]['branches']['FCYC']['deep'] = {f't{j}': 1.5 for j in range(sc.N_DEEP)}
            report['cells'][key]['branches']['CYC']['deep'] = {f't{j}': 1.5 for j in range(sc.N_DEEP)}
        for key in m.sealed_keys()[10:]:
            report['cells'].pop(key)
        anchor = report['cells'][m.key_of(*m.ANCHOR)]
        report['summary'] = m.summarize(report['cells'], anchor)
        report['early_stop'] = ['primary']
        report['complete'] = False
        result = sc.score(report, dev)
        self.assertEqual(result['label'], 'PARTIAL')
        self.assertTrue(result['agrees_with_runner'])

    def test_formation_and_harm_stops(self):
        for reason in ('formation', 'harm'):
            report, dev = synthetic_report(1, 'effect_sizing')
            affected = 3 if reason == 'formation' else 2
            for key in m.sealed_keys()[:affected]:
                branches = report['cells'][key]['branches']
                if reason == 'formation':
                    branches['FCYC']['shallow'] = {f's{j}': 0.5 for j in range(sc.N_SHALLOW)}
                else:
                    branches['CYC']['deep'] = {f't{j}': 0.05 for j in range(sc.N_DEEP)}
                    branches['FCYC']['deep'] = {f't{j}': 1.5 for j in range(sc.N_DEEP)}
            for key in m.sealed_keys()[10:]:
                report['cells'].pop(key)
            anchor = report['cells'][m.key_of(*m.ANCHOR)]
            report['summary'] = m.summarize(report['cells'], anchor)
            report['early_stop'] = [reason]
            report['complete'] = False
            result = sc.score(report, dev)
            self.assertTrue(result['agrees_with_runner'], reason)
            self.assertEqual(result['label'], 'FORMATION_BROKEN' if reason == 'formation' else 'REPAIR_HARMS')

    def test_refuses_wrong_constants_and_false_anchor_stop(self):
        report, dev = synthetic_report(0, 'effect_sizing')
        report['protocol']['need_streams'] = [27, 28, 28, 2]
        with self.assertRaises(ValueError):
            sc.score(report, dev)
        report, dev = synthetic_report(0, 'effect_sizing')
        report['early_stop'] = ['anchor']
        report['complete'] = False
        with self.assertRaises(ValueError):
            sc.score(report, dev)


class ProtocolTest(unittest.TestCase):
    def test_sealed_band_and_m3_construction(self):
        self.assertEqual(m.WORLDS, tuple(range(1130, 1140)))
        self.assertFalse(set(m.WORLDS) & {87, 88, 89, 99})
        proto = m.protocol()
        self.assertEqual(proto['tier'], 2)
        self.assertFalse(proto['exploratory'])
        self.assertEqual(proto['construction_plan'], 'M3_FORK_CYCLE_PLAN.md')
        self.assertIn('m3', proto['implementation_sha256'])
        self.assertIn('m4', proto['implementation_sha256'])
        for path in m.DRY_REFERENCE_FILES:
            self.assertTrue(path.is_file(), f'tracked dry reference missing: {path}')
            self.assertIn(path.as_posix(), proto['input_sha256'])


if __name__ == '__main__':
    unittest.main()
