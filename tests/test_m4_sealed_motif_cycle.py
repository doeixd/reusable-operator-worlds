import copy
import json
import tempfile
import unittest
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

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
            branch['deep_routes'] = dict.fromkeys(branch['deep'])
        w, s = key[1:].split('_s')
        rec.update(world=int(w), stream=int(s), scale=1, prequential=0., deep_ids=list(branch['deep']))
        cells[key] = rec
    anchor = {'record': {'x': 1}, 'seconds': 123.0}
    cells[m.key_of(*m.ANCHOR)] = anchor
    protocol = {'id': 'm4-sealed-motif-cycle-v2', 'plan': m.PLAN.name,
                'worlds': list(m.WORLDS), 'streams': list(m.STREAMS), 'anchor': list(m.ANCHOR),
                'solved': m.SOLVED, 'formed': m.FORMED,
                'need_streams': [m.NEED_FORMED, m.NEED_INC, m.NEED_SOLVE, m.HARM_MAX],
                'failures_to_stop': m.FAILURES_TO_STOP, 'scale': 1}
    summary = m.summarize(cells, anchor)
    stops = m.stop_reasons(summary['per_stream'].values())
    return ({'complete': not stops, 'early_stop': stops, 'cells': cells, 'protocol': protocol,
             'protocol_sha256': m.fingerprint(protocol), 'summary': summary},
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
    def test_inclusive_gain_on_integer_boundary(self):
        report, dev = synthetic_report(0, 'effect_sizing')
        first = m.sealed_keys()[0]
        branches = report['cells'][first]['branches']
        for inc in (17, 18):
            for b, n in [('FCYC', 41), ('INC', inc)]:
                branches[b]['deep'] = {f't{j}': .05 if j < n else .20 for j in range(48)}
            report['summary'] = m.summarize(report['cells'], dev['cells'][sc.ANCHOR_KEY])
            result = sc.score(report, dev)
            self.assertTrue(result['agrees_with_runner'])
            self.assertEqual(result['per_stream'][first]['paired_gain'], inc == 17)
            self.assertEqual(result['formed_solved_and_gained'], 30 if inc == 17 else 29)

    def test_refuses_superseded_grid(self):
        report, dev = synthetic_report(0, 'effect_sizing')
        report['protocol'].update(worlds=list(range(1130, 1140)), streams=[0, 1, 2])
        report['protocol_sha256'] = m.fingerprint(report['protocol'])
        with self.assertRaisesRegex(ValueError, 'registered'):
            sc.score(report, dev)

    def test_refuses_mispaired_or_misidentified_cells_and_counts(self):
        report, dev = synthetic_report(0, 'effect_sizing')
        report['summary']['counts']['formed'] = 0
        self.assertFalse(sc.score(report, dev)['agrees_with_runner'])
        cell = report['cells'][m.sealed_keys()[0]]
        cell['scale'] = 16
        with self.assertRaisesRegex(ValueError, 'identity'):
            sc.score(report, dev)
        cell['scale'] = 1
        deep = cell['branches']['INC']['deep']
        deep['other'] = deep.pop('t0')
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            sc.score(report, dev)

    def test_refuses_omitted_stops_even_when_complete(self):
        report, dev = synthetic_report(0, 'null_incumbent_also')
        report.update(complete=True, early_stop=[])
        with self.assertRaisesRegex(ValueError, 'early-stop'):
            sc.score(report, dev)

    def test_archive_binds_records(self):
        report, dev = synthetic_report(0, 'effect_sizing')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m.atomic_json(root / 'manifest.json', {k: report[k] for k in ('protocol', 'protocol_sha256')})
            m.atomic_json(root / 'exit.json', {'exit_code': 0, 'complete': True, 'early_stop': []})
            for k, rec in report['cells'].items():
                m.atomic_json(root / 'cells' / f'{k}.json',
                              {'complete': True, 'stamp': {'protocol_sha256': report['protocol_sha256']},
                               'record': rec, 'record_sha256': m.fingerprint(rec)})
            sc.check_archive(report, root)
            report['cells'][sc.ANCHOR_KEY]['seconds'] += 1
            with self.assertRaisesRegex(ValueError, 'durable cell'):
                sc.check_archive(report, root)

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
        report['protocol_sha256'] = m.fingerprint(report['protocol'])
        with self.assertRaises(ValueError):
            sc.score(report, dev)
        report, dev = synthetic_report(0, 'effect_sizing')
        report['early_stop'] = ['anchor']
        report['complete'] = False
        with self.assertRaises(ValueError):
            sc.score(report, dev)


class RestartTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / 'report.json'
        self.enterContext(patch.object(m, 'ProcessPoolExecutor', ThreadPoolExecutor))
        self.enterContext(patch.object(m, 'MIN_FREE_GIB', 0))
        self.worker = self.enterContext(patch.object(m.m3, 'run_cell'))
        self.anchor = json.loads(m.DEV_REPORT.read_text())['cells'][sc.ANCHOR_KEY]

    def test_anchor_only_fresh_cached_and_failed(self):
        self.worker.return_value = self.anchor
        for _ in range(2):
            m.run([m.ANCHOR], self.root, self.out, anchor_record=self.anchor, anchor_only=True)
        self.worker.assert_called_once_with(*m.ANCHOR, str(self.root), 1)
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, 'UNINTERPRETABLE'):
            m.run([m.ANCHOR], self.root, self.out, anchor_record={}, anchor_only=True)
        self.worker.assert_called_once()

    def test_registered_dry_restart_with_saved_development_cells(self):
        self.worker.side_effect = lambda w, s, root, scale: json.loads(m.DRY_REFERENCE_FILES[s].read_text())['record']
        args = ([(99, 0), (99, 1)], self.root, self.out)
        with self.assertRaises(SystemExit) as stop:
            m.run(*args, jobs=1, scale=16, worlds=(99,), stop_after=1)
        self.assertEqual(stop.exception.code, 3)
        path = self.root / 'cells' / 'w99_s0.json'
        first = path.read_bytes()
        m.run(*args, scale=16, worlds=(99,))
        self.assertEqual(first, path.read_bytes())
        self.assertEqual(self.worker.call_count, 2)
        m.require_dry_restart(self.root)
        path.write_bytes(first + b' ')
        with self.assertRaisesRegex(ValueError, 'restart evidence'):
            m.require_dry_restart(self.root)

    def test_nightly_pause_drains_and_resumes_without_a_verdict(self):
        self.worker.side_effect = lambda w, s, root, scale: json.loads(m.DRY_REFERENCE_FILES[s].read_text())['record']
        args = ([(99, 0), (99, 1)], self.root, self.out)
        with patch.object(m, 'datetime') as clock:
            clock.now.side_effect = [datetime(2026, 12, 19, 4), datetime(2026, 12, 19, 5)]
            with self.assertRaises(SystemExit) as stop:
                m.run(*args, jobs=1, scale=16, worlds=(99,), submit_until=datetime(2026, 12, 19, 5))
        self.assertEqual(stop.exception.code, 4)
        self.assertEqual(self.worker.call_count, 1)
        self.assertFalse(self.out.exists())
        self.assertFalse((self.root / 'exit.json').exists())
        self.assertEqual(json.loads((self.root / 'status.json').read_text())['state'], 'paused')
        cell = self.root / 'cells' / 'w99_s0.json'
        first = cell.read_bytes()
        m.run(*args, scale=16, worlds=(99,))
        self.assertEqual(self.worker.call_count, 2)
        self.assertEqual(first, cell.read_bytes())
        self.assertTrue(json.loads(self.out.read_text())['complete'])

    def test_late_anchor_does_not_dispatch(self):
        with self.assertRaises(SystemExit) as stop:
            m.run([m.ANCHOR], self.root, self.out, anchor_record=self.anchor,
                  anchor_only=True, submit_until=datetime.min)
        self.assertEqual(stop.exception.code, 4)
        self.worker.assert_not_called()

    def test_simultaneous_stops_prevent_new_work_on_resume(self):
        # Development identifiers only. Stub M3 construction validation for synthetic failures.
        self.enterContext(patch.object(m.m3, 'validate'))

        def fake(w, s, root, scale):
            rec = copy.deepcopy(self.anchor)
            if (w, s) != m.ANCHOR:
                rec.update(world=w, stream=s)
                for b in ('CYC', 'FCYC'):
                    for group in ('shallow', 'deep'):
                        rec['branches'][b][group] = dict.fromkeys(rec['branches'][b][group], 1.)
            return rec

        self.worker.side_effect = fake
        worlds = (84, 85, 86, 88, 89)
        for _ in range(2):
            m.run(m.cells(worlds), self.root, self.out, jobs=1, worlds=worlds, anchor_record=self.anchor)
            self.assertEqual(json.loads(self.out.read_text())['early_stop'], ['formation', 'primary'])
            self.assertEqual(self.worker.call_count, 4)


class ProtocolTest(unittest.TestCase):
    def test_sealed_band_and_m3_construction(self):
        self.assertEqual(m.cells(), [(87, 0)] + [(w, 0) for w in range(1130, 1160)])
        self.assertEqual(m.protocol()['streams'], [0])
        self.assertEqual(m.protocol(m.DRY_ROOT, 16, (99,))['streams'], [0, 1])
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
