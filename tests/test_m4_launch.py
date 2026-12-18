import unittest
from datetime import datetime
from unittest.mock import patch

from tools import launch_m4 as launch


class LaunchTest(unittest.TestCase):
    def setUp(self):
        for name in ('verify_checkout', 'status'):
            self.enterContext(patch.object(launch, name))
        self.enterContext(patch.object(launch.psutil, 'process_iter', return_value=[]))
        self.enterContext(patch.object(launch.psutil, 'virtual_memory')).return_value.available = 7 * 2**30
        self.enterContext(patch.object(launch.Path, 'exists', return_value=False))
        self.enterContext(patch.object(launch.Path, 'glob', return_value=[]))
        self.run_cmd = self.enterContext(patch.object(launch.subprocess, 'run'))

    def fake(self, cmd):
        return launch.subprocess.CompletedProcess(cmd, 3 if '--stop-after' in cmd else 0)

    def test_sequence(self):
        self.run_cmd.side_effect = self.fake
        launch.launch('test', datetime.now())
        commands = [call.args[0][2:] for call in self.run_cmd.call_args_list]
        self.assertEqual(commands[4:9], [launch.RUN + ['--dry-run', '--stop-after', '1'],
                                         launch.RUN + ['--dry-run'], launch.RUN + ['--anchor-only'],
                                         launch.RUN + ['--jobs', '3'],
                                         ['-m', 'row.experiments.score_m4_sealed_motif_cycle']])
        self.assertEqual(commands[1:4], commands[9:])

    def test_anchor_failure_stops(self):
        def fail_anchor(cmd):
            return launch.subprocess.CompletedProcess(cmd, 1) if '--anchor-only' in cmd else self.fake(cmd)
        self.run_cmd.side_effect = fail_anchor
        with self.assertRaisesRegex(RuntimeError, 'anchor'):
            launch.launch('test', datetime.now())
        self.assertEqual(self.run_cmd.call_args.args[0][-1], '--anchor-only')

    def test_pause_never_scores(self):
        def pause(cmd):
            return launch.subprocess.CompletedProcess(cmd, 4) if '--jobs' in cmd else self.fake(cmd)
        self.run_cmd.side_effect = pause
        with self.assertRaises(SystemExit) as end:
            launch.launch('test', datetime.now())
        self.assertEqual(end.exception.code, 4)
        launch.status.assert_called_with('paused', resume_stage='sealed')
        self.assertIn('--jobs', self.run_cmd.call_args.args[0])
