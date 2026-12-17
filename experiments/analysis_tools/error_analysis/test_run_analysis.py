"""Check offline orchestration, partition defaults, and acoustic-scope boundaries."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_analysis


class RunAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repository = self.root / 'repository'
        (self.repository / 'results/unified').mkdir(parents=True)
        (self.repository / 'analysis-input').mkdir()
        helper = self.repository / 'irene-scripts/evaluation_partition.py'
        helper.parent.mkdir()
        helper.write_text('# stdlib helper fixture\n')
        self.package = self.root / 'package'
        for relative in [*run_analysis.BEHAVIOR, *run_analysis.ACOUSTIC_CORE,
                         *run_analysis.EXPLORATORY, 'prepare_support.py', 'run_analysis.py']:
            path = self.package / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# module fixture\n')
        (self.package / 'source-provenance.json').write_text('{}\n')
        self.workspace = self.root / 'output'
        self.calls = []

    def invoke(self, *arguments):
        def fake_run(command, **kwargs):
            self.calls.append(command)
            if Path(command[1]).name == 'build_harmonized.py':
                data = self.workspace / 'data'
                (data / 'metadata.jsonl').write_text('')
                partition = command[command.index('--partition') + 1]
                (data / 'analysis-partition.json').write_text(json.dumps({'partition': partition}))

        argv = ['run_analysis.py', '--repository', str(self.repository),
                '--workspace', str(self.workspace), *arguments]
        with patch.object(run_analysis, 'HERE', self.package), \
                patch.object(sys, 'argv', argv), \
                patch.object(run_analysis.subprocess, 'run', side_effect=fake_run), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            run_analysis.main()

    def test_behavior_needs_no_acoustic_cache_and_defaults_to_perceived(self):
        self.invoke('--scope', 'behavior')
        self.assertEqual([Path(call[1]).name for call in self.calls], [
            'build_harmonized.py', 'prepare_support.py', 'analyze_behavior.py', 'compute_f1.py'])
        for call in self.calls[:2]:
            self.assertEqual(call[call.index('--partition') + 1], 'perceived')
        manifest = json.loads((self.workspace / 'run-manifest.json').read_text())
        self.assertEqual(manifest['partition'], 'perceived')
        self.assertEqual(manifest['arguments']['scope'], 'behavior')
        self.assertIsNone(manifest['acoustic_features_sha256'])
        self.assertFalse((self.workspace / 'acoustic-discovery').exists())
        self.assertTrue(manifest['partition_helper_sha256'])

    def test_behavior_can_reproduce_historical_membership(self):
        self.invoke('--scope', 'behavior', '--partition', 'historical')
        for call in self.calls[:2]:
            self.assertEqual(call[call.index('--partition') + 1], 'historical')

    def test_acoustic_scopes_reject_perceived_before_creating_outputs(self):
        for scope in ('blog', 'exploratory'):
            with self.subTest(scope=scope), self.assertRaises(SystemExit):
                self.invoke('--scope', scope, '--partition', 'perceived')
            self.assertFalse(self.workspace.exists())
        self.assertEqual(self.calls, [])

    def test_acoustic_scopes_still_require_cache(self):
        for scope in ('blog', 'exploratory'):
            with self.subTest(scope=scope), self.assertRaises(SystemExit):
                self.invoke('--scope', scope)
            self.assertFalse(self.workspace.exists())

    def test_blog_defaults_to_historical_and_still_runs_acoustic_analysis(self):
        cache = self.root / 'acoustic_features.jsonl'
        cache.write_text('')
        self.invoke('--acoustic-features', str(cache))
        manifest = json.loads((self.workspace / 'run-manifest.json').read_text())
        self.assertEqual(manifest['partition'], 'historical')
        self.assertEqual(Path(self.calls[-1][1]).name, 'rising_statements.py')
        self.assertTrue((self.workspace / 'acoustic-discovery/acoustic_features.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
