"""Mocked Slurm submission safety; no scheduler RPCs or model inference."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('pilot_submission', ROOT / 'scripts/submit_pilot.py')
submission = importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)


class PilotSubmissionSafety(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'configs').mkdir()
        (self.root / 'configs/local.yaml').write_text('account: 123456\n')
        self.config = dict(active_phase=2, split='dev', stage='smoke',
                           gpu_walltime_hours=.5, phase2_gpu_hours_cap=1.5)
        self.write_config()
        self.jobs = self.root / 'manifests/jobs'
        self.attempts = self.root / 'manifests/submission_attempts'
        self.actual_calls = []
        self.response = subprocess.CompletedProcess([], 0, '12345\n', '')
        self.error = None
        self.before_rpc = None

    def write_config(self):
        (self.root / 'configs/pilot.yaml').write_text(yaml.safe_dump(self.config))

    def fake_run(self, cmd, **kwargs):
        if cmd[0] == 'sbatch' and '--parsable' in cmd:
            self.actual_calls.append(cmd)
            if self.before_rpc:
                self.before_rpc()
            if self.error:
                raise self.error
            return self.response
        return subprocess.CompletedProcess(cmd, 0)

    def call_main(self, submit=True):
        with mock.patch.object(submission, 'ROOT', self.root), \
             mock.patch.object(submission, 'source_digest', return_value='synthetic-source'), \
             mock.patch.object(submission.subprocess, 'run', side_effect=self.fake_run), \
             mock.patch.object(submission.subprocess, 'check_output', return_value=''), \
             mock.patch.dict(submission.os.environ, {'USER': 'synthetic-user'}), \
             contextlib.redirect_stdout(io.StringIO()):
            submission.main(['--config', 'configs/pilot.yaml'] + (['--submit'] if submit else []))

    def saved_attempts(self):
        return [json.loads(path.read_text()) for path in self.attempts.glob('*.json')]

    def put_attempt(self, **changes):
        value = dict(attempt_id='prior', status='submission_in_progress', resolution=None,
                     job_id=None, submission_key='previous-source-config', config='configs/old.yaml',
                     reserved_gpu_hours=.5)
        value.update(changes)
        self.attempts.mkdir(parents=True, exist_ok=True)
        (self.attempts / 'prior.json').write_text(json.dumps(value))
        return value

    def test_valid_id_is_journaled_before_rpc_and_resolved_once(self):
        self.response = subprocess.CompletedProcess([], 0, '12345;cluster-a\n', 'warning only\n')
        def check_before_rpc():
            attempts = self.saved_attempts()
            self.assertEqual(len(attempts), 1)
            self.assertEqual(attempts[0]['status'], 'submission_in_progress')
            self.assertEqual(attempts[0]['reserved_gpu_hours'], .5)
            self.assertEqual(list(self.jobs.glob('*.json')), [])
        self.before_rpc = check_before_rpc
        self.call_main()
        attempt, = self.saved_attempts()
        job = json.loads((self.jobs / '12345.json').read_text())
        self.assertEqual(attempt['status'], 'resolved')
        self.assertEqual(attempt['resolution'], 'accepted')
        self.assertEqual(attempt['job_id'], '12345')
        self.assertEqual(job['attempt_id'], attempt['attempt_id'])
        self.assertEqual(attempt['stderr'], 'warning only\n')
        self.assertEqual(submission.attempt_reservations(self.attempts, [job]), 0)
        self.assertEqual(len(self.actual_calls), 1)

    def test_empty_success_is_ambiguous_and_blocks_blind_retry(self):
        self.response = subprocess.CompletedProcess([], 0, '', 'Socket timed out on send/recv operation')
        with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
            self.call_main()
        attempt, = self.saved_attempts()
        self.assertEqual(attempt['status'], 'ambiguous')
        self.assertEqual(attempt['returncode'], 0)
        self.assertEqual(attempt['stdout'], '')
        self.assertIn('timed out', attempt['stderr'])
        self.assertEqual(attempt['reserved_gpu_hours'], .5)
        self.assertFalse((self.jobs / '.json').exists())
        self.assertEqual(list(self.jobs.glob('*.json')), [])
        with self.assertRaisesRegex(ValueError, 'Unresolved Slurm submission'):
            self.call_main()
        self.assertEqual(len(self.actual_calls), 1)

    def test_nonzero_response_with_candidate_id_remains_ambiguous(self):
        self.response = subprocess.CompletedProcess([], 1, '98765\n', 'RPC response error')
        with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
            self.call_main()
        attempt, = self.saved_attempts()
        self.assertEqual(attempt['candidate_job_id'], '98765')
        self.assertEqual(attempt['returncode'], 1)
        self.assertEqual(attempt['status'], 'ambiguous')
        self.assertEqual(list(self.jobs.glob('*.json')), [])

    def test_timeout_preserves_partial_response_and_reservation(self):
        self.error = subprocess.TimeoutExpired('sbatch', 60, output=b'123', stderr=b'timed out')
        with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
            self.call_main()
        attempt, = self.saved_attempts()
        self.assertEqual(attempt['error_type'], 'TimeoutExpired')
        self.assertEqual(attempt['stdout'], '123')
        self.assertEqual(attempt['stderr'], 'timed out')
        self.assertEqual(attempt['reserved_gpu_hours'], .5)
        self.assertEqual(list(self.jobs.glob('*.json')), [])

    def test_pre_rpc_interruption_stays_unresolved_and_blocks_retry(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.call_main()
        attempt, = self.saved_attempts()
        self.assertEqual(attempt['status'], 'submission_in_progress')
        self.error = None
        self.config['versioned_retry'] = 'different-config-still-blocked'
        self.write_config()
        with self.assertRaisesRegex(ValueError, 'Unresolved Slurm submission'):
            self.call_main()
        self.assertEqual(len(self.actual_calls), 1)

    def test_accepted_attempt_reservation_is_not_double_counted(self):
        attempt = self.put_attempt(status='resolved', resolution='accepted', job_id='111')
        self.jobs.mkdir(parents=True)
        (self.jobs / '111.json').write_text(json.dumps(attempt))
        self.config['phase2_gpu_hours_cap'] = 1.
        self.write_config()
        self.call_main()
        self.assertEqual(len(self.actual_calls), 1)
        self.assertTrue((self.jobs / '12345.json').exists())

    def test_no_job_resolution_needs_evidence_and_retains_budget(self):
        self.put_attempt(status='resolved', resolution='not_accepted')
        with self.assertRaisesRegex(ValueError, 'evidenced resolution'):
            self.call_main()
        self.put_attempt(status='resolved', resolution='not_accepted',
                         reconciliation_evidence='Explicit scheduler reconciliation fixture; no job accepted.')
        self.config['phase2_gpu_hours_cap'] = .75
        self.write_config()
        with self.assertRaisesRegex(ValueError, 'reservation exceeds'):
            self.call_main()
        self.assertEqual(self.actual_calls, [])

    def test_accepted_resolution_requires_matching_numeric_manifest(self):
        attempt = self.put_attempt(status='resolved', resolution='accepted', job_id='111')
        with self.assertRaisesRegex(ValueError, 'matching numeric job manifest'):
            self.call_main()
        self.jobs.mkdir(parents=True, exist_ok=True)
        (self.jobs / '111.json').write_text(json.dumps(dict(attempt, reserved_gpu_hours=.1)))
        with self.assertRaisesRegex(ValueError, 'matching numeric job manifest'):
            self.call_main()
        self.assertEqual(self.actual_calls, [])

    def test_job_id_parser_rejects_empty_noisy_nonallocation_or_unicode_ids(self):
        for value in ['', ' ', '0', 'Submitted batch job 123', '123\n456', '123_4',
                      '123;cluster\nwarning', '１２３', None, '123;']:
            with self.subTest(value=value):
                self.assertIsNone(submission.parse_job_id(value))
        self.assertEqual(submission.parse_job_id('123\n'), '123')
        self.assertEqual(submission.parse_job_id('123;cluster.name-1\n'), '123')

    def test_dry_run_does_not_create_a_submission_attempt(self):
        self.call_main(submit=False)
        self.assertEqual(self.actual_calls, [])
        self.assertEqual(self.saved_attempts(), [])
        self.assertEqual(list(self.jobs.glob('*.json')), [])


if __name__ == '__main__':
    unittest.main()
