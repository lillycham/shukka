"""Fault checks for the cleanup bracket. No provider calls leave this process."""

import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from shukka import runner, state
from shukka.provider import Instance, Offer, ProviderError
from shukka.transport import TransportError


class CleanupGuarantees(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {"SHUKKA_STATE_DIR": self.tmp.name, "SHUKKA_POLL_S": "0"})
        env.start()
        self.addCleanup(env.stop)
        quiet = contextlib.redirect_stderr(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        self.provider = Mock(name="provider")
        self.provider.name = "mock"
        self.provider.paid = False
        self.provider.get.return_value = None
        self.provider.search.return_value = [
            Offer("first", "GPU", 1, 24, 0.2, 1, {}),
            Offer("second", "GPU", 1, 24, 0.3, 1, {}),
        ]
        self.transport = Mock(work="/remote")
        self.spec = runner.RunSpec("github:example/job", out_dir=Path(self.tmp.name) / "out")
        provider_patch = patch.object(runner, "make_provider", return_value=self.provider)
        provider_patch.start()
        self.addCleanup(provider_patch.stop)

    def completed_workload(self, spec, provider, deployment, plan, run, offers):
        self.last_run = run
        run.instance_id = "rented"
        run.set(state.COLLECTING, workload_exit=0)
        return 0, self.transport

    def test_collection_failures_cannot_skip_destroy_or_return_success(self):
        errors = [TransportError("disconnect"), subprocess.TimeoutExpired("tar", 1),
                  OSError("disk full"), RuntimeError("unexpected download bug")]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                self.transport.download_dir.side_effect = error
                self.provider.destroy.reset_mock()
                with patch.object(runner, "_provision_and_run", side_effect=self.completed_workload):
                    rc = runner.run(self.spec)
                self.assertEqual(rc, runner.EXIT_INFRA)
                self.provider.destroy.assert_called_once_with("rented")
                run = state.load(self.last_run.run_id)
                self.assertEqual(run.phase, state.DESTROYED)
                self.assertIn("artifacts:", run.error)

    def test_heartbeat_stop_failure_cannot_skip_destroy(self):
        run = state.Run("heartbeat", "mock", ".", phase=state.RUNNING, instance_id="rented")
        run._heartbeat = Mock()
        run._heartbeat.stop.side_effect = RuntimeError("heartbeat bug")
        self.assertEqual(runner._finish_run(self.spec, run, self.provider, None, 0), 0)
        self.provider.destroy.assert_called_once_with("rented")

    def test_missing_watchdog_blocks_preparation_and_destroys(self):
        self.spec.heartbeat_timeout = 0
        self.provider.create.return_value = "rented"
        self.provider.get.side_effect = [Instance("rented", "running", ssh_host="host", ssh_port=22), None]
        self.transport.wait_watchdog.side_effect = TransportError("watchdog did not start")
        with (
            patch.object(runner, "make_transport", return_value=self.transport),
            patch("shukka.deploy.NixDeployment.prepare") as prepare,
        ):
            self.assertEqual(runner.run(self.spec), runner.EXIT_INFRA)
        prepare.assert_not_called()
        self.provider.destroy.assert_called_once_with("rented")

    def test_paid_fallback_requires_approval_for_each_offer(self):
        self.provider.paid = True
        offers = self.provider.search.return_value
        run = state.Run("confirmation", "mock", ".")
        first_boot_failure = runner.BootFailed("host failed")
        with (
            patch.object(runner, "confirm", side_effect=[True, False]) as confirm,
            patch.object(runner, "_boot", side_effect=first_boot_failure) as boot,
            patch.object(runner, "destroy_run", return_value=True),
            self.assertRaises(runner.NotConfirmed),
        ):
            runner._boot_first(self.spec, self.provider, Mock(), run, offers)
        self.assertEqual(confirm.call_count, 2)
        self.assertEqual(confirm.call_args.args[0].id, "second")
        boot.assert_called_once()

    def test_state_write_errors_cannot_skip_destroy(self):
        original_save = state.Run.save

        def save_until_rented(run):
            if run.instance_id is not None:
                raise error
            original_save(run)

        self.provider.create.return_value = "rented"
        for error in (OSError("disk full"), TypeError("invalid state data")):
            with self.subTest(error=type(error).__name__):
                self.provider.destroy.reset_mock()
                with patch.object(state.Run, "save", save_until_rented):
                    self.assertEqual(runner.run(self.spec), runner.EXIT_INFRA)
                self.provider.destroy.assert_called_once_with("rented")

    def test_uncertain_create_blocks_fallback_when_lookup_fails_or_is_empty(self):
        for listing_error in (ProviderError("API unavailable"), None):
            with self.subTest(listing_error=listing_error):
                self.provider.create.reset_mock()
                self.provider.create.side_effect = ProviderError("response lost")
                self.provider.list.side_effect = listing_error
                self.provider.list.return_value = []
                self.assertEqual(runner.run(self.spec), runner.EXIT_INFRA)
                self.provider.create.assert_called_once()
                run = state.all_runs()[-1]
                self.assertEqual(run.phase, state.DESTROY_FAILED)
                self.assertIsNone(run.instance_id)

    def test_later_cleanup_recovers_an_uncertain_create_by_label(self):
        run = state.Run("uncertain", "mock", ".", phase=state.CREATING, pid=999999)
        run.save()
        self.provider.list.return_value = []
        self.assertFalse(runner.destroy_run(run, self.provider))
        self.provider.list.return_value = [Instance("late", "running", label=state.label_for(run.run_id))]
        self.assertTrue(runner.destroy_run(run, self.provider))
        self.provider.destroy.assert_called_once_with("late")
        self.assertEqual(state.load(run.run_id).phase, state.DESTROYED)

    def test_destroy_needs_a_successful_absence_check(self):
        run = state.Run("verify", "mock", ".", phase=state.RUNNING, instance_id="rented")
        self.provider.get.side_effect = ProviderError("API unavailable")
        self.assertFalse(runner.destroy_run(run, self.provider, verify_s=0))
        self.assertEqual(state.load(run.run_id).phase, state.DESTROY_FAILED)

    def test_destroy_retries_a_transient_verification_error(self):
        run = state.Run("verify-retry", "mock", ".", phase=state.RUNNING, instance_id="rented")
        self.provider.get.side_effect = [ProviderError("API unavailable"), None]
        self.assertTrue(runner.destroy_run(run, self.provider))
        self.assertEqual(self.provider.get.call_count, 2)

    def test_orphan_sweep_checks_that_the_instance_is_gone(self):
        self.provider.list.return_value = [Instance("orphan", "running", label="shukka-orphan")]
        self.provider.get.side_effect = [Instance("orphan", "running"), None]
        self.assertEqual(runner.cleanup([], force=False, orphans=True, sweep_provider="mock"), 0)
        self.assertEqual(self.provider.get.call_count, 2)
        self.assertEqual(state.load("orphan").phase, state.DESTROYED)

    def test_orphan_labels_cannot_write_state_outside_the_runs_directory(self):
        self.provider.list.return_value = [Instance("hostile", "running", label="shukka-../../escape")]
        self.assertEqual(runner.cleanup([], force=False, orphans=True, sweep_provider="mock"), 0)
        self.provider.destroy.assert_not_called()
        self.assertEqual(state.all_runs(), [])
        self.assertFalse((Path(self.tmp.name) / "escape.json").exists())
