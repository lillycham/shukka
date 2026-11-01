"""End-to-end smoke tests: the full pipeline against the mock provider.

The CLI runs as a subprocess, the 'remote' is local bash in a scratch
directory, and a stub `nix` runs the fixture app. Set SHUKKA_E2E_REAL_NIX=1
to use the real nix on this machine instead of the stub (slow, needs network).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "app"
STUB = ROOT / "tests" / "stub"
REAL_NIX = os.environ.get("SHUKKA_E2E_REAL_NIX") == "1"
CLIENT_NIX = shutil.which("nix")  # looked up before the stub goes on PATH


# Two mock offers match with this, so a run has a next offer to try.
LOOSE = ("--min-reliability", "0.5")

class E2E(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shukka-e2e-"))
        self.state = self.tmp / "state"
        self.env = {
            **os.environ,
            "SHUKKA_STATE_DIR": str(self.state),
            "SHUKKA_POLL_S": "0",
            "PYTHONPATH": str(ROOT),
        }
        if not REAL_NIX:
            self.env["PATH"] = f"{STUB}:{os.environ['PATH']}"
        self.env.pop("SHUKKA_MOCK_FAIL", None)

    def tearDown(self) -> None:
        # Stop any detached 'remote' workloads left by kill tests.
        for pid_file in (self.state / "mock-remote").glob("*/pid"):
            pid = pid_file.read_text().strip()
            subprocess.run(f"pkill -TERM -P {pid}; kill -TERM {pid}", shell=True, capture_output=True)
        subprocess.run(["rm", "-rf", str(self.tmp)])

    # helpers

    def shukka(self, *args: str, extra_env: dict | None = None, timeout: float = 120):
        return subprocess.run([sys.executable, "-m", "shukka", *args], cwd=self.tmp,
                              env={**self.env, **(extra_env or {})}, capture_output=True,
                              text=True, timeout=timeout)

    def popen(self, *args: str) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-m", "shukka", *args], cwd=self.tmp, env=self.env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def run_args(self, *app_args: str, opts: tuple[str, ...] = ()) -> list[str]:
        return ["run", str(FIXTURE), "--provider", "mock", "--gpu", "RTX_4090", "--min-vram", "20",
                "--max-price", "0.5", "--min-reliability", "0.98", *opts, "--", *app_args]

    def runs(self) -> list[dict]:
        return [json.loads(p.read_text()) for p in sorted((self.state / "runs").glob("*.json"))]

    def instances(self) -> dict:
        p = self.state / "mock-account.json"
        return json.loads(p.read_text())["instances"] if p.exists() else {}

    def wait_phase(self, phase: str, timeout: float = 30) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for r in self.runs():
                if r["phase"] == phase:
                    return r
            time.sleep(0.1)
        self.fail(f"no run reached phase {phase}: {self.runs()}")

    def wait_log(self, text: str, timeout: float = 30) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for p in (self.state / "runs").glob("*.log"):
                if text in p.read_text(errors="replace"):
                    return
            time.sleep(0.1)
        self.fail(f"log never contained {text!r}")

    def assert_clean(self) -> None:
        self.assertEqual(self.instances(), {}, "an instance was left running")

    # tests

    def test_success_streams_logs_and_collects_artifacts(self) -> None:
        p = self.shukka(*self.run_args("hello", "world with spaces"), timeout=600 if REAL_NIX else 120)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("hello from the workload: hello world with spaces", p.stdout)
        [r] = self.runs()
        self.assertEqual(r["phase"], "destroyed")
        self.assertEqual(r["workload_exit"], 0)
        self.assertEqual(r["offer"]["id"], "101")  # 104 is cheaper but below reliability
        out = Path(r["artifacts_dir"])
        self.assertEqual((out / "result.txt").read_text().strip(), "args: hello world with spaces")
        self.assertTrue((out / "sub" / "nested.txt").exists())
        log = (self.state / "runs" / f"{r['run_id']}.log").read_text()
        self.assertIn("workload done", log)
        self.assert_clean()

    def test_dry_run_rents_nothing(self) -> None:
        p = self.shukka(*self.run_args(opts=("--dry-run",)))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("dry run", p.stderr)
        self.assertIn("offer 101", p.stderr)
        self.assertEqual(self.instances(), {})
        self.assertEqual(self.runs()[0]["phase"], "dry_run")

    def oci_args(self, *app_args: str, opts: tuple[str, ...] = ()) -> list[str]:
        return ["run", "ghcr.io/example/train:v1", "--deploy", "oci", "--provider", "mock",
                "--max-price", "0.5", *opts, "--", *app_args]

    def test_oci_runs_entrypoint_without_nix(self) -> None:
        # No stub and no real nix: command mode must not need Nix at all.
        self.env["PATH"] = ":".join(d for d in os.environ["PATH"].split(":")
                                    if not (Path(d) / "nix").exists())
        p = self.shukka(*self.oci_args("hello", "oci", opts=("--entrypoint", f"bash {FIXTURE}/run.sh")))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("hello from the workload: hello oci", p.stdout)
        self.assertNotIn("Nix", p.stdout)
        [r] = self.runs()
        self.assertEqual((r["phase"], r["workload_exit"]), ("destroyed", 0))
        self.assertEqual((Path(r["artifacts_dir"]) / "result.txt").read_text().strip(), "args: hello oci")
        self.assert_clean()

    def test_oci_dry_run_boots_the_image(self) -> None:
        p = self.shukka(*self.oci_args(opts=("--entrypoint", "/bin/train --fast", "--dry-run")))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("would create: image=ghcr.io/example/train:v1", p.stderr)
        self.assertIn("oci: run /bin/train --fast", p.stderr)

    def test_oci_without_entrypoint_rents_nothing(self) -> None:
        p = self.shukka(*self.oci_args())
        self.assertEqual(p.returncode, 1)
        self.assertIn("needs --entrypoint", p.stderr)
        self.assertEqual(self.instances(), {})

    def job_flake(self, job_nix: str) -> Path:
        d = self.tmp / "jobflake"
        d.mkdir(exist_ok=True)
        (d / "flake.nix").write_text("{ outputs = _: { shukkaJobs = " + job_nix + "; }; }\n")
        shutil.copy(FIXTURE / "run.sh", d / "run.sh")
        return d

    def policy(self, d: dict) -> None:
        f = self.tmp / "policy.json"
        f.write_text(json.dumps(d))
        self.env["SHUKKA_POLICY"] = str(f)

    @unittest.skipUnless(CLIENT_NIX and not REAL_NIX, "needs a real client nix; the job flake has no real app")
    def test_job_from_flake_output_meets_policy(self) -> None:
        self.env["SHUKKA_CLIENT_NIX"] = CLIENT_NIX
        d = self.job_flake('{ train = { app = "train"; args = [ "from-job" ]; '
                           'gpu = { minVram = 20; models = [ "RTX_4090" "RTX_3090" ]; }; maxDuration = "10m"; }; }')
        # Policy: RTX_4090 only and reliable hosts. The job allows the cheaper
        # 3090 (offer 102), but the meet must not.
        self.policy({"maxPrice": 0.5, "minReliability": 0.98, "providers": ["mock"],
                     "gpu": {"models": ["RTX_4090"]}})
        p = self.shukka("run", "--job", f"{d}#train", "--", "extra")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("job train: nix", p.stderr)
        [r] = self.runs()
        self.assertEqual(r["offer"]["id"], "101")
        self.assertEqual((Path(r["artifacts_dir"]) / "result.txt").read_text().strip(),
                         "args: from-job extra")
        self.assert_clean()

    @unittest.skipUnless(CLIENT_NIX and not REAL_NIX, "needs a real client nix; the job flake has no real app")
    def test_job_and_policy_with_nothing_in_common_rent_nothing(self) -> None:
        self.env["SHUKKA_CLIENT_NIX"] = CLIENT_NIX
        d = self.job_flake('{ big = { app = "train"; gpu.models = [ "A100_SXM4" ]; }; }')
        self.policy({"maxPrice": 0.5, "providers": ["mock"], "gpu": {"models": ["RTX_3090"]}})
        p = self.shukka("run", "--job", f"{d}#big")
        self.assertEqual(p.returncode, 2)
        self.assertIn("no common gpu models", p.stderr)
        self.assertEqual(self.runs(), [])
        self.assertEqual(self.instances(), {})

    def test_no_matching_offer(self) -> None:
        p = self.shukka("run", str(FIXTURE), "--provider", "mock", "--max-price", "0.01")
        self.assertEqual(p.returncode, 2)
        self.assertEqual(self.runs()[0]["phase"], "aborted")

    def test_failed_workload_propagates_exit_and_destroys(self) -> None:
        p = self.shukka(*self.run_args("fail"))
        self.assertEqual(p.returncode, 7, p.stderr)
        [r] = self.runs()
        self.assertEqual((r["phase"], r["workload_exit"]), ("destroyed", 7))
        self.assertTrue((Path(r["artifacts_dir"]) / "result.txt").exists())
        self.assert_clean()

    @unittest.skipIf(REAL_NIX, "the stub makes the bootstrap the workload's parent")
    def test_bootstrap_killed_without_exit_code(self) -> None:
        p = self.shukka(*self.run_args("diebootstrap"), timeout=60)
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn("died without an exit code", p.stderr)
        self.assertEqual(self.runs()[0]["phase"], "destroyed")
        self.assert_clean()

    def test_max_duration_kills_and_destroys(self) -> None:
        p = self.shukka(*self.run_args("sleep", "30", opts=("--max-duration", "2s")))
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn("max-duration", p.stderr)
        self.assertEqual(self.runs()[0]["phase"], "destroyed")
        self.assert_clean()

    def test_sigterm_and_sigint_clean_up(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(sig=sig.name):
                proc = self.popen(*self.run_args("sleep", "30"))
                self.wait_log("sleeping 30s")
                proc.send_signal(sig)
                _, err = proc.communicate(timeout=60)
                self.assertEqual(proc.returncode, 130, err)
                self.assertIn("destroyed", err)
                self.assertTrue(all(r["phase"] == "destroyed" for r in self.runs()))
                self.assert_clean()
                for p in (self.state / "runs").glob("*.log"):
                    p.unlink()

    def test_sigkill_then_cleanup_recovers_idempotently(self) -> None:
        proc = self.popen(*self.run_args("sleep", "30"))
        self.wait_log("sleeping 30s")
        proc.kill()
        proc.communicate(timeout=30)
        self.assertEqual(len(self.instances()), 1)
        [r] = self.runs()
        self.assertEqual(r["phase"], "running")

        ls = self.shukka("list", "--active")
        self.assertIn(r["run_id"], ls.stdout)
        # A new run warns about the stale one.
        warn = self.shukka(*self.run_args(opts=("--dry-run",)))
        self.assertIn(f"run {r['run_id']}", warn.stderr)
        self.assertIn("shukka cleanup", warn.stderr)

        c1 = self.shukka("cleanup", "--provider", "mock")
        self.assertEqual(c1.returncode, 0, c1.stderr)
        self.assert_clean()
        self.assertEqual(json.loads((self.state / "runs" / f"{r['run_id']}.json").read_text())["phase"],
                         "destroyed")
        c2 = self.shukka("cleanup", "--provider", "mock")
        self.assertEqual(c2.returncode, 0, c2.stderr)

    def watchdog_env(self) -> dict:
        # Stand-in for Vast's self-destroy: the watchdog destroys its mock instance.
        return {"SHUKKA_WATCHDOG_CMD": f'"{sys.executable}" -m shukka.mock "$SHUKKA_INSTANCE_ID"'}

    def test_heartbeat_watchdog_destroys_after_sigkill(self) -> None:
        self.env.update(self.watchdog_env())
        proc = self.popen(*self.run_args("sleep", "60", opts=("--heartbeat-timeout", "3s")))
        self.wait_log("sleeping 60s")
        self.assertEqual(len(self.instances()), 1)
        proc.kill()
        proc.communicate(timeout=30)
        killed = time.monotonic()
        while self.instances() and time.monotonic() - killed < 20:
            time.sleep(0.2)
        self.assert_clean()
        # Heartbeat timeout is 3s; allow for the poll interval and slow CI.
        self.assertLess(time.monotonic() - killed, 15)
        [wd] = (self.state / "mock-remote").glob("*/watchdog.log")
        self.assertIn("no client heartbeat for 3s", wd.read_text())
        # The client's cleanup finds the instance already gone.
        c = self.shukka("cleanup", "--provider", "mock")
        self.assertEqual(c.returncode, 0, c.stderr)
        self.assertEqual(self.runs()[0]["phase"], "destroyed")

    def test_heartbeat_keeps_a_live_client_running(self) -> None:
        self.env.update(self.watchdog_env())
        p = self.shukka(*self.run_args("sleep", "8", opts=("--heartbeat-timeout", "4s")))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("watchdog armed: heartbeat timeout 4s", p.stdout)
        self.assertIn("woke up", p.stdout)
        [wd] = (self.state / "mock-remote").glob("*/watchdog.log")
        self.assertNotIn("destroying", wd.read_text())
        self.assert_clean()

    def test_sigkill_during_preparation_still_triggers_watchdog(self) -> None:
        # Pause at the upload boundary, before bootstrap.sh exists.
        script = '''
import os
import time
from pathlib import Path
from shukka.deploy import NixDeployment
from shukka.runner import RunSpec, run

def paused_upload(self, transport, spec):
    marker = Path(os.environ["SHUKKA_STATE_DIR"]) / "preparation-started"
    marker.touch()
    time.sleep(60)

NixDeployment.prepare = paused_upload
raise SystemExit(run(RunSpec("github:example/job", provider="mock", heartbeat_timeout=3)))
'''
        proc = subprocess.Popen([sys.executable, "-c", script], cwd=self.tmp, env=self.env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 20
            marker = self.state / "preparation-started"
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertTrue(marker.exists(), "client never reached preparation")
            [r] = self.runs()
            work = self.state / "mock-remote" / r["instance_id"]
            self.assertTrue((work / "watchdog.ready").exists())
            self.assertFalse((work / "bootstrap.sh").exists())
            proc.kill()
            proc.communicate(timeout=10)
            deadline = time.monotonic() + 15
            while self.instances() and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assert_clean()
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=10)

    def test_lost_create_response_still_destroys(self) -> None:
        p = self.shukka(*self.run_args(), extra_env={"SHUKKA_MOCK_FAIL": "create"})
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn("exists; it will be destroyed", p.stderr)
        self.assertEqual(self.runs()[0]["phase"], "destroyed")
        self.assert_clean()

    def test_ready_timeout_destroys(self) -> None:
        p = self.shukka(*self.run_args(opts=("--ready-timeout", "1s")), extra_env={"SHUKKA_MOCK_FAIL": "ready"})
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn("not ready", p.stderr)
        self.assert_clean()

    def test_a_stuck_instance_falls_back_to_the_next_offer(self) -> None:
        p = self.shukka(*self.run_args(opts=("--ready-timeout", "1s", *LOOSE)), extra_env={"SHUKKA_MOCK_FAIL": "ready-once"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("trying the next offer", p.stderr)
        self.assertIn("instance 9000 destroyed", p.stderr)
        self.assert_clean()

    def test_a_host_error_falls_back_at_once(self) -> None:
        p = self.shukka(*self.run_args(opts=LOOSE), extra_env={"SHUKKA_MOCK_FAIL": "error-once"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("failed on the host: Error response from daemon", p.stderr)
        self.assert_clean()

    def test_max_offers_one_does_not_fall_back(self) -> None:
        p = self.shukka(*self.run_args(opts=("--ready-timeout", "1s", "--max-offers", "1", *LOOSE)),
                        extra_env={"SHUKKA_MOCK_FAIL": "ready-once"})
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertNotIn("trying the next offer", p.stderr)
        self.assert_clean()

    def test_an_offer_pin_rents_that_offer_and_no_other(self) -> None:
        p = self.shukka(*self.run_args(opts=("--offer", "104", "--ready-timeout", "1s", *LOOSE)),
                        extra_env={"SHUKKA_MOCK_FAIL": "ready-once"})
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn("offer 104", p.stderr)
        self.assertNotIn("trying the next offer", p.stderr)
        self.assert_clean()

    def test_an_offer_that_does_not_match_rents_nothing(self) -> None:
        p = self.shukka(*self.run_args(opts=("--offer", "999")))
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("does not match", p.stderr)

    def test_transient_destroy_failure_is_retried(self) -> None:
        p = self.shukka(*self.run_args(), extra_env={"SHUKKA_MOCK_FAIL": "destroy-once"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("attempt 1/4", p.stderr)
        self.assert_clean()

    def test_paid_provider_never_rents_without_confirmation(self) -> None:
        fake = {"SHUKKA_VASTAI": str(ROOT / "tests" / "fake_vastai"),
                "FAKE_VAST_STATE": str(self.tmp / "fake.json")}
        calls = self.tmp / "fake.json.calls"
        base = ["run", str(FIXTURE), "--provider", "vast", "--gpu", "RTX_4090", "--min-vram", "24"]

        p = self.shukka(*base, extra_env=fake)  # no --max-price
        self.assertEqual(p.returncode, 2)
        self.assertFalse(calls.exists())

        p = subprocess.run([sys.executable, "-m", "shukka", *base, "--max-price", "0.5"], cwd=self.tmp,
                           env={**self.env, **fake}, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(p.returncode, 4, p.stderr)
        self.assertIn("not confirmed", p.stderr)
        made = [json.loads(l) for l in calls.read_text().splitlines()]
        self.assertEqual([c[:2] for c in made], [["search", "offers"]])  # searched, never created

        p = self.shukka(*base, "--max-price", "0.5", "--dry-run", extra_env=fake)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("create", calls.read_text())

    def test_orphan_sweep(self) -> None:
        # An instance labelled by shukka with no local state at all.
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / "mock-account.json").write_text(json.dumps({
            "next_id": 2, "destroy_calls": 0,
            "instances": {"1": {"id": "1", "label": "shukka-ghost", "status": "running"}}}))
        c = self.shukka("cleanup", "--provider", "mock")
        self.assertEqual(c.returncode, 1)
        self.assertIn("ORPHAN", c.stderr)
        self.assertEqual(len(self.instances()), 1)
        c = self.shukka("cleanup", "--provider", "mock", "--orphans")
        self.assertEqual(c.returncode, 0, c.stderr)
        self.assert_clean()


if __name__ == "__main__":
    unittest.main()
