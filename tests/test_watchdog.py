"""Run the exact onstart script with a harmless replacement destroy command."""

import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from shukka.deploy import watchdog_onstart


class Watchdog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.addCleanup(self.stop_watchdog)

    def stop_watchdog(self):
        pid_file = self.work / "watchdog.pid"
        if not pid_file.exists():
            return
        try:
            os.kill(int(pid_file.read_text()), signal.SIGTERM)
        except ProcessLookupError:
            pass

    def start(self, command, cap=2, heartbeat=0):
        hook = watchdog_onstart(cap, heartbeat, command)
        subprocess.run(["bash", "-c", hook], env={**os.environ, "SHUKKA_WORK": str(self.work)},
                       check=True, timeout=5)

    def wait_file(self, name, timeout=8):
        deadline = time.monotonic() + timeout
        path = self.work / name
        while time.monotonic() < deadline:
            if path.exists():
                return path
            time.sleep(0.1)
        self.fail(f"watchdog did not write {name}")

    def test_hard_cap_works_without_ssh_or_client_heartbeat(self):
        self.start('touch "$SHUKKA_WORK/destroyed"')
        self.wait_file("destroyed")
        self.assertIn("hard cap of 2s reached", (self.work / "watchdog.log").read_text())

    def test_a_live_heartbeat_cannot_extend_the_hard_cap(self):
        self.start('touch "$SHUKKA_WORK/destroyed"', heartbeat=1)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not (self.work / "destroyed").exists():
            (self.work / "heartbeat").touch()
            time.sleep(0.1)
        self.assertTrue((self.work / "destroyed").exists())
        self.assertIn("hard cap of 2s reached", (self.work / "watchdog.log").read_text())

    def test_self_destroy_retries_after_a_transient_failure(self):
        self.start('''
if [ ! -f "$SHUKKA_WORK/attempted" ]; then
    touch "$SHUKKA_WORK/attempted"
    exit 1
fi
touch "$SHUKKA_WORK/destroyed"
''', cap=1)
        self.wait_file("destroyed", timeout=22)
        self.assertIn("self-destroy failed; retry", (self.work / "watchdog.log").read_text())
