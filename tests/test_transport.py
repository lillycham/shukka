"""Real local transfer processes, with bounded failures and no SSH."""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from shukka.transport import LocalTransport, TransportError, _transfer


class Transfers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.transport = LocalTransport(str(self.root / "remote"))

    def test_round_trip(self):
        source = self.root / "source"
        source.mkdir()
        (source / "artifact.txt").write_text("result")
        self.transport.upload_dir(source, self.transport.work)
        dest = self.root / "download"
        self.transport.download_dir(self.transport.work, dest)
        self.assertEqual((dest / "artifact.txt").read_text(), "result")

    def test_a_stalled_transfer_reaps_both_processes(self):
        processes = []
        popen = subprocess.Popen

        def start(*args, **kwargs):
            proc = popen(*args, **kwargs)
            processes.append(proc)
            return proc

        stall = [sys.executable, "-c", "import time; time.sleep(60)"]
        started = time.monotonic()
        with (
            patch("shukka.transport.subprocess.Popen", side_effect=start),
            self.assertRaisesRegex(TransportError, "timed out"),
        ):
            _transfer(stall, stall, timeout=0.3, action="test transfer")
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(len(processes), 2)
        for proc in processes:
            self.assertIsNotNone(proc.returncode)
            with self.assertRaises(ProcessLookupError):
                os.kill(proc.pid, 0)

    def test_large_stderr_cannot_block_a_download(self):
        source = [sys.executable, "-c", "import sys; sys.stderr.write('x' * 1000000); sys.exit(1)"]
        sink = [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"]
        with self.assertRaisesRegex(TransportError, "failed"):
            _transfer(source, sink, timeout=5, action="test transfer")
