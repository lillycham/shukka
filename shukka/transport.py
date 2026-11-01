"""How commands reach the instance.

A transport only has to turn a shell command into an argv (`ssh host cmd`,
or `bash -c cmd` for LocalTransport). Upload, download and the detached run
with log streaming are built on that, so the mock path exercises the same
code as the real one.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import IO, Callable


class TransportError(RuntimeError):
    pass


def _stop_process(proc: subprocess.Popen) -> None:
    """Each transfer process owns its group, including any local shell children."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _transfer(source: list[str], destination: list[str], timeout: float, action: str) -> None:
    """Bound the whole pipeline, including both process waits and stderr output."""
    deadline = time.monotonic() + timeout
    processes = []
    with tempfile.TemporaryFile() as errors:
        try:
            producer = subprocess.Popen(source, stdout=subprocess.PIPE, stderr=errors, start_new_session=True)
            processes.append(producer)
            consumer = subprocess.Popen(destination, stdin=producer.stdout, stdout=subprocess.DEVNULL,
                                        stderr=errors, start_new_session=True)
            processes.append(consumer)
            producer.stdout.close()
            consumer.wait(timeout=max(0, deadline - time.monotonic()))
            producer.wait(timeout=max(0, deadline - time.monotonic()))
            if producer.returncode != 0 or consumer.returncode != 0:
                errors.seek(0, os.SEEK_END)
                errors.seek(max(0, errors.tell() - 1000))
                detail = errors.read().decode(errors="replace")
                raise TransportError(f"{action} failed: {detail}")
        except subprocess.TimeoutExpired as e:
            raise TransportError(f"{action} timed out after {timeout}s") from e
        finally:
            for proc in processes:
                _stop_process(proc)
            if processes and producer.stdout is not None:
                producer.stdout.close()


class Transport:
    work: str  # remote work directory

    def argv(self, cmd: str) -> list[str]:
        raise NotImplementedError

    def exec(self, cmd: str, *, input: bytes | None = None, timeout: float = 120) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(self.argv(cmd), input=input, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise TransportError(f"remote command timed out after {timeout}s: {cmd[:80]}") from e

    def check(self, cmd: str, **kw) -> bytes:
        p = self.exec(cmd, **kw)
        if p.returncode != 0:
            raise TransportError(f"remote command failed ({p.returncode}): {cmd[:80]}\n"
                                 f"{p.stderr.decode(errors='replace')[-1000:]}")
        return p.stdout

    def wait_reachable(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        last = ""
        while time.monotonic() < deadline:
            try:
                p = self.exec("true", timeout=30)
                if p.returncode == 0:
                    return
                last = p.stderr.decode(errors="replace").strip()
            except TransportError as e:
                last = str(e)
            time.sleep(5)
        raise TransportError(f"instance not reachable after {timeout:.0f}s: {last[-300:]}")

    def put_file(self, remote: str, data: bytes, mode: str = "644") -> None:
        q = shlex.quote(remote)
        self.check(f"mkdir -p \"$(dirname {q})\" && cat > {q} && chmod {mode} {q}", input=data)

    def upload_dir(self, local: Path, remote: str, timeout: float = 600) -> None:
        source = ["tar", "-C", str(local), "--exclude", "./.git", "--exclude", "./result", "-czf", "-", "."]
        q = shlex.quote(remote)
        destination = self.argv(f"mkdir -p {q} && tar -C {q} -xzf -")
        _transfer(source, destination, timeout, "upload")

    def download_dir(self, remote: str, local: Path, timeout: float = 1800) -> None:
        local.mkdir(parents=True, exist_ok=True)
        q = shlex.quote(remote)
        source = self.argv(f"test -d {q} && tar -C {q} -czf - .")
        destination = ["tar", "-C", str(local), "-xzf", "-"]
        _transfer(source, destination, timeout, "download")

    def wait_watchdog(self) -> None:
        w = shlex.quote(self.work)
        command = f"""
for attempt in {{1..130}}; do
    if [ -f {w}/watchdog.ready ] && kill -0 "$(cat {w}/watchdog.pid)" 2>/dev/null; then
        exit 0
    fi
    sleep 1
done
cat {w}/watchdog.log >&2
exit 1
"""
        self.check(command, timeout=140)

    def start_detached(self, script: str) -> None:
        """Run `script` (a path relative to work) detached, logging to run.log."""
        w = shlex.quote(self.work)
        # `cd` must not be part of the backgrounded list, or $! is a subshell.
        self.check(f"cd {w} || exit 1; rm -f exit_code; "
                   f"nohup bash {shlex.quote(script)} > run.log 2>&1 < /dev/null & echo $! > pid")

    def exit_code(self) -> int | None:
        p = self.exec(f"cat {shlex.quote(self.work)}/exit_code 2>/dev/null", timeout=60)
        out = p.stdout.decode().strip()
        return int(out) if p.returncode == 0 and out.lstrip("-").isdigit() else None

    def detached_dead(self) -> bool:
        """True only if we reached the instance and the bootstrap is gone."""
        try:
            p = self.exec(f"kill -0 \"$(cat {shlex.quote(self.work)}/pid)\" 2>/dev/null && echo alive || echo dead",
                          timeout=60)
        except TransportError:
            return False
        return p.returncode == 0 and p.stdout.decode().strip() == "dead"

    def kill_detached(self) -> None:
        w = shlex.quote(self.work)
        self.exec(f"kill -TERM $(cat {w}/pid) 2>/dev/null; true", timeout=30)

    def stream_until_done(self, sink: Callable[[bytes], None], *, deadline: float,
                          reconnects: int = 20) -> int:
        """Stream run.log until exit_code appears. Survives dropped connections.

        Returns the workload's exit code. Raises TimeoutError at the deadline.
        """
        offset = 0
        w = shlex.quote(self.work)
        failures = 0
        while True:
            # Stop waiting if the bootstrap dies without an exit code too
            # (an OOM kill, or a destroyed mock instance).
            cmd = (f"cd {w} || exit 1; tail -c +{offset + 1} -F run.log 2>/dev/null & T=$!; "
                   f"while [ ! -f exit_code ] && kill -0 \"$(cat pid)\" 2>/dev/null; do sleep 1; done; "
                   f"sleep 1; kill $T 2>/dev/null; true")
            # Own process group, so a kill also reaches children (local tail)
            # that would otherwise keep the pipe open.
            proc = subprocess.Popen(self.argv(cmd), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    start_new_session=True)

            def kill_group(p=proc) -> None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            timer = threading.Timer(max(0.0, deadline - time.monotonic()), kill_group)
            timer.start()
            try:
                assert proc.stdout is not None
                for chunk in iter(lambda: proc.stdout.read1(65536), b""):
                    offset += len(chunk)
                    sink(chunk)
                proc.wait()
            finally:
                timer.cancel()
                if proc.poll() is None:
                    kill_group()
                    proc.wait()
            if time.monotonic() >= deadline:
                raise TimeoutError("workload exceeded --max-duration")
            rc = self.exit_code()
            if rc is not None:
                return rc
            if self.detached_dead():
                raise TransportError("the workload process died without an exit code "
                                     "(killed, out of memory, or the instance stopped)")
            failures += 1
            if failures > reconnects:
                raise TransportError("lost connection to instance too many times")
            sys.stderr.write(f"[shukka] log stream dropped (ssh rc={proc.returncode}); reconnecting\n")
            time.sleep(min(30, 2 * failures))


class Heartbeat(threading.Thread):
    """Touches $work/heartbeat so the remote watchdog knows the client lives.

    Failures are ignored: a missed beat or two is what the timeout is for.
    """

    def __init__(self, transport: Transport, interval: float) -> None:
        super().__init__(daemon=True, name="shukka-heartbeat")
        self.transport, self.interval = transport, interval
        self._stop_event = threading.Event()

    def run(self) -> None:
        cmd = f"touch {shlex.quote(self.transport.work)}/heartbeat"
        while not self._stop_event.wait(self.interval):
            try:
                self.transport.exec(cmd, timeout=max(5.0, self.interval))
            except TransportError:
                pass

    def stop(self) -> None:
        self._stop_event.set()


class SSHTransport(Transport):
    def __init__(self, host: str, port: int, *, user: str = "root", identity: str | None = None,
                 work: str = "/workspace/shukka") -> None:
        self.host, self.port, self.user, self.identity, self.work = host, port, user, identity, work

    def argv(self, cmd: str) -> list[str]:
        a = ["ssh", "-p", str(self.port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
             "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
             "-o", "StrictHostKeyChecking=accept-new", "-o", "LogLevel=ERROR"]
        if self.identity:
            a += ["-i", self.identity]
        return a + [f"{self.user}@{self.host}", cmd]

    def describe(self) -> str:
        return f"ssh -p {self.port} {self.user}@{self.host}"


class LocalTransport(Transport):
    """Runs 'remote' commands with local bash in a scratch directory."""

    def __init__(self, work: str, env: dict[str, str] | None = None) -> None:
        self.work = work
        self.env = env
        Path(work).mkdir(parents=True, exist_ok=True)

    def argv(self, cmd: str) -> list[str]:
        if self.env:
            prefix = " ".join(f"export {k}={shlex.quote(v)};" for k, v in self.env.items())
            cmd = f"{prefix} {cmd}"
        return ["bash", "-c", cmd]

    def describe(self) -> str:
        return f"local bash in {self.work}"


def tee(path: Path, out: IO[bytes] | None = None) -> tuple[Callable[[bytes], None], Callable[[], None]]:
    f = open(path, "ab")
    out = out or sys.stdout.buffer

    def sink(b: bytes) -> None:
        f.write(b)
        f.flush()
        out.write(b)
        out.flush()

    return sink, f.close
