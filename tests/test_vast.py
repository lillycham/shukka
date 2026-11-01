"""Unit tests for the Vast.ai provider, using tests/fake_vastai (no network)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from shukka import runner, state
from shukka.provider import Constraints, ProviderError
from shukka.vast import VastProvider

FAKE = str(Path(__file__).with_name("fake_vastai"))
ENV_KEYS = ["SHUKKA_VASTAI", "SHUKKA_STATE_DIR", "FAKE_VAST_STATE",
            "FAKE_VAST_FAIL", "SHUKKA_POLL_S"]


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        os.environ["SHUKKA_VASTAI"] = FAKE
        os.environ["SHUKKA_STATE_DIR"] = str(self.tmp / "state")
        os.environ["FAKE_VAST_STATE"] = str(self.tmp / "fake.json")
        os.environ["SHUKKA_POLL_S"] = "0"
        os.environ.pop("FAKE_VAST_FAIL", None)
        self.p = VastProvider()

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def calls(self) -> list[list[str]]:
        f = self.tmp / "fake.json.calls"
        return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []

    def make_instance(self, label: str) -> str:
        offer = self.p.search(Constraints())[0]
        return self.p.create(offer, image="img", disk_gb=40, label=label, onstart="true")


def quiet():
    return contextlib.redirect_stderr(io.StringIO())


class QueryTest(unittest.TestCase):
    def test_query(self) -> None:
        q = VastProvider.query(Constraints(gpu_names=["RTX 4090"], min_vram_gb=24,
                                           max_price=0.5, min_reliability=0.98))
        for part in ["rentable=true", "num_gpus>=1", "disk_space>=40", "verified=true",
                     "gpu_name=RTX_4090", "gpu_ram>=24", "dph_total<=0.5",
                     "reliability>=0.98"]:
            self.assertIn(part, q.split(" "))

    def test_query_minimal(self) -> None:
        q = VastProvider.query(Constraints(verified=False))
        self.assertNotIn("gpu_name", q)
        self.assertNotIn("verified", q)


class ProviderTest(Base):
    def test_search_filters_and_sorts(self) -> None:
        offers = self.p.search(Constraints(gpu_names=["RTX_4090"], min_vram_gb=23,
                                           max_price=0.5, min_reliability=0.98))
        self.assertEqual([o.id for o in offers], ["102", "101"])  # cheapest first
        self.assertAlmostEqual(offers[0].vram_gb, 24564 / 1000)
        self.assertEqual(self.calls()[0][:2], ["search", "offers"])
        self.assertIn("--raw", self.calls()[0])

    def test_search_24gb_card_meets_24gb_minimum(self) -> None:
        # BUG: a real 24 GB RTX 4090 reports gpu_ram=24564 MB; dividing by 1024
        # gives 23.99 GB, so min_vram_gb=24 wrongly rejects it. Vast's own query
        # treats gpu_ram in decimal GB (MB / 1000). Fix: use `/ 1000` in parse_offer.
        offers = self.p.search(Constraints(gpu_names=["RTX_4090"], min_vram_gb=24))
        self.assertTrue(offers)

    def test_search_excludes_by_client_side_filter(self) -> None:
        ids = [o.id for o in self.p.search(Constraints(max_price=0.25))]
        self.assertEqual(ids, ["103", "105"])

    def test_create_trusts_new_contract_over_success_flag(self) -> None:
        os.environ["FAKE_VAST_CREATE_QUIRK"] = "1"
        try:
            offer = self.p.search(Constraints())[0]
            iid = self.p.create(offer, image="img:1", disk_gb=20, label="shukka-q", onstart="true")
        finally:
            del os.environ["FAKE_VAST_CREATE_QUIRK"]
        self.assertIsNotNone(self.p.get(iid))

    def test_destroy_skips_the_confirmation_prompt(self) -> None:
        offer = self.p.search(Constraints())[0]
        iid = self.p.create(offer, image="img:1", disk_gb=20, label="shukka-d", onstart="true")
        self.p.destroy(iid)
        self.assertIsNone(self.p.get(iid))
        self.assertIn("--yes", self.calls()[-2])  # destroy, then the verifying list

    def test_errors_redact_keys(self) -> None:
        from shukka.vast import redact
        self.assertEqual(redact({"instance_api_key": "abc", "n": [{"token": "t", "ok": 1}]}),
                         {"instance_api_key": "<redacted>", "n": [{"token": "<redacted>", "ok": 1}]})

    def test_create_passes_label_and_onstart(self) -> None:
        offer = self.p.search(Constraints())[0]
        iid = self.p.create(offer, image="img:1", disk_gb=50, label="shukka-abc",
                            onstart="echo hi")
        self.assertIsInstance(iid, str)
        self.assertEqual(iid, "5000")
        c = self.calls()[-1]
        self.assertEqual(c[:3], ["create", "instance", offer.id])
        self.assertEqual(c[c.index("--label") + 1], "shukka-abc")
        self.assertEqual(c[c.index("--onstart-cmd") + 1], "echo hi")
        self.assertEqual(c[c.index("--image") + 1], "img:1")
        self.assertEqual(c[c.index("--disk") + 1], "50")
        self.assertIn("--ssh", c)
        self.assertIn("--direct", c)
        inst = self.p.get(iid)
        self.assertIsNotNone(inst)
        self.assertEqual(inst.label, "shukka-abc")
        self.assertTrue(inst.ready)

    def test_parse_instance_prefers_public_ip_and_mapped_port(self) -> None:
        iid = self.make_instance("shukka-p")
        inst = self.p.get(iid)
        self.assertEqual(inst.ssh_host, "203.0.113.7")  # stripped
        self.assertEqual(inst.ssh_port, 40022)

    def test_parse_instance_falls_back_to_ssh_proxy(self) -> None:
        inst = VastProvider.parse_instance(
            {"id": 1, "actual_status": "loading", "ssh_host": "ssh1.vast.ai", "ssh_port": 1234})
        self.assertEqual((inst.ssh_host, inst.ssh_port), ("ssh1.vast.ai", 1234))
        self.assertFalse(inst.ready)

    def test_a_daemon_error_marks_a_failed_instance(self) -> None:
        inst = VastProvider.parse_instance({"id": 1, "actual_status": "created",
                                            "status_msg": "Error response from daemon: failed to create task"})
        self.assertIn("daemon", inst.error)

    def test_a_full_disk_marks_a_failed_instance(self) -> None:
        inst = VastProvider.parse_instance({"id": 1, "actual_status": "loading",
                                            "status_msg": "Status: failed to copy: write data: no space left on device"})
        self.assertIn("no space", inst.error)

    def test_a_slow_pull_is_not_a_failure(self) -> None:
        inst = VastProvider.parse_instance({"id": 1, "actual_status": "loading", "status_msg": "2a4b: Verifying Checksum"})
        self.assertIsNone(inst.error)

    def test_a_running_instance_has_no_error(self) -> None:
        inst = VastProvider.parse_instance({"id": 1, "actual_status": "running", "status_msg": "success, running x"})
        self.assertIsNone(inst.error)

    def test_destroy_removes(self) -> None:
        iid = self.make_instance("shukka-d")
        self.p.destroy(iid)
        self.assertIsNone(self.p.get(iid))

    def test_destroy_already_gone_is_idempotent(self) -> None:
        self.p.destroy("424242")  # fake prints 404 text, exits 0
        self.assertEqual(self.calls()[-2][:2], ["destroy", "instance"])

    def test_destroy_failure_while_present_raises(self) -> None:
        iid = self.make_instance("shukka-f")
        os.environ["FAKE_VAST_FAIL"] = "destroy"
        with self.assertRaises(ProviderError):
            self.p.destroy(iid)
        self.assertIsNotNone(self.p.get(iid))

    def test_text_error_with_exit_zero_raises(self) -> None:
        os.environ["FAKE_VAST_FAIL"] = "auth"
        with self.assertRaisesRegex(ProviderError, "401"):
            self.p.search(Constraints())
        with self.assertRaises(ProviderError):
            self.p.list()

    def test_malformed_instance_lists_do_not_prove_absence(self) -> None:
        responses = (None, {}, {"error": "API failure"}, {"instances": None}, [{}], [{"id": None}])
        for response in responses:
            with (
                self.subTest(response=response),
                patch.object(self.p, "_cli", return_value=response),
                self.assertRaises(ProviderError),
            ):
                self.p.get("rented")

    def test_missing_binary(self) -> None:
        os.environ["SHUKKA_VASTAI"] = str(self.tmp / "nope")
        with self.assertRaises(ProviderError):
            VastProvider().list()


class CleanupTest(Base):
    def make_run(self, iid: str, rid: str = "r1") -> state.Run:
        r = state.Run(run_id=rid, provider="vast", flake=".", phase=state.RUNNING,
                      pid=999999, instance_id=iid)
        r.save()
        return r

    def cleanup(self, **kw) -> int:
        args = dict(force=False, orphans=False, sweep_provider="vast")
        args.update(kw)
        with quiet():
            return runner.cleanup([], **args)

    def test_cleanup_destroys_dead_run(self) -> None:
        iid = self.make_instance(state.label_for("r1"))
        self.make_run(iid)
        self.assertEqual(self.cleanup(), 0)
        self.assertEqual(state.load("r1").phase, state.DESTROYED)
        self.assertIsNone(self.p.get(iid))
        n = len(self.calls())
        self.assertEqual(self.cleanup(), 0)  # second run: no-op
        self.assertEqual(state.load("r1").phase, state.DESTROYED)
        destroys = [c for c in self.calls()[n:] if c[0] == "destroy"]
        self.assertEqual(destroys, [])

    def test_cleanup_fails_when_destroy_fails(self) -> None:
        iid = self.make_instance(state.label_for("r1"))
        self.make_run(iid)
        os.environ["FAKE_VAST_FAIL"] = "destroy"
        # destroy_run retries with sleeps; keep it short by checking one attempt path
        r = state.load("r1")
        with quiet():
            ok = runner.destroy_run(r, self.p, attempts=1, verify_s=0)
        self.assertFalse(ok)
        self.assertNotEqual(state.load("r1").phase, state.DESTROYED)

    def test_orphan_reported_then_destroyed(self) -> None:
        iid = self.make_instance("shukka-x")
        self.assertEqual(self.cleanup(), 1)
        self.assertIsNotNone(self.p.get(iid))
        self.assertEqual(self.cleanup(orphans=True), 0)
        self.assertIsNone(self.p.get(iid))

    def test_unlabelled_instances_are_ignored(self) -> None:
        iid = self.make_instance("someone-elses")
        self.assertEqual(self.cleanup(orphans=True), 0)
        self.assertIsNotNone(self.p.get(iid))


if __name__ == "__main__":
    unittest.main()
