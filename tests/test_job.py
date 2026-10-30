"""The job/policy meet and parsing. The Nix tests need a real `nix`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from shukka import job as jobs
from shukka.job import JobError, Layer, meet, meet_all, parse_job, parse_policy, resolve

NIX = shutil.which("nix")


class MeetTest(unittest.TestCase):
    def test_bounds(self) -> None:
        m = meet(Layer(min_vram=24, max_price=1.0, max_duration=7200),
                 Layer(min_vram=16, max_price=0.4, max_duration=3600, min_reliability=0.98))
        self.assertEqual((m.min_vram, m.max_price, m.max_duration, m.min_reliability),
                         (24, 0.4, 3600, 0.98))

    def test_policy_cannot_widen_the_job(self) -> None:
        job = Layer(min_vram=24, gpu_models=("RTX_4090", "A100_SXM4"))
        cheap = Layer(min_vram=8, gpu_models=("RTX 4090", "RTX_3060"))
        m = meet(job, cheap)
        self.assertEqual(m.min_vram, 24)
        self.assertEqual(m.gpu_models, ("RTX_4090",))  # names compare like Vast's

    def test_empty_allow_list_is_an_error(self) -> None:
        with self.assertRaises(JobError) as cm:
            meet(Layer(gpu_models=("RTX_4090",)), Layer(gpu_models=("A100_SXM4",)))
        self.assertIn("no common gpu models", str(cm.exception))

    def test_meet_is_commutative_and_has_an_identity(self) -> None:
        a = Layer(min_vram=24, providers=("vast", "runpod"), verified=True)
        b = Layer(max_price=0.5, providers=("vast",), min_cuda=12.8)
        self.assertEqual(meet(a, b), meet(b, a))
        self.assertEqual(meet(a, Layer()), a)
        self.assertEqual(meet_all([a, b, a]), meet(a, b))  # idempotent

    def test_verified_is_sticky(self) -> None:
        self.assertTrue(meet(Layer(verified=True), Layer()).verified)
        c, _, _ = resolve([Layer(verified=True)], verified_default=False)
        self.assertTrue(c.verified)  # --unverified cannot undo a policy's verifiedOnly

    def test_resolve_defaults(self) -> None:
        c, dur, provider = resolve([Layer()])
        self.assertEqual((c.num_gpus, c.disk_gb, c.min_reliability, c.verified, dur, provider),
                         (1, 40, 0.95, True, 3600.0, "vast"))


class ParseTest(unittest.TestCase):
    def test_nix_job(self) -> None:
        j = parse_job({"app": "train", "args": ["--epochs", "3"], "maxDuration": "2h",
                       "gpu": {"count": 2, "minVram": 24, "models": ["RTX_4090"], "minCuda": 12.8},
                       "disk": 80}, "train", "./repo")
        self.assertEqual((j.deploy, j.target, j.args), ("nix", "./repo#train", ("--epochs", "3")))
        self.assertEqual(j.needs, Layer(gpu_count=2, min_vram=24, min_cuda=12.8, disk_gb=80,
                                        max_duration=7200, gpu_models=("RTX_4090",)))

    def test_oci_job(self) -> None:
        j = parse_job({"image": "ghcr.io/me/t:v1", "entrypoint": "/bin/train --fast"}, "t", ".")
        self.assertEqual((j.deploy, j.target, j.entrypoint), ("oci", "ghcr.io/me/t:v1", ("/bin/train", "--fast")))

    def test_job_errors(self) -> None:
        cases = {
            "exactly one of": {},
            "needs `entrypoint`": {"image": "x"},
            "only for `image` jobs": {"app": "a", "entrypoint": ["x"]},
            "unknown job key(s) ['gpus']": {"app": "a", "gpus": {}},
            "unknown job gpu key(s)": {"app": "a", "gpu": {"vram": 24}},
        }
        for msg, d in cases.items():
            with self.subTest(msg), self.assertRaises(JobError) as cm:
                parse_job(d, "j", ".")
            self.assertIn(msg, str(cm.exception))

    def test_price_in_a_job_points_at_policy(self) -> None:
        with self.assertRaises(JobError) as cm:
            parse_job({"app": "a", "maxPrice": 0.5}, "j", ".")
        self.assertIn("policy", str(cm.exception))

    def test_policy(self) -> None:
        p = parse_policy({"maxPrice": 0.6, "minReliability": 0.98, "providers": ["vast"],
                          "gpu": {"models": ["RTX_4090"]}, "maxDuration": "1h", "verifiedOnly": True})
        self.assertEqual(p, Layer(max_price=0.6, min_reliability=0.98, providers=("vast",),
                                  gpu_models=("RTX_4090",), max_duration=3600, verified=True))
        with self.assertRaises(JobError):
            parse_policy({"gpu": {"minVram": 8}})  # a policy cannot lower requirements


@unittest.skipUnless(NIX, "needs nix")
class NixEvalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shukka-job-"))
        self.old = {k: os.environ.get(k) for k in ("SHUKKA_CLIENT_NIX",)}
        os.environ["SHUKKA_CLIENT_NIX"] = NIX  # type: ignore[assignment]

    def tearDown(self) -> None:
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.tmp)

    def test_load_job_from_a_flake(self) -> None:
        (self.tmp / "flake.nix").write_text('''{
          outputs = _: {
            shukkaJobs.train = { app = "train"; gpu = { minVram = 24; models = [ "RTX_4090" ]; };
                                 maxDuration = "30m"; args = [ "a b" ]; };
          };
        }''')
        j = jobs.load_job(f"{self.tmp}#train")
        self.assertEqual((j.target, j.args, j.needs.min_vram, j.needs.max_duration),
                         (f"{self.tmp}#train", ("a b",), 24.0, 1800.0))
        with self.assertRaises(JobError) as cm:
            jobs.load_job(f"{self.tmp}#missing")
        self.assertIn("nix eval", str(cm.exception))

    def test_policy_nix_file(self) -> None:
        f = self.tmp / "policy.nix"
        f.write_text('{ maxPrice = 0.25; gpu.models = [ "RTX_3060" ]; }')
        self.assertEqual(jobs.load_policy(f), Layer(max_price=0.25, gpu_models=("RTX_3060",)))


if __name__ == "__main__":
    unittest.main()
