"""Student-only native rollouts. No teacher dependency, including during the gate."""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from mindpi_poster_pools import SPLITS
from mindpi_poster_prepare import digest, encoder_for, read
from mindpi_poster_sim import PosterClient
from native_vlm_features import input_sha256, native_observation
from run_mindpi_multitask_opd import TASKS, cases_for_task, save_json

from ssr_opd.native_chunk import load_native_checkpoint


class Rollouts:
    def __init__(self, pc, out, workers=8):
        torch.set_num_threads(1)
        self.t0 = time.monotonic()
        self.out = out
        self.model = encoder_for(pc)
        assert self.model.manifest == read(out / "encoder.json")
        self.lock = threading.Lock()
        self.clients = []
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.sim = str(pc / "external/pear-work/envs/libero/bin/python")
        self.pear = str(pc / "external/pear")
        self.cache = {}

    def client(self):
        if not hasattr(self.local, "sim"):
            log = self.out / "sim-logs" / f"{threading.get_ident()}.log"
            self.local.sim = PosterClient(self.sim, self.pear, log)
            self.clients.append(self.local.sim)
        return self.local.sim

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        for c in self.clients:
            c.close()

    def encode(self, obs):
        visible = native_observation(obs)
        key = input_sha256(visible)
        with self.lock:
            if key not in self.cache:
                self.cache[key] = torch.tensor(self.model.encode(visible), dtype=torch.float32)
            return self.cache[key], key

    def run_one(self, case, folder, head, sha, pool_hash):
        seed = case["scene_seed"]
        d = folder / str(seed)
        marker = d / "result.json"
        if marker.exists():
            result = read(marker)
            assert result["seed"] == seed and result["checkpoint"] == sha
            assert result["pool_sha256"] == pool_hash and result["teacher_queries"] == 0
            return result
        sim = self.client()
        obs = sim.call(dict(command="reset", case=case, output=str(d)))
        assert obs["pool_sha256"] == pool_hash
        features, observations, keys = [], [], []
        chunks = []
        while not obs["done"]:
            feat, key = self.encode(obs)
            keys.append(key)
            if case["split"] == "practice":
                features.append(feat)
                observations.append(obs)
            remain = case["horizon"] - obs["native_steps"]
            actions = head.deterministic_actions(feat[None])[0][:remain].tolist()
            if case["split"] == "report":
                chunks.append(actions)
            obs = sim.call(dict(command="step", actions=actions))
        if not (
            0 < obs["native_steps"] <= case["horizon"]
            and len(keys) == (obs["native_steps"] + 15) // 16
        ):
            raise ValueError("Invalid native episode length")
        result = dict(
            seed=seed,
            checkpoint=sha,
            success=bool(obs["success"]),
            native_steps=obs["native_steps"],
            student_queries=len(keys),
            teacher_queries=0,
            pool_sha256=pool_hash,
            first_input=keys[0],
        )
        if features:
            torch.save(
                dict(x=torch.stack(features), observations=observations, keys=keys), d / "visits.pt"
            )
        if chunks:
            save_json(d / "replay.json", dict(inputs=keys, chunks=chunks))
        save_json(marker, result)
        return result

    def evaluate(self, task, tag, split, stage):
        slug = task["slug"]
        dest = self.out / slug
        folder = dest / stage / tag
        ckpt = dest / (tag + ".pt")
        sha = digest(ckpt)
        head, payload = load_native_checkpoint(ckpt)
        assert payload["encoder_manifest"] == self.model.manifest
        cases = cases_for_task(self.out / "pools", task, split)
        assert [c["scene_seed"] for c in cases] == SPLITS[split]
        pool_hash = digest(Path(cases[0]["fresh_starts"]))
        jobs = [self.pool.submit(self.run_one, c, folder, head, sha, pool_hash) for c in cases]
        rows = [j.result() for j in jobs]
        n = sum(r["success"] for r in rows)
        summary = dict(
            task=slug,
            split=split,
            stage=stage,
            head=tag,
            checkpoint=sha,
            episodes=rows,
            successes=n,
            starts=len(rows),
            teacher_queries=0,
        )
        save_json(folder / "summary.json", summary)
        print(
            round(time.monotonic() - self.t0, 1), slug, stage, tag, f"{n}/{len(rows)}", flush=True
        )
        return summary


def baseline(out):
    runner = Rollouts(Path.cwd(), out)
    try:
        for split, stage in [("practice", "practice1"), ("gate", "gate")]:
            for task in TASKS:
                runner.evaluate(task, "warm", split, stage)
    finally:
        runner.close()


if __name__ == "__main__":
    baseline(Path(sys.argv[1]).resolve())
