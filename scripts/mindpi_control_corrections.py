"""Poster ablation: add only the initial student's Laplace-selected corrections.

The PEAR poster did not accept a new full demonstration in either round. For
MindPI the two arms share only the initial demonstrations. Use Round 1 alone
because later corrections came from a policy trained on new full demonstrations.
All report layouts have already been used in the main comparison. This is an
exploratory ablation that must never change the main study's locked policies.
"""

import argparse
import shutil
from pathlib import Path

import torch
from mindpi_control import NEW_SEEDS, materialize, midpoints
from mindpi_poster_learning import correction_capacity
from mindpi_poster_pools import SPLITS
from mindpi_poster_prepare import digest, read
from mindpi_poster_rollouts import Rollouts
from run_mindpi_multitask_opd import TASKS, save_json
from run_mindpi_poster import decide, load, paired


def subsets(warm, mixed, full, records):
    n = len(warm["rows"])
    assert warm["origins"] == ["demo"] * n
    assert warm["rows"] == mixed["rows"][:n] == full["rows"][:n]
    idx = [i for i, o in enumerate(mixed["origins"]) if o == "correction"]
    assert [mixed["rows"][i]["request_id"] for i in idx] == [r["request_id"] for r in records]
    scores = [r["score"] for r in records]
    assert scores == sorted(scores, reverse=True)
    k = min(len(idx), correction_capacity(n, 0))
    assert k > 0
    base = list(range(n))
    chosen = {"opd": (mixed, idx[:k]), "demos": (full, midpoints(range(n, len(full["rows"])), k))}
    result = {}
    for name, (source, extra) in chosen.items():
        ids = base + list(extra)
        pool = dict(warm)
        for key in ["x", "y"]:
            assert torch.equal(warm[key], source[key][:n])
            pool[key] = source[key][ids]
        for key in ["origins", "rows"]:
            pool[key] = [source[key][i] for i in ids]
        assert pool["origins"] == ["demo"] * n + ["correction" if name == "opd" else "demo"] * k
        assert len({r["input_sha256"] for r in pool["rows"]}) == len(ids)
        result[name] = pool
    result["demos"]["replay_groups"] = result["opd"]["origins"]
    return result


def prepare(out):
    study = out.parent / "mindpi-poster-20261211"
    dest = out / "corrections-only"
    design = {}
    for arm in ("opd", "demos"):
        d = dest / arm
        d.mkdir(exist_ok=True, parents=True)
        shutil.copy2(out / "locked/encoder.json", d / "encoder.json")
        shutil.copytree(study / "pools", d / "pools", dirs_exist_ok=True)
        shutil.copytree(out / "fresh/pools", d / "pools", dirs_exist_ok=True)
    for t in TASKS:
        slug = t["slug"]
        d = study / slug
        raw = read(d / "collection1.json")
        assert raw["incumbent"] == "warm" and raw["pool_sha256"] == digest(d / "pool1.pt")
        warm = load(d / "pool0.pt")
        n = len(warm["rows"])
        pools = subsets(
            warm,
            load(d / "pool1.pt"),
            load(out / "scale" / slug / "eight_pool.pt"),
            raw["corrections"],
        )
        design[slug] = {"initial": n, "added": len(pools["opd"]["rows"]) - n}
        for arm, pool in pools.items():
            p = materialize(dest / arm, study, slug) / "pool1.pt"
            if not p.exists():
                torch.save(pool, p)
            cached = load(p)
            assert cached["rows"] == pool["rows"] and cached["origins"] == pool["origins"]
            for key in ["x", "y"]:
                assert torch.equal(cached[key], pool[key])
            design[slug][arm] = [r["request_id"] for r in pool["rows"][n:]]
    assert sum(x["initial"] for x in design.values()) == 76
    assert sum(x["added"] for x in design.values()) == 24
    save_json(dest / "design.json", design)
    print("Fixed extra rows", {t: v["added"] for t, v in design.items()}, flush=True)


def run(out):
    dest = out / "corrections-only"
    design = read(dest / "design.json")
    SPLITS["confirm"] = NEW_SEEDS
    runner = Rollouts(Path.cwd(), dest / "opd", workers=8)
    try:
        decisions = {}
        for arm in ["opd", "demos"]:
            runner.out = dest / arm
            decisions[arm] = {}
            for t in TASKS:
                slug = t["slug"]
                p = runner.out / slug / "pool1.pt"
                meta = dict(added=design[slug]["added"], pool_sha256=digest(p))
                decision = decide(runner, t, 1, "warm", meta)
                decisions[arm][slug] = decision
                for tag, info in decision["training"].items():
                    state = load(runner.out / slug / (tag + ".pt"))["training"]
                    assert state["states"] == design[slug]["initial"] + design[slug]["added"]
                    if arm == "demos":
                        ref = load(dest / "opd" / slug / (tag + ".pt"))["training"]
                        assert state["replay_weights"] == ref["replay_weights"]
                        assert info["corrections"] == 0
        save_json(dest / "gates.json", decisions)
        result = {}
        for t in TASKS:
            slug = t["slug"]
            warm = read(out / "locked" / slug / "confirm/warm/summary.json")
            result[slug] = {}
            for arm in ["opd", "demos"]:
                runner.out = dest / arm
                obj = decisions[arm][slug]
                tag = obj["deployed"]
                obs = warm if tag == "warm" else runner.evaluate(t, tag, "confirm", "confirm")
                assert obs["checkpoint"] == obj["deployed_sha256"]
                paired(obs, warm, "confirm")
                result[slug][arm] = obs
        save_json(dest / "report.json", result)
    finally:
        runner.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=["prepare", "run"])
    a = parser.parse_args()
    (prepare if a.stage == "prepare" else run)(a.out.resolve())
