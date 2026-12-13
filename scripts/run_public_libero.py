"""Refit the four MindPI student arms on CUDA and run 1,000 fresh LIBERO episodes.

Use a prepared student environment with the pinned 2.2B encoder and simulator.
Training uses the recorded label pools and deployment choices. No teacher runs.
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mindpi_poster_pools import SPLITS  # noqa: E402
from mindpi_poster_prepare import digest, read  # noqa: E402
from mindpi_poster_rollouts import Rollouts  # noqa: E402
from mindpi_poster_sim import PosterClient  # noqa: E402
from native_vlm_features import input_sha256, native_observation, verify_snapshot  # noqa: E402
from public_mindpi import ARMS, DATA, run_mindpi  # noqa: E402
from run_mindpi_multitask_opd import TASKS, cases_for_task, save_json  # noqa: E402

SEEDS = list(range(10000, 10050))


def preflight():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required. For CPU use scripts/run_public_experiment.py")
    if not __debug__:
        raise RuntimeError("Use Python without -O so the original rollout checks are enabled")
    for path in ("external/pear", "external/pear-work/envs/libero/bin/python"):
        if not (ROOT / path).exists():
            raise FileNotFoundError(f"Missing simulator dependency {path}")
    verify_snapshot(ROOT / "external/smolvlm2-2.2b-be92141c", "2.2b")


def prepare_layouts(out):
    proofs = read(DATA / "fresh-layouts.json")
    expected = {task["slug"]: {} for task in TASKS}
    with (DATA / "fresh-250.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            task, seed = row["task"], int(row["seed"])
            if task not in expected or seed in expected[task]:
                raise ValueError(f"Unknown or duplicate archived layout {task}/{seed}")
            expected[task][seed] = row
    dest = out / "pools"
    dest.mkdir()
    for task in TASKS:
        slug = task["slug"]
        info = proofs[slug]
        layouts = DATA / "layouts" / f"{slug}_confirm.npy"
        if (info["split"] != "confirm" or info["seeds"] != SEEDS
                or any(info[k] != v for k, v in task.items())
                or sorted(expected[slug]) != SEEDS or digest(layouts) != info["sha256"]):
            raise ValueError(f"Confirmation layout mismatch for {slug}")
        shutil.copyfile(layouts, dest / layouts.name)
        save_json(dest / layouts.with_suffix(".json").name, info)
    return proofs, expected


def check_renderer(out, expected):
    """Reject incompatible camera inputs before refitting any policies."""
    client = PosterClient(
        str(ROOT / "external/pear-work/envs/libero/bin/python"),
        str(ROOT / "external/pear"), out / "sim-logs/preflight.log",
    )
    try:
        for task in TASKS:
            slug = task["slug"]
            case = cases_for_task(out / "pools", task, "confirm")[0]
            obs = client.call(dict(command="reset", case=case, output=str(out / "check" / slug)))
            actual = input_sha256(native_observation(obs))
            if actual != expected[slug][case["scene_seed"]]["first_input"]:
                raise ValueError(
                    f"Initial observation mismatch on {slug}. Check the LIBERO version, "
                    "Mesa renderer and camera preprocessing before running the comparison."
                )
    finally:
        client.close()


def compare(task, arm, summary, sha, proof, reference):
    slug = task["slug"]
    rows = summary["episodes"]
    if ([r["seed"] for r in rows] != SEEDS or summary["teacher_queries"] != 0
            or summary["checkpoint"] != sha or summary["task"] != slug):
        raise ValueError(f"Incomplete or mismatched rollout for {slug}/{arm}")
    for row in rows:
        seed = row["seed"]
        if (row["first_input"] != reference[seed]["first_input"]
                or row["pool_sha256"] != proof["sha256"] or row["checkpoint"] != sha
                or row["teacher_queries"] != 0 or type(row["success"]) is not bool
                or not 0 < row["native_steps"] <= task["horizon"]):
            raise ValueError(f"Invalid rollout or initial observation for {slug}/{arm}/{seed}")
    return dict(fresh=sum(r["success"] for r in rows),
                archived=sum(int(r[arm]) for r in reference.values()), starts=len(rows))


def run(out, workers):
    preflight()
    out.mkdir(parents=True, exist_ok=False)
    proofs, expected = prepare_layouts(out)
    check_renderer(out, expected)
    save_json(out / "encoder.json", read(DATA / "train.json")["encoder"])
    torch.set_num_threads(1)
    fits = run_mindpi(out, device="cuda")
    # Seal every student before the first reset. Rollouts uses <task>/<arm>.pt.
    for slug, group in fits.items():
        folder = out / slug
        folder.mkdir()
        for arm in ARMS:
            dst = folder / f"{arm}.pt"
            (out / group[arm]["checkpoint"]).rename(dst)
            group[arm].update(checkpoint=str(dst.relative_to(out)), sha256=digest(dst))
    save_json(out / "fits.json", fits)
    SPLITS["confirm"] = SEEDS
    runner = Rollouts(ROOT, out, workers=workers)
    scores = {}
    try:
        for task in TASKS:
            slug = task["slug"]
            scores[slug] = {}
            for arm in ARMS:
                summary = runner.evaluate(task, arm, "confirm", "confirm")
                scores[slug][arm] = compare(
                    task, arm, summary, fits[slug][arm]["sha256"], proofs[slug], expected[slug]
                )
    finally:
        runner.close()
    totals = {
        arm: {k: sum(row[arm][k] for row in scores.values())
              for k in ("fresh", "archived", "starts")}
        for arm in ARMS
    }
    results = dict(tasks=scores, totals=totals, teacher_queries=0)
    save_json(out / "results.json", results)
    for arm, score in totals.items():
        print(f"{arm:10} fresh {score['fresh']}/250    archived {score['archived']}/250")
    print(f"Results saved to {out / 'results.json'}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/public-libero"))
    parser.add_argument("--workers", type=int, default=6, help="Parallel LIBERO simulators")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.out.exists():
        parser.error("Use a new --out directory to avoid reusing earlier rollouts")
    try:
        run(args.out.resolve(), args.workers)
    except (ValueError, OSError, RuntimeError, ImportError, AssertionError) as e:
        parser.error(str(e) or "Rollout mismatch. Check the pinned runtime in train.json.")
