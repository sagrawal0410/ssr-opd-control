"""Three paired 400-update fits on the original gate and report splits, exploratory."""

import argparse
import shutil
from pathlib import Path

from mindpi_poster_prepare import digest, read, refit
from mindpi_poster_rollouts import Rollouts
from run_mindpi_multitask_opd import TASKS, save_json
from run_mindpi_poster import load, paired


def run(out):
    study = out.parent / "mindpi-poster-20261211"
    base = out / "seedcheck"
    base.mkdir(exist_ok=True)
    shutil.copy2(study / "encoder.json", base / "encoder.json")
    shutil.copytree(study / "pools", base / "pools", dirs_exist_ok=True)
    controller = Rollouts(Path.cwd(), base, workers=7)
    try:
        for t in TASKS:
            slug = t["slug"]
            for arm, path in [("opd", study), ("weighted", out / "weighted")]:
                pool = load(path / slug / "pool2.pt")
                ckpt = base / slug / (arm + ".pt")
                if not ckpt.is_file():
                    refit(ckpt, pool, 400, 23)
                controller.evaluate(t, arm, "gate", "gate")
    finally:
        controller.close()


def summarize(out, split="gate"):
    study = out.parent / "mindpi-poster-20261211"
    runner = Rollouts(Path.cwd(), out / "seedcheck") if split == "report" else None
    try:
        summarize_fits(out, study, runner, split)
    finally:
        if runner is not None:
            runner.close()


def summarize_fits(out, study, runner, split):
    result = {}
    reference = read(study / "report.json") if split == "report" else {}
    for seed in [7, 11, 23]:
        paired_rows = []
        for task in TASKS:
            slug = task["slug"]
            rows = []
            weights = []
            for arm, path in [("opd", study), ("weighted", out / "weighted")]:
                folder = out / "seedcheck" if seed == 23 else path
                tag = arm if seed == 23 else f"r2_u400_s{seed}"
                ckpt = folder / slug / (tag + ".pt")
                meta = load(ckpt)["training"]
                assert meta["seed"] == seed and meta["updates"] == 400
                assert meta["states"] == read(out / "plan.json")["tasks"][slug][-1]["cumulative"]
                weights.append(meta["replay_weights"])
                summary = read(folder / slug / "gate" / tag / "summary.json")
                assert digest(ckpt) == summary["checkpoint"]
                if runner is not None:
                    archive = read(path / "report.json")[slug]["episodes"]
                    if tag in archive and archive[tag]["checkpoint"] == digest(ckpt):
                        summary = archive[tag]
                    else:
                        name = f"{arm}_s{seed}"
                        dest = runner.out / slug / (name + ".pt")
                        if not dest.exists():
                            shutil.copy2(ckpt, dest)
                        assert digest(dest) == digest(ckpt)
                        summary = runner.evaluate(task, name, "report", "seed_report")
                    assert digest(ckpt) == summary["checkpoint"]
                    paired(summary, reference[slug]["episodes"]["warm"], "report")
                rows.append(summary)
            assert weights[0] == weights[1]
            paired(rows[0], rows[1], split)
            for a, b in zip(rows[0]["episodes"], rows[1]["episodes"], strict=True):
                paired_rows.append(
                    dict(
                        task=slug,
                        seed=a["seed"],
                        opd=a["success"],
                        weighted=b["success"],
                        opd_sha256=a["checkpoint"],
                        weighted_sha256=b["checkpoint"],
                    )
                )
        result[str(seed)] = {k: sum(r[k] for r in paired_rows) for k in ("opd", "weighted")}
        result[str(seed)]["rows"] = paired_rows
    filename = "summary.json" if split == "gate" else "report.json"
    save_json(out / "seedcheck" / filename, result)
    print({s: (v["opd"], v["weighted"]) for s, v in result.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=["run", "summarize", "report"])
    args = parser.parse_args()
    if args.stage == "run":
        run(args.out.resolve())
    else:
        summarize(args.out.resolve(), "report" if args.stage == "report" else "gate")
