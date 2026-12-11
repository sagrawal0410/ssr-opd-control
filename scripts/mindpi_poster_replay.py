"""Record illustrative full-render replays without changing the measured report.

For each direction, use the first discordant task/seed in the predefined order.
Require every policy input, native step count, and terminal result to match.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mindpi_poster_prepare import read
from native_vlm_features import input_sha256, native_observation
from run_mindpi_multitask_opd import TASKS, SimClient, cases_for_task, save_json


def replay(pc, out, task, case, tag, direction):
    slug = task["slug"]
    seed = case["scene_seed"]
    video = out / "examples" / direction / tag
    d = out / slug / "report" / tag / str(seed)
    original = read(d / "result.json")
    trace = read(d / "replay.json")
    client = SimClient(
        str(pc / "external/pear-work/envs/libero/bin/python"),
        str(pc / "external/pear"),
        video / "sim.log",
    )
    try:
        obs = client.call(dict(command="reset", case=case, output=str(video)))
        assert original["pool_sha256"] == obs["pool_sha256"]
        for key, actions in zip(trace["inputs"], trace["chunks"], strict=True):
            if obs["done"] or input_sha256(native_observation(obs)) != key:
                raise ValueError("Policy input differs during full-render replay")
            obs = client.call(dict(command="step", actions=actions))
        assert obs["done"] and obs["native_steps"] == original["native_steps"]
        assert obs["success"] == original["success"]
    finally:
        client.close()
    return dict(
        task=slug,
        seed=seed,
        head=tag,
        comparison=direction,
        success=original["success"],
        native_steps=original["native_steps"],
        matched_observations=len(trace["inputs"]),
        checkpoint=original["checkpoint"],
    )


def main(out):
    report = read(out / "report.json")
    selected = {}
    for t in TASKS:
        data = report[t["slug"]]
        before, _, after = data["tags"]
        cases = cases_for_task(out / "pools", t, "report", record_video=True)
        for case, a, b in zip(
            cases,
            data["episodes"][before]["episodes"],
            data["episodes"][after]["episodes"],
            strict=True,
        ):
            assert case["scene_seed"] == a["seed"] == b["seed"]
            if a["success"] != b["success"]:
                direction = "gained" if b["success"] else "lost"
                selected.setdefault(direction, (t, case, before, after))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(replay, Path.cwd(), out, t, c, tag, direction)
            for direction, (t, c, before, after) in selected.items()
            for tag in (before, after)
        ]
        results = [f.result() for f in futures]
    save_json(out / "examples" / "verified.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
