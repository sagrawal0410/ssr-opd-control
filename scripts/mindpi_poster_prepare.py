"""Re-encode the original two successful MindPI demos per task on the poster VLM."""

import hashlib
import json
from pathlib import Path

import torch
from mindpi_poster_learning import fit
from native_vlm_features import (
    NativeFrozenVLMEncoder,
    input_sha256,
    load_archived_observation,
    native_observation,
)
from run_mindpi_multitask_opd import ACTION_SPACE, TASKS, save_json

from ssr_opd.native_chunk import fit_feature_calibration, save_native_checkpoint


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoder_for(pc):
    return NativeFrozenVLMEncoder(
        pc / "external/smolvlm2-2.2b-be92141c", model="2.2b", device="cuda"
    )


def targets(reply, teacher):
    if (
        reply["model_revision"] != teacher["model_revision"]
        or reply["action_space"] != ACTION_SPACE
        or reply["executes_draw"] != 0
        or len({d["seed"] for d in reply["draws"]}) != 2
    ):
        raise ValueError("Teacher protocol or model mismatch")
    y = torch.tensor([d["native_actions"] for d in reply["draws"]], dtype=torch.float32)
    if y.shape != (2, 16, 7) or not torch.isfinite(y).all() or not (y[:, :, 6].abs() == 1).all():
        raise ValueError("Invalid native action chunks")
    return y


def refit(path, pool, updates, seed):
    head, meta = fit(
        pool["x"].to("cuda"),
        pool["y"],
        pool["calibration"],
        pool["stats"],
        pool["origins"],
        updates,
        seed,
        replay_groups=pool.get("replay_groups"),
    )
    save_native_checkpoint(path, head, encoder_manifest=pool["manifest"], training_metadata=meta)
    return dict(
        sha256=digest(path),
        params=sum(p.numel() for p in head.parameters()),
        updates=updates,
        seed=seed,
        loss=meta["loss_history"][-1],
        demos=meta["demos"],
        corrections=meta["corrections"],
    )


def prepare(pc, out, archive):
    torch.set_num_threads(1)
    design = read(out / "design.json")
    config = design["warmstart"]
    teacher = read(archive / "demos/teacher.json")
    active = read(out / "server/teacher/model.json")
    for k in (
        "model_revision",
        "backbone_revision",
        "action_space",
        "samples_per_observation",
        "chunk_steps",
        "statistics",
        "preparation",
        "source_revision",
    ):
        if active[k] != teacher[k]:
            raise ValueError("Teacher mismatch " + k)
    model = encoder_for(pc)
    print(
        "CUDA",
        torch.cuda.get_device_name(0),
        model.manifest["parameters"],
        model.feature_dim,
        flush=True,
    )
    save_json(out / "encoder.json", model.manifest)
    episodes = read(archive / "demos/summary.json")["tasks"]
    summary = {}
    for task in TASKS:
        slug = task["slug"]
        dest = out / slug
        dest.mkdir(exist_ok=True)
        demos = [
            e for e in episodes[slug]["episodes"] if e["case"]["scene_seed"] in config["train"]
        ]
        assert [e["case"]["scene_seed"] for e in demos if e["success"]] == config["train"]
        x, y, rows = [], [], []
        for demo in demos:
            seed = demo["case"]["scene_seed"]
            for q in range(demo["teacher_queries"]):
                p = archive / f"demos/{slug}/seed-{seed}/query-{q:03d}"
                obs = native_observation(load_archived_observation(p / "observation.json"))
                reply = read(p / "teacher-draws.json")
                rows.append(
                    dict(
                        seed=seed,
                        turn=q,
                        input_sha256=input_sha256(obs),
                        request_id=reply["request_id"],
                        source="demo",
                    )
                )
                x.append(torch.tensor(model.encode(obs), dtype=torch.float32))
                y.append(targets(reply, teacher))
        x = torch.stack(x)
        pool = dict(
            x=x,
            y=torch.stack(y),
            origins=["demo"] * len(x),
            rows=rows,
            calibration=fit_feature_calibration(x),
            stats=teacher["statistics"],
            manifest=model.manifest,
        )
        torch.save(pool, dest / "pool0.pt")
        summary[slug] = refit(dest / "warm.pt", pool, config["updates"], config["seed"])
        print(slug, summary[slug], flush=True)
    save_json(out / "warm.json", summary)


if __name__ == "__main__":
    import sys

    prepare(Path.cwd(), Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
