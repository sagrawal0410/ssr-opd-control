#!/usr/bin/env python3
"""Bounded CPU fits from explicit TRAIN archives; no VLM, teacher or simulator calls.

First `calibrate` on warmstart TRAIN demos; reuse that file for every `fit`.
Receipt: {schema: native-chunk-train-set-v1, split: train, teacher_metadata: PATH,
rows: [{observation_path: PATH, origin: demo|correction, data_role: train}]}.
All paths in a receipt are relative to its directory unless absolute.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from native_vlm_features import (
    CACHE_SCHEMA,
    INPUT_SCHEMA,
    input_sha256,
    load_archived_observation,
    native_observation,
)
from qualify_mindpi_teacher import (
    ACTION_SPACE,
    BACKBONE_REVISION,
    MODEL_ID,
    MODEL_REVISION,
    SOURCE_REVISION,
    native_actions,
    query_request_id,
    sha,
)

from ssr_opd.native_chunk import (
    NativeActionNormalizer,
    NativeChunkHead,
    fit_feature_calibration,
    replay_weights,
    save_native_checkpoint,
    train_native_head,
)


def read(path):
    return json.loads(Path(path).read_text())


def resolve(base, value):
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def case_identity(case):
    return tuple(case[k] for k in ("task_id", "trial_id", "scene_seed"))


def load_training_set(features_path, receipt_path):
    """Join by both path and input hash; check source roles and actual draw-0 execution."""
    receipt_path = Path(receipt_path).resolve()
    receipt = read(receipt_path)
    if (receipt.get("schema") != "native-chunk-train-set-v1"
            or receipt.get("split") != "train" or not receipt.get("rows")):
        raise ValueError("Require explicit nonempty TRAIN receipt")
    teacher_path = resolve(receipt_path.parent, receipt["teacher_metadata"])
    teacher = read(teacher_path)
    expected = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION,
                    backbone_revision=BACKBONE_REVISION, source_revision=SOURCE_REVISION,
                    action_space=ACTION_SPACE, chunk_steps=16, samples_per_observation=2)
    if any(teacher.get(key) != value for key, value in expected.items()):
        raise ValueError("Teacher identity or native action protocol differs from qualified MindPI")
    normalizer = NativeActionNormalizer(teacher["statistics"])
    cache = torch.load(features_path, map_location="cpu", weights_only=True)
    manifest = cache.get("encoder_manifest", {})
    if (cache.get("schema") != CACHE_SCHEMA or cache.get("normalization") != "none"
            or manifest.get("native_input_schema") != INPUT_SCHEMA
            or manifest.get("history_mode") != "none"
            or cache["features"].shape != (len(cache["rows"]), manifest["feature_dim"])
            or not torch.isfinite(cache["features"]).all()):
        raise ValueError("Require exact unnormalized current-native feature cache")
    feature_rows = {}
    for i, row in enumerate(cache["rows"]):
        path = str(Path(row["observation_path"]).resolve())
        if path in feature_rows:
            raise ValueError("Duplicate observation path in feature cache")
        feature_rows[path] = (i, row)
    features, labels, audit, seen = [], [], [], set()
    for item in receipt["rows"]:
        if item.get("data_role") != "train" or item.get("origin") not in {"demo", "correction"}:
            raise ValueError("Every row needs explicit TRAIN role and demo/correction origin")
        path = resolve(receipt_path.parent, item["observation_path"])
        episode = path.parent.parent
        plan = read(episode.parent / "plan.json")
        # Qualification/report files cannot become training data by relabeling a receipt row.
        if (plan.get("phase", plan.get("split")) != "train"
                or plan.get("split", "train") != "train"):
            raise ValueError("Source plan is not TRAIN; qualification/gate/report leakage rejected")
        result = read(episode / "result.json")
        if result["case"].get("split", "train") != "train":
            raise ValueError("Episode case is not TRAIN")
        if case_identity(result["case"]) not in {case_identity(c) for c in plan["cases"]}:
            raise ValueError("Episode case does not belong to the declared TRAIN plan")
        record = load_archived_observation(path)
        digest = input_sha256(native_observation(record))
        if digest in seen:
            raise ValueError("Duplicate observation inputs cannot count as additional states")
        seen.add(digest)
        index, feature_row = feature_rows[str(path)]
        if (feature_row["input_sha256"] != digest
                or feature_row["native_steps"] != record["native_steps"]):
            raise ValueError("Cached features do not match the current observation input")
        label_path = path.parent / "teacher-draws.json"
        reply = read(label_path)
        draws = reply.get("draws", [])
        seeds = [d.get("seed") for d in draws]
        if (reply.get("model_revision") != MODEL_REVISION
                or reply.get("action_space") != ACTION_SPACE or reply.get("executes_draw") != 0
                or not isinstance(reply.get("request_id"), str) or not reply["request_id"]
                or len(draws) != 2 or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)
                or seeds[0] == seeds[1]):
            raise ValueError("Require ordered independent native K2 MindPI draws")
        pair = np.asarray([d["native_actions"] for d in draws], dtype=np.float32)
        if pair.shape != (2, 16, 7) or not np.isfinite(pair).all():
            raise ValueError("Teacher label must be finite [2,16,7]")
        for i, draw in enumerate(draws):
            if not np.allclose(native_actions(draw["normalized_actions"], teacher["statistics"]),
                               pair[i], atol=1e-6, rtol=0):
                raise ValueError("Raw teacher draw does not match native action normalization")
        normalizer.normalize(torch.from_numpy(pair))
        source_checkpoint = None
        query = int(path.parent.name.removeprefix("query-"))
        if reply["request_id"] != query_request_id(episode.parent, result["case"], query):
            raise ValueError("Teacher request ID does not match this observation query")
        if item["origin"] == "demo":
            if result.get("success") is not True or result.get("status") != "success":
                raise ValueError("Demo source did not finish with native success")
            rows = [t for t in jsonl(episode / "telemetry.jsonl") if t["query"] == query]
            if len(rows) != 1:
                raise ValueError("Missing or duplicate demo query telemetry")
            telemetry = rows[0]
            executed = telemetry["native_step_after"] - telemetry["native_step_before"]
            if (telemetry.get("owner") != "MindPI" or telemetry.get("executed_draw") != 0
                    or telemetry.get("samples") != 2 or telemetry.get("draw_seeds") != seeds
                    or telemetry["native_step_before"] != record["native_steps"]
                    or type(executed) is not int or not 1 <= executed <= 16):
                raise ValueError("Demo telemetry does not establish ordered draw-0 execution")
            traces = [t["steps"] for t in jsonl(episode / "native-steps.jsonl")
                      if t["steps"] and t["steps"][0]["native_step"] == record["native_steps"] + 1]
            if (len(traces) != 1 or len(traces[0]) != executed
                    or not np.allclose([s["action"] for s in traces[0]], pair[0, :executed],
                                       atol=1e-6, rtol=0)):
                raise ValueError("Actual simulator actions differ from teacher draw 0")
            teacher_executed = executed
        else:
            student = read(path.parent / "student-action.json")
            source_checkpoint = student.get("checkpoint_sha256")
            if (not isinstance(source_checkpoint, str) or len(source_checkpoint) != 64
                    or any(c not in "0123456789abcdef" for c in source_checkpoint)
                    or source_checkpoint != result.get("checkpoint_sha256")
                    or student.get("owner") != "student"
                    or student.get("source_input_sha256") != digest
                    or student.get("native_step_before") != record["native_steps"]):
                raise ValueError("Correction observation lacks matched own-policy evidence")
            executed = student["executed_steps"]
            if type(executed) is not int or not 1 <= executed <= 16:
                raise ValueError("Invalid executed student steps")
            telemetry = [t for t in jsonl(episode / "telemetry.jsonl") if t["query"] == query]
            traces = [t["steps"] for t in jsonl(episode / "native-steps.jsonl")
                      if t["steps"] and t["steps"][0]["native_step"] == record["native_steps"] + 1]
            if (telemetry != [student] or len(traces) != 1 or len(traces[0]) != executed
                    or not np.allclose([s["action"] for s in traces[0]],
                                       student["native_actions"][:executed], atol=1e-6, rtol=0)):
                raise ValueError("Correction source is not a verified student execution trace")
            teacher_executed = 0  # Queried labels; the student, not the teacher, acted here.
        features.append(cache["features"][index])
        labels.append(torch.from_numpy(pair))
        audit.append(dict(observation_path=str(path), input_sha256=digest,
                          origin=item["origin"], data_role="train", case=result["case"],
                          label_path=str(label_path), label_sha256=sha(label_path),
                          request_id=reply["request_id"], draw_seeds=seeds,
                          executed_steps=executed, teacher_draw0_executed_steps=teacher_executed,
                          source_checkpoint_sha256=source_checkpoint))
    return dict(features=torch.stack(features).float(), labels=torch.stack(labels), rows=audit,
                encoder_manifest=manifest, action_stats=teacher["statistics"],
                teacher_identity=expected, receipt_sha256=sha(receipt_path))


def make_calibration(dataset, output):
    if any(row["origin"] != "demo" for row in dataset["rows"]):
        raise ValueError("Warmstart calibration must use TRAIN demonstrations only")
    fixed = fit_feature_calibration(dataset["features"])
    fixed.update(schema="native-warmstart-calibration-v1",
                 encoder_manifest=dataset["encoder_manifest"], action_stats=dataset["action_stats"],
                 warmstart_inputs=[r["input_sha256"] for r in dataset["rows"]],
                 receipt_sha256=dataset["receipt_sha256"])
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open("xb") as stream:
        torch.save(fixed, stream)
    return fixed


def load_calibration(path, dataset):
    fixed = torch.load(path, map_location="cpu", weights_only=True)
    if (fixed.get("schema") != "native-warmstart-calibration-v1"
            or fixed["encoder_manifest"] != dataset["encoder_manifest"]
            or fixed["action_stats"] != dataset["action_stats"]
            or not set(fixed["warmstart_inputs"]).issubset(
                {r["input_sha256"] for r in dataset["rows"]})):
        raise ValueError("Fixed warmstart calibration does not match this cumulative TRAIN set")
    return fixed


def initialize(dataset, calibration, objective, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return NativeChunkHead(dataset["features"].shape[1], objective, dataset["action_stats"],
                               calibration).eval()


@torch.no_grad()
def fit_metrics(head, dataset, demo_to_correction):
    predicted = head.deterministic_actions(dataset["features"])
    first = dataset["labels"][:, 0]
    p, y = head.normalizer.normalize(predicted), head.normalizer.normalize(first)
    objective = head.state_losses(dataset["features"], dataset["labels"])
    native_rmse = (predicted[..., :6] - first[..., :6]).square().mean((1, 2)).sqrt()
    normalized_rmse = (p[..., :6] - y[..., :6]).square().mean((1, 2)).sqrt()
    grip_accuracy = (predicted[..., 6] == first[..., 6]).float().mean(1)
    weights = replay_weights([r["origin"] for r in dataset["rows"]],
                             demo_to_correction=demo_to_correction)
    return dict(kind="open-loop TRAIN forecast fit; not task success",
                objective=head.objective, mean_objective_loss=float(objective.mean()),
                weighted_objective_loss=float((objective * weights).sum()),
                mean_native_arm_rmse=float(native_rmse.mean()),
                mean_normalized_arm_rmse=float(normalized_rmse.mean()),
                mean_gripper_accuracy=float(grip_accuracy.mean()),
                per_state=[dict(input_sha256=row["input_sha256"],
                                objective_loss=float(objective[i]),
                                native_arm_rmse=float(native_rmse[i]),
                                normalized_arm_rmse=float(normalized_rmse[i]),
                                gripper_accuracy=float(grip_accuracy[i]))
                           for i, row in enumerate(dataset["rows"])])


def fit(dataset, calibration, output, *, objective="mse", updates=400, seed=7,
        demo_to_correction=2.0):
    if type(updates) is not int or not 1 <= updates <= 2000:
        raise ValueError("Short fits require 1..2000 updates")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    objectives = ("mse", "nll") if objective == "both" else (objective,)
    report = dict(rows=dataset["rows"], receipt_sha256=dataset["receipt_sha256"])
    for kind in objectives:
        before = initialize(dataset, calibration, kind, seed)
        before_metrics = fit_metrics(before, dataset, demo_to_correction)
        save_native_checkpoint(output / f"{kind}-before.pt", before,
                               encoder_manifest=dataset["encoder_manifest"],
                               training_metadata=dict(updates=0, seed=seed, initialized="scratch",
                                                      source_rows=dataset["rows"]))
        head, training = train_native_head(
            dataset["features"], dataset["labels"],
            origins=[r["origin"] for r in dataset["rows"]], action_stats=dataset["action_stats"],
            calibration=calibration, encoder_manifest=dataset["encoder_manifest"],
            objective=kind, updates=updates, seed=seed, demo_to_correction=demo_to_correction,
            executed_steps=[r["executed_steps"] for r in dataset["rows"]])
        training.update(source_rows=dataset["rows"], teacher_identity=dataset["teacher_identity"])
        save_native_checkpoint(output / f"{kind}-after.pt", head,
                               encoder_manifest=dataset["encoder_manifest"],
                               training_metadata=training)
        report[kind] = dict(before=before_metrics,
                            after=fit_metrics(head, dataset, demo_to_correction))
        (output / "fit-report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["calibrate", "fit"])
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--objective", choices=["mse", "nll", "both"], default="mse")
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--demo-to-correction", type=float, default=2.)
    args = parser.parse_args()
    if args.mode == "fit" and args.calibration is None:
        parser.error("fit requires the existing warmstart --calibration")
    if not 1 <= args.updates <= 2000:
        parser.error("--updates must be between 1 and 2000")
    dataset = load_training_set(args.features, args.receipt)
    if args.mode == "calibrate":
        make_calibration(dataset, args.output)
    else:
        fit(dataset, load_calibration(args.calibration, dataset), args.output,
            objective=args.objective, updates=args.updates, seed=args.seed,
            demo_to_correction=args.demo_to_correction)
    print(json.dumps(dict(output=str(args.output), train_states=len(dataset["rows"]))))


if __name__ == "__main__":
    main()
