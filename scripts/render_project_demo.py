#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10", "imageio-ffmpeg>=0.5"]
# ///
"""Build a captioned poster demonstration using the archived LIBERO recordings."""

import argparse
import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
REHEARSAL = ASSETS / "live-demo-rehearsal-20261203-fresh"
MIND = ASSETS / "mindpi-poster-20261211"
CHECK = ASSETS / "mindpi-control-20261211"
FONT = ROOT / "live_demo/static/fonts/SourceSans3.ttf"
WIDTH, HEIGHT, FPS = 1600, 900, 20
INK, BLACK, SEA, MINT = "#14282F", "#0C1E25", "#006D70", "#8AE1CA"
PAPER, DIM, LINE = "#FBF9F4", "#52686D", "#DDE4E0"
GOLD, ORANGE, BLUE, WHITE = "#F4B322", "#AF452F", "#406B8F", "#FFFFFF"
CLIPS = REHEARSAL / "dashboard/videos"
SOLVED, FAILED = CLIPS / "trial-30-5.mp4", CLIPS / "trial-1186.mp4"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


ROUNDS = [json.loads(x) for x in (REHEARSAL / "receipts/rounds.jsonl").read_text().splitlines()]
FIRST, LAST = ROUNDS[0], ROUNDS[-1]
STRESS = {x["mode"]: x for x in read(ASSETS / "full-system-4090/stress/stress_summary.json")}
CNT = read(CHECK / "counts.json")
COMPARE = read(CHECK / "contrasts.json")["opd_vs_demos"]
REPLAYS = read(MIND / "replays.json")


@lru_cache(maxsize=None)
def font(size, weight):
    face = ImageFont.truetype(str(FONT), size)
    face.set_variation_by_axes([weight])
    return face


def label(frame, x, y, text, size, weight=600, color=INK, *, anchor="ls", limit=None):
    draw = ImageDraw.Draw(frame)
    face = font(size, weight)
    box = draw.textbbox((x, y), text, font=face, anchor=anchor)
    if box[0] < 0 or box[2] >= WIDTH or box[1] < 0 or box[3] >= HEIGHT:
        raise ValueError((text, box))
    if limit and box[2] - box[0] > limit:
        raise ValueError((text, box, limit))
    draw.text((x, y), text, font=face, anchor=anchor, fill=color)


def rect(frame, x, y, w, h, color):
    if w > 0 and h > 0:
        ImageDraw.Draw(frame).rectangle((x, y, x + w - 1, y + h - 1), fill=color)


def rise(t):
    return 1 - (1 - min(1, max(0, t))) ** 3


def page(kicker, title, note, dark=False):
    img = Image.new("RGB", (WIDTH, HEIGHT), INK if dark else PAPER)
    for i in range(3):
        rect(img, 60 + 12 * i, 54 - i * 7, 8, 14 + 7 * i, GOLD if dark else SEA)
    label(img, 112, 67, "ACT ON THE FLY", 29, 780, WHITE if dark else INK)
    label(img, 1540, 67, kicker, 28, 670, MINT if dark else SEA, anchor="rs")
    label(img, 58, 157, title, 69, 730, WHITE if dark else INK, limit=1490)
    rect(img, 60, 790, 1480, 2, DIM if dark else LINE)
    label(img, 60, 850, note, 35, 520, WHITE if dark else INK, limit=1480)
    return img


def frames(ffmpeg, path, size, count, *, speed=1, paired=True, offset=0):
    # The MindPI sources include captions. Use their two camera rectangles only.
    crop = "crop=1024:512:32:136," if path.parent == MIND else ""
    if not paired:
        crop += "crop=512:512:0:0,"
    width = size * (2 if paired else 1)
    vf = f"{crop}setpts=PTS/{speed},fps={FPS},scale={width}:{size}:flags=lanczos"
    command = [
        ffmpeg,
        "-loglevel",
        "error",
        "-ss",
        str(offset),
        "-i",
        str(path),
        "-vf",
        vf,
        "-an",
        "-frames:v",
        str(count),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    nbytes = width * size * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        image = None
        for _ in range(count):
            buf = proc.stdout.read(nbytes)
            if buf:
                image = Image.frombytes("RGB", (width, size), buf)
            if image is None:
                raise ValueError(f"No frames from {path}")
            # Hold the terminal frame once a trajectory ends.
            yield image
        if proc.wait():
            raise RuntimeError(f"Could not decode {path}")


def intro(ff, n, outro=False):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), INK)
    rect(canvas, 0, 0, 12, HEIGHT, GOLD)
    label(canvas, 76, 104, "MIT  6.5940      /      TINYML", 32, 720, MINT)
    label(canvas, 72, 321, "Act on the Fly", 113, 760, WHITE, limit=708)
    lines = (
        ["Replay the poster demo", "and train a student head."]
        if outro
        else ["Can a robot learn from", "its own mistakes?"]
    )
    for i, line in enumerate(lines):
        label(canvas, 76, 445 + i * 67, line, 60, 520, WHITE, limit=710)
    label(canvas, 76, 733, "LIBERO SIMULATION    /    RTX 4090", 29, 710, GOLD)
    detail = (
        "github.com/sagrawal0410/ssr-opd-control"
        if outro
        else "SmolVLM2-2.2B   ·   Student-only rollout"
    )
    label(canvas, 76, 790, detail, 35, 480, WHITE, limit=705)
    for j, view in enumerate(frames(ff, SOLVED, 766, n, paired=False, offset=0.5 if outro else 0)):
        img = canvas.copy()
        img.paste(view, (807, 67))
        rect(img, 76, 365, int(135 * rise(j / 20)), 7, GOLD)
        yield img


def practice(ff, n, solved=False):
    if solved:
        img = page(
            "PEAR   /   POSTER REHEARSAL",
            "The new student places the box",
            "The student solved 16 of 20 report starts without teacher assistance.",
        )
        info = [("REPORT", "Start 30"), ("POLICY", "Round 1"), ("RESULT", "Success")]
    else:
        img = page(
            "PEAR   /   POSTER REHEARSAL   /   2× REPLAY",
            "A grasp can still end in failure",
            "The robot lifts the cream cheese but tips the basket. It runs out of time.",
        )
        info = [("PRACTICE", "Start 1186"), ("POLICY", "Warm start"), ("BATCH", "1 of 8 solved")]
    for x, title in [(60, "Scene camera"), (623, "Wrist camera")]:
        label(img, x, 217, title, 34, 650)
    for i, (key, value) in enumerate(info):
        label(img, 1222, 310 + 150 * i, key, 27, 730, DIM)
        label(img, 1222, 367 + 150 * i, value, 48, 720, SEA if solved else INK, limit=320)
    path = SOLVED if solved else FAILED
    for video in frames(ff, path, 540, n, speed=1 if solved else 2):
        scene = img.copy()
        scene.paste(video.crop((0, 0, 540, 540)), (60, 235))
        scene.paste(video.crop((540, 0, 1080, 540)), (623, 235))
        yield scene


def learn(n):
    img = page(
        "PEAR-27B TEACHER   /   ROUND 1",
        "Ask the teacher about uncertain actions",
        "We freeze the vision-language model and train its action head on both sources.",
        True,
    )
    nd, nc = FIRST["pool_demo_states"], FIRST["pool_corrections"]
    label(img, 60, 264, "Laplace uncertainty ranks the states the student visited.", 44, 500, WHITE)
    label(img, 60, 414, f"{nd} demonstration states", 48, 710, MINT)
    label(img, 1176, 414, f"{nc} corrections", 48, 710, GOLD)
    label(img, 60, 635, "On-policy distillation", 45, 720, WHITE)
    label(
        img,
        60,
        696,
        "PEAR gives two action samples per correction. The head learns to assign",
        38,
        440,
        WHITE,
    )
    label(img, 60, 741, "higher probability to those actions.", 38, 440, WHITE)
    for j in range(n):
        scene = img.copy()
        for i in range(nd + nc):
            f = rise((j - i * 1.25 - (28 if i >= nd else 0)) / 14)
            rect(scene, 60 + 62 * i, 542 - int(f * 92), 52, int(f * 92), MINT if i < nd else GOLD)
        yield scene


def gates(n):
    img = page(
        "PEAR   /   CLOSED-LOOP GATE",
        "Test the new heads before switching",
        "A candidate needs at least two more successes on the same 20 simulated starts.",
    )
    charts = []
    for i, row in enumerate([FIRST, LAST]):
        x = 60 + 773 * i
        cs = row["gate"]["candidates"]
        good = row["gate"]["deploy"]
        label(img, x, 272, f"Round {row['round']}", 50, 730)
        label(
            img,
            x + 686,
            271,
            "SWITCH" if good else "KEEP CURRENT",
            32,
            750,
            SEA if good else ORANGE,
            anchor="rs",
        )
        for k, (name, score) in enumerate(
            zip(
                ["Current", "400 updates", "1,600 updates"],
                [cs[0]["current"], *(c["successes"] for c in cs)],
                strict=True,
            )
        ):
            y = 354 + k * 143
            color = (
                SEA
                if score == FIRST["gate"]["candidates"][1]["successes"]
                else (ORANGE if i else DIM)
            )
            label(img, x, y, name, 35, 550, INK)
            label(img, x + 686, y, f"{score} / 20", 39, 740, color, anchor="rs")
            for m in range(20):
                rect(img, x + 35 * m, y + 23, 24, 41, LINE)
            charts.append((x, y + 23, score, color, i * 2.5 + k * 0.3))
    for j in range(n):
        scene = img.copy()
        for x, y, score, color, delay in charts:
            for m in range(round(score * rise((j / FPS - delay) / 1.35))):
                rect(scene, x + 35 * m, y, 24, 41, color)
        yield scene


def stress(n):
    img = page(
        "RTX 4090   /   SEPARATE REPLAY TEST",
        "Can training share the control GPU?",
        "We replayed logged observations and teacher delays on a desktop RTX 4090.",
    )
    label(img, 60, 244, "Decisions that missed the 100 ms deadline", 42, 530, DIM)
    label(img, 477, 299, "0%", 25, 640, DIM)
    label(img, 1330, 299, "50%", 25, 640, DIM, anchor="rs")
    data = [
        ("unscheduled", "Unscheduled GPU", ORANGE),
        ("scheduled", "ResourceGate", SEA),
        ("solo", "Inference alone", BLUE),
    ]
    for i, (mode, name, color) in enumerate(data):
        y = 352 + i * 117
        label(img, 60, y, name, 37, 620)
        rect(img, 477, y - 34, 853, 40, LINE)
        label(img, 1540, y, f"{STRESS[mode]['miss_fraction']:.1%}", 48, 750, color, anchor="rs")
    label(
        img,
        60,
        716,
        "Scheduling cut misses nearly ninefold and kept 90% of the update rate.",
        42,
        660,
        SEA,
        limit=1480,
    )
    for j in range(n):
        scene = img.copy()
        for i, (mode, _, color) in enumerate(data):
            value = STRESS[mode]["miss_fraction"]
            rect(
                scene,
                477,
                318 + i * 117,
                round(853 * value * rise((j / FPS - i * 0.4) / 1.4) / 0.5),
                40,
                color,
            )
        yield scene


def paired_rollout(ff, n, lost=False):
    stem, subject = (
        ("salad-dressing", "Salad dressing") if lost else ("cream-cheese", "Cream cheese")
    )
    meta = REPLAYS[2:] if lost else REPLAYS[:2]
    result = (
        "A previous success turns into a timeout." if lost else "The deployed student succeeds."
    )
    img = page(
        "MINDPI TEACHER   /   MATCHED ROLLOUTS   /   2× REPLAY",
        f"{subject} into the basket",
        f"Same start {meta[0]['seed']} in both views. {result}",
    )
    for x, name in [(122, "Warm start"), (882, "After distillation")]:
        label(img, x, 216, name, 36, 700)
    for j, views in enumerate(frames(ff, MIND / f"{stem}.mp4", 542, n, speed=2)):
        scene = img.copy()
        for k, x in enumerate((122, 882)):
            v = meta[k]
            scene.paste(views.crop((542 * k, 0, 542 * (k + 1), 542)), (x, 232))
            if j * 2 >= v["native_steps"] - 1:
                result, c = ("Success", SEA) if v["success"] else ("Timeout", ORANGE)
                label(
                    scene,
                    x + 542,
                    216,
                    f"{result}  ·  step {v['native_steps']}",
                    28,
                    720,
                    c,
                    anchor="rs",
                )
                rect(scene, x, 768, 542, 6, c)
        yield scene


def results(n):
    img = page(
        "MINDPI TEACHER   /   FIVE LIBERO TASKS",
        "Did on-policy corrections help?",
        "The student improved. Extra demonstrations alone performed similarly.",
        True,
    )
    label(
        img, 60, 232, "Student-only success on 250 fresh starts   ·   50 per task", 38, 500, WHITE
    )
    values = []
    for i, (key, tag, col) in enumerate(
        [
            ("warm", "Two demos per task", "#AABDC2"),
            ("demos", "More demos only", GOLD),
            ("opd", "Demos + corrections", MINT),
        ]
    ):
        count = sum(task[key] for task in CNT.values())
        y = 352 + i * 122
        values.append((y, count, col))
        rect(img, 469, y - 38, 736, 44, BLACK)
        label(img, 60, y, tag, 38, 610, WHITE)
        label(img, 1250, y, f"{count} / 250", 32, 520, WHITE)
        label(img, 1540, y, f"{count / 250:.1%}", 51, 770, col, anchor="rs")
    low, high = COMPARE["cluster_ci95_pp"]
    interval = f"95% interval  {low:+.1f} to {high:+.1f}".replace("-", "−")
    label(
        img,
        60,
        720,
        f"Matched label budget      {COMPARE['delta_pp']:+.1f} percentage points"
        f"      /      {interval}",
        39,
        630,
        MINT,
        limit=1478,
    )
    for j in range(n):
        scene = img.copy()
        for i, (y, count, col) in enumerate(values):
            rect(
                scene,
                469,
                y - 38,
                round(736 * count * rise((j / FPS - i * 0.7) / 1.4) / 250),
                44,
                col,
            )
        yield scene


def render(ffmpeg, output):
    scenes = [
        (6, intro),
        (8, practice),
        (7, lambda _, n: learn(n)),
        (8, lambda _, n: gates(n)),
        (7, lambda ff, n: practice(ff, n, True)),
        (7, lambda _, n: stress(n)),
        (9, paired_rollout),
        (9, lambda ff, n: paired_rollout(ff, n, True)),
        (9, lambda _, n: results(n)),
        (5, lambda ff, n: intro(ff, n, True)),
    ]
    total = FPS * sum(s for s, _ in scenes)
    output.parent.mkdir(parents=True, exist_ok=True)
    args = [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    idx = 0
    with subprocess.Popen(args, stdin=subprocess.PIPE) as writer:
        for seconds, fn in scenes:
            print(f"{idx / FPS:5g} s", flush=True)
            for frame in fn(ffmpeg, FPS * seconds):
                idx += 1
                rect(frame, 0, HEIGHT - 7, round(WIDTH * idx / total), 7, GOLD)
                writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        if writer.wait() or idx != total:
            raise RuntimeError("Incomplete video")
    print(output, idx, "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/act-on-the-fly.mp4")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    if not args.ffmpeg:
        import imageio_ffmpeg

        args.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    render(args.ffmpeg, args.out)
