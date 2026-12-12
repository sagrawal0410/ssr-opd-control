#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10", "imageio-ffmpeg>=0.5", "qrcode>=8.0"]
# ///
"""Render the silent 75 s LIBERO presentation and its thumbnail from local recordings."""

import argparse
import csv
import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import qrcode
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
PAIRS = ROOT / "docs/demo/paired"
CHECK = ASSETS / "mindpi-control-20261211"
PILOT = ASSETS / "mindpi-poster-20261211"
FONT = ROOT / "live_demo/static/fonts/SourceSans3.ttf"
WIDTH, HEIGHT, FPS = 1920, 1080, 20
INK, LIGHT, BLUE = "#101317", "#F8F9FA", "#1F77B4"
MUTED, GRAY, RULE = "#505963", "#B8C1CC", "#383F47"
SKY, AMBER, WHITE = "#72C1FF", "#FFAB61", "#FFFFFF"

# Each crop is fixed across the two policies, including the last frame.
# Task, instruction, front crop (left, top, width), target (x, y, radius), caption.
TASKS = (
    (
        "object1_cream_cheese",
        "Place the cream cheese in the basket",
        (0, 33, 224),
        (157, 156, 15),
        "Both lift the box. The student on the right carries it past the basket.",
    ),
    (
        "object0_soup",
        "Put the soup can in the basket",
        (0, 23, 247),
        (192, 122, 18),
        "The left gripper comes up empty. The right one lifts the can.",
    ),
    (
        "object2_salad_dressing",
        "Put the salad dressing in the basket",
        (0, 29, 233),
        (158, 141, 25),
        "The left gripper misses the bottle. The right one carries it to the basket.",
    ),
    (
        "spatial0_bowl_between",
        "Set the black bowl on the plate",
        (0, 62, 207),
        (63, 151, 23),
        "The bowl tips at the rim on the left. On the right, it settles on the plate.",
    ),
    (
        "goal0_open_middle_drawer",
        "Open the middle drawer",
        (21, 44, 235),
        (180, 153, 20),
        "The left student pulls the drawer open. The right one moves away.",
    ),
)


def read(path):
    return json.loads(path.read_text())


with (CHECK / "fresh-250.csv").open() as table:
    FRESH = list(csv.DictReader(table))
COUNTS = read(CHECK / "counts.json")
CONTRAST = read(CHECK / "contrasts.json")["opd_vs_demos"]
STRESS = {row["mode"]: row for row in read(ASSETS / "full-system-4090/stress/stress_summary.json")}
REPLAYS = read(PILOT / "replays.json")[:2]
TOTALS = {a: sum(int(r[a]) for r in FRESH) for a in ("warm", "demos", "opd")}
assert len(FRESH) == CONTRAST["n"] == 250
assert (
    TOTALS["demos"] == CONTRAST["right_successes"] and TOTALS["opd"] == CONTRAST["left_successes"]
)
for task, *_ in TASKS:
    rows = [r for r in FRESH if r["task"] == task]
    assert len(rows) == 50
    for key in TOTALS:
        assert COUNTS[task][key] == sum(int(r[key]) for r in rows)


@lru_cache(maxsize=64)
def font(size, weight):
    face = ImageFont.truetype(str(FONT), size)
    face.set_variation_by_axes([weight])
    return face


def text(im, x, y, s, size, weight=500, color=WHITE, align="l", limit=None):
    draw = ImageDraw.Draw(im)
    face = font(size, weight)
    xy = (round(x), round(y))
    box = draw.textbbox(xy, s, font=face, anchor=align + "s")
    if (
        box[0] < 0
        or box[1] < 0
        or box[2] >= WIDTH
        or box[3] >= HEIGHT
        or (limit and box[2] - box[0] > limit)
    ):
        raise ValueError((s, box, limit))
    draw.text(xy, s, font=face, fill=color, anchor=align + "s")


def rect(im, x, y, w, h, fill):
    if round(w) > 0:
        ImageDraw.Draw(im).rectangle((x, y, x + round(w) - 1, y + h - 1), fill=fill)


def canvas(color=INK):
    return Image.new("RGB", (WIDTH, HEIGHT), color)


def ease(x):
    x = max(0, min(1, x))
    return x * x * (3 - 2 * x)


def fade_region(im, t, start, y, end, bg=INK, x=0, right=WIDTH):
    opacity = ease((t - start) / 0.42)
    if opacity < 1:
        region = im.crop((x, y, right, end))
        im.paste(Image.blend(Image.new("RGB", region.size, bg), region, opacity), (x, y))


def decode(ff, path, steps, wrist=False):
    # Preserve every native step exactly. Decode one camera at a time to bound memory.
    crop = f"crop=256:256:{256 if wrist else 0}:0"
    proc = subprocess.run(
        [
            ff,
            "-v",
            "error",
            "-i",
            str(path),
            "-an",
            "-vf",
            crop,
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    stride = 256 * 256 * 3
    if len(proc.stdout) != (steps + 1) * stride:
        raise ValueError(f"Camera length disagrees with run log for {path}")
    return [
        Image.frombytes("RGB", (256, 256), proc.stdout[i : i + stride])
        for i in range(0, len(proc.stdout), stride)
    ]


def fit(frame, size, left=0, top=0, width=256):
    height = width * size[1] / size[0]
    return frame.resize(size, Image.Resampling.LANCZOS, box=(left, top, left + width, top + height))


def chapter(im, tag, right, title):
    text(im, 84, 72, tag, 31, 680, SKY)
    text(im, 1836, 72, right, 31, 520, GRAY, "r")
    text(im, 82, 157, title, 70, 660, limit=1752)


def bookend(ff, n, closing=False):
    # The uninterrupted front view begins and the wrist view ends the film.
    source = decode(ff, PAIRS / "warmstart/opd.mp4", REPLAYS[1]["native_steps"], wrist=closing)
    base = canvas()
    text(base, 84, 100, "MIT   /   6.5940     TINYML", 32, 650, SKY)
    if closing:
        text(base, 80, 329, "Act on the Fly", 111, 690, limit=840)
        text(base, 84, 472, "Watch the paired trials", 51, 550)
        text(base, 84, 536, "or run the experiment.", 51, 550)
        qr = qrcode.QRCode(box_size=7, border=4)
        qr.add_data("https://github.com/sagrawal0410/ssr-opd-control")
        base.paste(qr.make_image().convert("RGB"), (84, 653))
        text(base, 407, 756, "Code, video and results", 33, 580, GRAY)
        text(base, 407, 825, "github.com/sagrawal0410/", 40, 565, SKY, limit=535)
        text(base, 407, 878, "ssr-opd-control", 40, 665, SKY)
    else:
        text(base, 76, 345, "Act on the Fly", 133, 690, limit=867)
        text(base, 84, 481, "Can a robot learn from", 62, 490)
        text(base, 84, 554, "its own mistakes?", 62, 490)
        text(
            base, 84, 867, "Shaurya Agrawal    Suraj Reddy    Humaid Alhuthali", 35, 570, limit=848
        )
        text(base, 84, 926, "Massachusetts Institute of Technology", 34, 460, GRAY)
    for j in range(n):
        t = j / FPS
        im = base.copy()
        idx = min(len(source) - 1, (41 if closing else 16) + j)
        im.paste(fit(source[idx], (960, 1080), 12, 0, 227), (960, 0))
        rect(im, 84, 174, round(111 * ease(t / 0.7)), 6, SKY)
        fade_region(im, t, 0.12, 390, 620, right=950)
        if not closing:
            fade_region(im, t, 0.52, 745, 980, right=950)
        if closing and n - j < 10:
            im = Image.blend(canvas(), im, ease((n - 1 - j) / 9))
        yield im


def point_out(view, roi, target, j):
    # Identify the object on the opening still. The mark fades before the grasp.
    x, y, r = target
    scale = view.width / roi[2]
    cx, cy = round((x - roi[0]) * scale), round((y - roi[1]) * scale)
    radius = round((r + 3 * (1 - ease(j / 7))) * scale)
    marked = view.copy()
    draw = ImageDraw.Draw(marked)
    for dx in (-1, 1):
        for dy in (-1, 1):
            a, b = cx + dx * radius, cy + dy * radius
            line = [(a - 17 * dx, b), (a, b), (a, b - 17 * dy)]
            draw.line(line, INK, 7)
            draw.line(line, WHITE, 4)
    return Image.blend(marked, view, ease((j - 11) / 7))


def pair(ff, n, index=None):
    warm = index is None
    if warm:
        task, seed = "warmstart", REPLAYS[0]["seed"]
        assert seed == REPLAYS[1]["seed"] and [m["success"] for m in REPLAYS] == [False, True]
        steps = [m["native_steps"] for m in REPLAYS]
        names = ["Two demonstrations", "After two rounds"]
        arms = ("warm", "opd")
        title, roi = "Same start, different outcome", (0, 33, 224)
        target = (158, 156, 15)
        note = "The first student misses the box. The updated student places it in the basket."
        tag = "BEFORE AND AFTER     /     CREAM CHEESE"
    else:
        task, title, roi, target, note = TASKS[index]
        row = next(r for r in FRESH if r["task"] == task and r["demos"] != r["opd"])
        seed = row["seed"]
        arms = ("demos", "opd")
        steps = [int(row[a + "_steps"]) for a in arms]
        names = ["Demos only", "Demos + OPD"]
        tag = f"PAIRED TRIAL     {index + 1:02d} / 05"
    outcomes = [m["success"] for m in REPLAYS] if warm else [bool(int(row[a])) for a in arms]
    assert steps[outcomes.index(True)] < steps[outcomes.index(False)]
    clips = [decode(ff, PAIRS / task / (a + ".mp4"), steps[k]) for k, a in enumerate(arms)]
    base = canvas()
    chapter(base, tag, f"LIBERO     /     START {seed}     /     STUDENT ONLY", title)
    xcoords = (84, 978)
    for k, x in enumerate(xcoords):
        text(base, x, 235, names[k], 44, 630, SKY if k else WHITE)
        if not warm:
            score = COUNTS[task][arms[k]]
            text(
                base,
                x,
                1014,
                f"{names[k]}     /     {score} of 50 starts solved",
                33,
                540,
                SKY if k else GRAY,
            )
    if warm:
        text(
            base,
            84,
            1013,
            "MindPI provided more demonstrations and corrections during training.",
            34,
            450,
            GRAY,
        )
    # Retain a common simulation clock. After the first success, cut both lanes
    # to their actual final frames. Never present the edit as real-time playback.
    cut = n - (38 if warm else 32)
    for j in range(n):
        im = base.copy()
        for k, x in enumerate(xcoords):
            step = steps[k] if j >= cut else round((min(steps) - 1) * max(j - 7, 0) / (cut - 8))
            view = fit(clips[k][step], (858, 624), *roi)
            if j < 18:
                view = point_out(view, roi, target, j)
            im.paste(view, (x, 263))
            if j < cut:
                status, color = f"Step {step:03d}", GRAY
            else:
                label = "Success" if outcomes[k] else "Timeout"
                status = f"{label}   /   Step {step}"
                color = SKY if outcomes[k] else AMBER
            text(im, x + 858, 234, status, 35, 640, color, "r", limit=434)
            rect(im, x, 887, 858, 4, RULE)
            rect(im, x, 887, 858 * min(1, j / cut), 4, color)
        text(im, 84, 953, note, 40, 530, limit=1752)
        fade_region(im, j / FPS, 0.55, 898, 973)
        yield im


def method(ff, n):
    clip = decode(ff, PAIRS / "warmstart/opd.mp4", REPLAYS[1]["native_steps"], wrist=True)
    base = canvas()
    text(base, 84, 83, "ON-POLICY DISTILLATION   /   OPD", 32, 680, SKY)
    text(base, 81, 207, "How the student learns", 76, 665, limit=940)
    items = [
        ("01", "Find uncertain actions", "Laplace uncertainty flags states in failed trials."),
        ("02", "Query the MindPI teacher", "Fit the action head to two teacher samples per state."),
        ("03", "Test before switching", "Require two more successes on 20 matched starts."),
    ]
    for i, (num, title, desc) in enumerate(items):
        y = 354 + 218 * i
        rect(base, 84, y - 75, 913, 2, RULE)
        text(base, 84, y, num, 38, 610, SKY)
        text(base, 157, y, title, 51, 630, limit=820)
        text(base, 157, y + 65, desc, 35, 480, GRAY, limit=856)
    text(base, 84, 1000, "Frozen SmolVLM2-2.2B encoder", 34, 560, GRAY)
    text(base, 1064, 1000, "WRIST CAMERA    /    STUDENT REPLAY", 29, 620, GRAY)
    for j in range(n):
        im = base.copy()
        im.paste(
            fit(clip[round((len(clip) - 1) * j / (n - 1))], (772, 856), 12, 0, 230), (1064, 83)
        )
        for i, start in enumerate((0.25, 2.8, 5.6)):
            fade_region(im, j / FPS, start, 271 + 218 * i, 468 + 218 * i, right=1030)
        yield im


def plot(ff, n, stress=False):
    base = canvas(LIGHT)
    if stress:
        label = "SYSTEMS TEST     /     RTX 4090"
        title = "Can training share the control GPU?"
        sub = "Decisions exceeding the 100 ms deadline"
        keys = ["unscheduled", "scheduled", "solo"]
        values = [100 * STRESS[k]["miss_fraction"] for k in keys]
        names = ["Unscheduled training", "Scheduled training", "Inference alone"]
        colors = ["#CA5C0B", BLUE, "#737A83"]
        limit = 50
        rate = STRESS["scheduled"]["updates_per_hour"] / STRESS["unscheduled"]["updates_per_hour"]
        takeaway = (
            f"Scheduling cut misses nearly ninefold and kept {rate:.0%} of training throughput."
        )
        foot = "Separate replay test with archived observations and recorded PEAR delays."
    else:
        label = "EVALUATION     /     250 FRESH STARTS"
        title = "The student learned. Did corrections help?"
        sub = "Unassisted success across five tasks"
        keys = ["warm", "demos", "opd"]
        values = [100 * TOTALS[k] / len(FRESH) for k in keys]
        names = ["Two demos per task", "Demos only", "Demos + OPD"]
        colors = ["#858C94", "#414950", BLUE]
        limit = 60
        lo, hi = CONTRAST["cluster_ci95_pp"]
        takeaway = "We found no clear advantage over additional demonstrations."
        foot = (
            f"OPD vs. demos only     {CONTRAST['delta_pp']:+.1f} percentage points"
            f"      /      95% interval   {lo:+.1f} to {hi:+.1f} points"
        ).replace("-", "−")
    text(base, 84, 83, label, 32, 680, BLUE)
    text(base, 81, 207, title, 77, 670, INK, limit=1760)
    text(base, 84, 292, sub, 45, 480, MUTED)
    x0, width = 576, 1050
    for tick in range(0, limit + 1, 10):
        x = x0 + int(tick / limit * width)
        rect(base, x, 395, 2, 365, "#CCD1D6" if tick else "#555F68")
        text(base, x, 373, f"{tick}%", 31, 520, MUTED, "m")
    rect(base, 84, 830, 1752, 2, "#BFC6CD")
    text(base, 84, 919, takeaway, 48, 625, INK, limit=1752)
    text(base, 84, 997, foot, 36, 480, MUTED, limit=1752)
    for j in range(n):
        im = base.copy()
        t = j / FPS
        for i, (name, v, color) in enumerate(zip(names, values, colors)):
            y = 427 + 121 * i
            text(im, 84, y + 47, name, 43, 590, INK, limit=478)
            p = ease((t - 0.21 * i) / 0.81)
            rect(im, x0, y, v / limit * width * p, 58, color)
            text(
                im,
                1836,
                y + 47,
                f"{v:.1f}%",
                55,
                665,
                color if i == keys.index("scheduled" if stress else "opd") else INK,
                "r",
            )
            fade_region(im, t, 0.25 + 0.21 * i, y - 10, y + 70, LIGHT, x=1640)
        fade_region(im, t, 1.4, 850, 1040, LIGHT)
        yield im


def budget(ff, n):
    base = canvas()
    text(base, 84, 85, "MINDPI     /     MATCHED LABEL BUDGET", 32, 680, SKY)
    text(base, 81, 226, "How should we spend the next 57 labels?", 79, 665, limit=1755)
    text(base, 84, 319, "Both training pools share 242 demonstration labels.", 46, 460, GRAY)
    for k, (arm, extra, color) in enumerate(
        [
            ("Demos only", "57 more demonstration labels", WHITE),
            ("Demos + OPD", "57 corrections on student states", SKY),
        ]
    ):
        y = 490 + 193 * k
        text(base, 84, y, arm, 50, 635, color)
        text(base, 1836, y, extra, 45, 545, color, "r")
        rect(base, 84, y + 42, 1418, 25, "#697581")
    text(
        base,
        84,
        936,
        "Each clip shows the first start where one student succeeds and the other fails.",
        44,
        520,
    )
    for j in range(n):
        im = base.copy()
        for k, color in enumerate((WHITE, SKY)):
            rect(im, 1508, 532 + k * 193, 328 * ease((j / FPS - 0.5 - 0.4 * k) / 0.7), 25, color)
        fade_region(im, j / FPS, 1.75, 830, 1000)
        yield im


def scenes():
    yield 5, bookend
    yield 7, pair
    yield 9, method
    yield 6, lambda ff, n: plot(ff, n, stress=True)
    yield 5, budget
    for i in range(len(TASKS)):
        yield 6, lambda ff, n, i=i: pair(ff, n, i)
    yield 9, plot
    yield 4, lambda ff, n: bookend(ff, n, closing=True)


def render(ff, output, preview):
    output.parent.mkdir(parents=True, exist_ok=True)
    args = [
        ff,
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
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-threads",
        "5",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=Act on the Fly | MIT 6.5940",
        str(output),
    ]
    frames = 0
    with subprocess.Popen(args, stdin=subprocess.PIPE) as writer:
        for seconds, fn in scenes():
            print(f"{frames / FPS:5g} s", flush=True)
            start = frames
            for im in fn(ff, seconds * FPS):
                if preview and frames == 58:
                    preview.parent.mkdir(parents=True, exist_ok=True)
                    im.save(preview, quality=93, subsampling=0)
                writer.stdin.write(im.tobytes())
                frames += 1
            if frames - start != seconds * FPS:
                raise RuntimeError("Incomplete scene")
        writer.stdin.close()
        if writer.wait() or frames != 75 * FPS:
            raise RuntimeError("Incomplete film")
    print(output, frames, "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/act-on-the-fly.mp4")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    if not args.ffmpeg:
        import imageio_ffmpeg

        args.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    render(args.ffmpeg, args.out, args.preview)
