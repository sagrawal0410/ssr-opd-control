#!/usr/bin/env python3
"""Replay the recorded December 3 poster dashboard offline. No model or GPU required."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from live_demo.server import STATIC, Handler  # noqa: E402

ARCHIVE = ROOT / "docs/assets/live-demo-rehearsal-20261203-fresh/dashboard"


def recording(folder: Path) -> tuple[list[dict], dict[str, Path]]:
    """Only expose events between run_start and run_end and their referenced clips."""
    with (folder / "events.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    starts = [i for i, row in enumerate(rows) if row["type"] == "run_start"]
    ends = [i for i, row in enumerate(rows) if row["type"] == "run_end"]
    if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
        raise ValueError("Expected one complete rehearsal")
    events = rows[starts[0] : ends[0] + 1]
    if events[0].get("simulated") is not False or events[0].get("run_id") != "live_demo_1a33941":
        raise ValueError("Expected the recorded December 3 poster rehearsal")
    videos = {}
    for prev, event in zip(events, events[1:]):
        if event["seq"] != prev["seq"] + 1 or event["rx"] < prev["rx"]:
            raise ValueError("Missing or out-of-order events in rehearsal")
        if event["type"] == "video":
            url = event["url"]
            name = Path(url).name
            if url != f"/videos/{name}" or not name.endswith(".mp4"):
                raise ValueError("Unexpected recording path")
            path = folder / "videos" / name
            with path.open("rb") as video:
                if video.read(8)[4:] != b"ftyp":
                    raise ValueError(f"Expected a local MP4 at {path}")
            videos[url] = path
    if len(videos) != 6 or not any(e["type"] == "deployed" for e in events):
        raise ValueError("Incomplete poster rehearsal")
    return events, videos


def dashboard() -> tuple[bytes, bytes]:
    """Reuse the live charts, replacing their SSE startup with the local playback controls."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    charts, marker, _ = app.partition("// ?once loads")
    if not marker:
        raise ValueError("The live dashboard startup changed. Update the replay entry point.")
    html = (
        html.replace("· live run", "· poster replay")
        .replace("</head>", '<link rel="stylesheet" href="/static/replay.css">\n</head>')
        .replace("40 held-out test episodes", "20 gate and 20 report episodes")
        .replace("Earlier rollouts", "Recorded rollouts")
        .replace("muted autoplay loop", "controls muted autoplay loop")
    )
    charts = charts.replace("held-out test episodes", "gate and report episodes")
    replay = (STATIC / "replay.js").read_text(encoding="utf-8")
    return html.encode(), (charts + "\n" + replay).encode()


def replay_handler():
    """Use the live server's byte-range support without opening an appendable event store."""
    events, videos = recording(ARCHIVE)
    html, js = dashboard()
    assets = {
        "/static/" + name: STATIC / name
        for name in ("style.css", "replay.css", "fonts/SourceSans3.ttf")
    }
    for path in assets.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    summary = {"ok": True, "replay": True, "events": len(events), "videos": len(videos)}

    class Replay(Handler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                return self._send(200, html, "text/html; charset=utf-8")
            if path == "/static/app.js":
                return self._send(200, js, "text/javascript; charset=utf-8")
            if path == "/api/events":
                return self._json(200, {"events": events})
            if path == "/api/health":
                return self._json(200, summary)
            if path in videos:
                return self._file(videos[path], ranged=True)
            return self._file(assets.get(path))

        def do_POST(self):
            self.close_connection = True
            self._json(405, {"error": "Read-only recording"})

    print(f"Verified poster replay with {len(events):,} session events and {len(videos)} clips.")
    return Replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the recording and exit")
    parser.add_argument("--no-open", action="store_true", help="Skip opening a browser")
    parser.add_argument("--port", type=int, default=0, help="Local port (default: auto-select)")
    args = parser.parse_args()
    try:
        handler = replay_handler()
        if args.check:
            return
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"Recorded replay at {url}  Press Ctrl+C to stop.", flush=True)
            if not args.no_open:
                webbrowser.open(url)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (KeyError, OSError, OverflowError, ValueError) as exc:
        parser.exit(1, f"Cannot start the poster replay. {exc}\n")


if __name__ == "__main__":
    main()
