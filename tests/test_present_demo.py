"""Checks for the offline poster rehearsal. No training dependencies required."""

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path

from scripts import present_demo as demo


class PosterReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = demo.ThreadingHTTPServer(("127.0.0.1", 0), demo.replay_handler())
        cls.address = server.server_address
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(thread.join, 1)
        cls.addClassCleanup(server.shutdown)

    def fetch(self, path, method="GET", status=200, **headers):
        conn = HTTPConnection(*self.address, timeout=5)
        try:
            conn.request(method, path, headers=headers)
            response = conn.getresponse()
            self.assertEqual(response.status, status, path)
            return response.read()
        finally:
            conn.close()

    def test_real_recording_and_all_streamable_clips(self):
        rows = json.loads(self.fetch("/api/events"))["events"]
        self.assertEqual(rows[0]["type"], "run_start")
        self.assertFalse(rows[0]["simulated"])
        self.assertEqual(rows[-1]["type"], "run_end")
        self.assertEqual(rows[0]["baseline"]["succ"], 10)
        (deploy,) = (e for e in rows if e["type"] == "deployed")
        self.assertEqual((deploy["val"], deploy["report"]), ([15, 20], [16, 20]))
        videos = [e["url"] for e in rows if e["type"] == "video"]
        self.assertEqual(len(videos), 6)
        for url in videos:
            self.assertEqual(self.fetch(url, "HEAD"), b"")
            self.assertEqual(self.fetch(url, status=206, Range="bytes=4-7"), b"ftyp")

    def test_read_only_dashboard(self):
        self.assertIn(b"poster replay", self.fetch("/"))
        self.assertNotIn(b"held-out test", self.fetch("/"))
        for path in ("style.css", "replay.css", "fonts/SourceSans3.ttf"):
            self.assertTrue(self.fetch("/static/" + path))
        app = self.fetch("/static/app.js")
        self.assertIn(b"replayPoster()", app)
        self.assertNotIn(b"else connect();", app)
        for path in ("/api/events", "/api/video"):
            self.fetch(path, "POST", 405)
        for path in ("/api/stream", "/videos/../events.jsonl", "/static/../server.py"):
            self.fetch(path, status=404)

    def test_check_works_outside_checkout(self):
        with tempfile.TemporaryDirectory() as cwd:
            run = subprocess.run(
                [sys.executable, "-I", demo.__file__, "--check"],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
        self.assertIn("6 clips", run.stdout)

    def test_rejects_simulated_feed(self):
        with tempfile.TemporaryDirectory() as cwd:
            (Path(cwd) / "events.jsonl").write_text(
                '{"type":"run_start","simulated":true}\n{"type":"run_end"}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "recorded"):
                demo.recording(Path(cwd))
