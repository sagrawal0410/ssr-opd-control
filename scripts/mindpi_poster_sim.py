#!/usr/bin/env python3
"""Drop-in MindPI simulator. Skip only unobserved RGB renders between chunk boundaries."""
from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import run_mindpi_multitask_opd as native


class PosterSimulation(native.MultiSuiteSimulation):
    """Use the original physics, termination, proprioception, traces and video path."""

    def step(self, actions):
        if self.writer is not None or len(actions) <= 1:
            return super().step(actions)
        sim = self.env.scene.sim
        render = sim.render
        self._boundary = min(self.steps + len(actions), self.horizon)
        self._snapshots = {}

        def chunk_render(*args, **kwargs):
            if self.steps + 1 >= self._boundary:
                return render(*args, **kwargs)
            # Robosuite samples within (not necessarily at the end of) a native
            # step. Preserve that instant in case success ends the chunk early.
            data = sim.data._data
            if data.time not in self._snapshots:
                self._snapshots.clear()
                self._snapshots[data.time] = copy.copy(data)
            return self.env._noop_render(*args, **kwargs)

        sim.render = chunk_render
        try:
            return super().step(actions)
        finally:
            sim.render = render
            self._snapshots.clear()

    def result(self, trace=None):
        if trace and self.writer is None and self.steps < getattr(self, "_boundary", 0):
            # Early termination. Bind the renderer only to the camera-time copy.
            # The simulation's actual MjData is never swapped or modified.
            scene = self.env.scene
            context = scene.sim._render_context_offscreen
            original = context.data
            self._boundary = self.steps
            try:
                context.data = SimpleNamespace(_data=next(iter(self._snapshots.values())))
                for key in ("agentview_image", "robot0_eye_in_hand_image"):
                    self.observation[key] = scene.env._observables[key]._sensor({})
            finally:
                context.data = original
        return super().result(trace)


class PosterClient(native.SimClient):
    def __init__(self, native_python: str, pear_root: str, log_path: Path):
        from smolvla_libero_baseline import simulator_environment

        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = simulator_environment({
            "native_python": native_python,
            "pear_root": pear_root,
            "repository_root": str(native.ROOT),
        })
        env["PYTHONPATH"] += os.pathsep + str(native.ROOT / "scripts")
        Path(env["XDG_RUNTIME_DIR"]).mkdir(mode=0o700, parents=True, exist_ok=True)
        self.log = log_path.open("wb")
        try:
            self.proc = subprocess.Popen(
                [native_python, str(Path(__file__).resolve()), "sim-worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env,
            )
        except BaseException:
            self.log.close()
            raise


if __name__ == "__main__":
    if sys.argv[1:] != ["sim-worker"]:
        raise SystemExit("Usage: mindpi_poster_sim.py sim-worker")
    native.MultiSuiteSimulation = PosterSimulation
    native.sim_worker()
