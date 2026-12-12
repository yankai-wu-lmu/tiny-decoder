"""Progress reporting for long experiment runs: writes one JSON that a


Usage:
    prog = Progress(Path("bench_progress.json"), stage="d=512 scaling",
                    runs_total=9, remaining_stages_minutes=135)
    prog.start_run("induction · Random · seed 0", total_steps=3000)
    for step in range(steps):
        ...
        if step % 100 == 0:
            prog.update(step)
    prog.finish_run()
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


class Progress:
    def __init__(self, path: Path, stage: str, runs_total: int,
                 remaining_stages_minutes: float = 0.0):
        self.path = Path(path)
        self.stage = stage
        self.runs_total = runs_total
        self.runs_done = 0
        self.remaining_stages_minutes = remaining_stages_minutes
        self.run_label = ""
        self.step = 0
        self.total_steps = 0
        self._run_t0 = time.perf_counter()
        self._stage_t0 = time.perf_counter()

    # ---- internal ----
    def _write(self) -> None:
        elapsed = time.perf_counter() - self._stage_t0
        # ETA of the current run
        run_eta = 0.0
        if self.total_steps and self.step > 0:
            per_step = (time.perf_counter() - self._run_t0) / max(1, self.step)
            run_eta = per_step * (self.total_steps - self.step)
        # ETA of the remaining runs in this stage (mean duration so far)
        avg_run = elapsed / self.runs_done if self.runs_done else run_eta or 60
        stage_eta = run_eta + avg_run * max(0, self.runs_total - self.runs_done - 1)
        data = {
            "stage": self.stage,
            "run_label": self.run_label,
            "step": self.step,
            "total_steps": self.total_steps,
            "runs_done": self.runs_done,
            "runs_total": self.runs_total,
            "stage_elapsed": round(elapsed, 1),
            "stage_eta": round(stage_eta, 1),
            "overall_eta": round(stage_eta + self.remaining_stages_minutes * 60, 1),
            "updated": time.strftime("%H:%M:%S"),
            "done": False,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    # ---- public ----
    def start_run(self, label: str, total_steps: int) -> None:
        self.run_label = label
        self.total_steps = total_steps
        self.step = 0
        self._run_t0 = time.perf_counter()
        self._write()

    def update(self, step: int) -> None:
        self.step = step
        self._write()

    def finish_run(self) -> None:
        self.runs_done += 1
        self.step = self.total_steps
        self._write()

    def finish(self) -> None:
        done_path = self.path.parent / "bench_completed.json"
        try:
            done = json.loads(done_path.read_text(encoding="utf-8")) if done_path.exists() else []
        except Exception:
            done = []
        if self.stage not in done:
            done.append(self.stage)
        done_path.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
        data = {
            "stage": self.stage, "run_label": "", "step": 1, "total_steps": 1,
            "runs_done": self.runs_total, "runs_total": self.runs_total,
            "stage_elapsed": round(time.perf_counter() - self._stage_t0, 1),
            "stage_eta": 0, "overall_eta": self.remaining_stages_minutes * 60,
            "updated": time.strftime("%H:%M:%S"), "done": True,
        }
        self.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def fmt(seconds: float) -> str:
    m, s = divmod(int(max(0, seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"
