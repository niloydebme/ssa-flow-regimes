"""Progress of a long run, written as one status line to progress_<label>.txt in the repository root."""
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Progress:
    def __init__(self, label, total):
        self.label, self.total, self.done, self.t0 = label, total, 0, time.time()
        job = re.sub(r'[^A-Za-z0-9]+', '_', label.split(':')[0]).strip('_')
        self.file = ROOT / f"progress_{job}.txt"
        self._write()

    def step(self, n=1, note=""):
        self.done += n
        self._write(note)

    def _write(self, note=""):
        el = time.time() - self.t0
        eta = el / self.done * (self.total - self.done) if self.done else -1
        self.file.write_text(f"{self.label}|{self.done}|{self.total}|{el:.0f}|{eta:.0f}|{note}\n", encoding="utf-8")
