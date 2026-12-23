"""Select physical NVIDIA devices independently of the parent's CUDA remapping."""
import csv
import hashlib
import subprocess
from dataclasses import dataclass

AUTO = "Auto (secondary GPU)"
RENDER = "Render GPU (synchronous)"


@dataclass(frozen=True)
class Card:
    index: int
    uuid: str
    name: str
    total: int
    free: int

    @property
    def label(self):
        tag = hashlib.sha256(self.uuid.encode()).hexdigest()[:10]
        return f"GPU {self.index} · {self.name} · {self.total / 1024:.1f} GiB · {tag}"


def cards():
    result = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free",
        "--format=csv,noheader,nounits"], text=True, timeout=8)
    return [Card(int(i), uid, name, int(total), int(free))
            for i, uid, name, total, free in csv.reader(result.splitlines(), skipinitialspace=True)]


def select(devices, render, choice, fallback):
    if not any(c.uuid == render for c in devices):
        raise ValueError("Cannot identify the NVIDIA render device. Check nvidia-smi and CUDA visibility.")
    if choice == RENDER:
        return render
    others = [c for c in devices if c.uuid != render]
    if choice == AUTO:
        if others:
            return max(others, key=lambda c: (c.free, c.total)).uuid
        if fallback:
            return render
        raise ValueError("No secondary NVIDIA GPU. Choose Render GPU or enable fallback.")
    for c in others:
        if choice == c.index or choice == c.label:
            return c.uuid
    raise ValueError("Choose a secondary GPU on this machine or select Auto.")
