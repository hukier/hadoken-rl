"""Une los logs de TensorBoard (logTensores/ + logs/tensorboard/) en curvas 0-10M y las exporta.

Salida: reports/tensorboard_full_curves.json (promedios por bins de 50k pasos).
Los tramos reanudados (--resume) reinician la ventana de métricas de combate: se descartan los
puntos con menos de 100 episodios completados en cada reanudación para evitar el transitorio.
Ejecutar con .venv/bin/python (requiere tensorboard).
"""
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parent.parent
LT = ROOT / "logTensores"
BIN = 50_000
TAGS = {
    "win_rate": "combat/win_rate_window",
    "net_hp": "combat/net_hp_diff_mean",
    "reward": "rollout/ep_rew_mean",
    "loss": "train/loss",
}

def first_event(d: Path) -> Path:
    return sorted(d.glob("events.out.tfevents.*"))[0]

def load(path: Path, drop_transient: bool):
    ea = EventAccumulator(str(path), size_guidance={"scalars": 0})
    ea.Reload()
    avail = ea.Tags()["scalars"]
    eps = {e.step: e.value for e in ea.Scalars("combat/episodes_completed")} if "combat/episodes_completed" in avail else {}
    out = {}
    for key, tag in TAGS.items():
        if tag not in avail:
            continue
        pts = []
        for e in ea.Scalars(tag):
            if drop_transient and key != "loss" and eps.get(e.step, 1e9) < 100:
                continue
            pts.append((e.step, e.value))
        out[key] = pts
    return out

SERIES = {
    "D4": {
        "Rainbow": [(LT / "Rainbow_1", False), (LT / "Rainbow_2", True), (ROOT / "logs/tensorboard/Rainbow_1", True)],
        "PPO": [(LT / "tensorboard_diff4/PPO_1/events.out.tfevents.1797225801.LAPTOP-VM6T3TL7.981.0", False),
                (LT / "tensorboard_diff4/PPO_1/events.out.tfevents.1797290113.LAPTOP-VM6T3TL7.19330.0", True)],
        "Aleatorio": [(LT / "tensorboard_diff4/Random_2", False)],
    },
    "D7": {
        "Rainbow": [(LT / "Rainbow_3", False)],
        "PPO": [(LT / "tensorboard_diff7/PPO_1", False)],
        "Aleatorio": [(LT / "tensorboard_diff7/Random_1", False)],
    },
}

def binned(pts):
    if not pts:
        return []
    s = np.array([p[0] for p in pts], dtype=float)
    v = np.array([p[1] for p in pts], dtype=float)
    idx = (s // BIN).astype(int)
    return [[float((i + 0.5) * BIN), float(v[idx == i].mean())] for i in np.unique(idx)]

result = {"bin_steps": BIN, "series": {}}
for diff, algos in SERIES.items():
    for algo, segs in algos.items():
        merged = {k: [] for k in TAGS}
        for p, drop in segs:
            f = p if p.is_file() else first_event(p)
            data = load(f, drop)
            for k, pts in data.items():
                merged[k].extend(pts)
        result["series"][f"{diff}/{algo}"] = {k: binned(sorted(v)) for k, v in merged.items()}
        print(diff, algo, {k: (len(v), v[-1][0] if v else None) for k, v in result["series"][f"{diff}/{algo}"].items()})

(ROOT / "reports" / "tensorboard_full_curves.json").write_text(json.dumps(result))
print("OK")
