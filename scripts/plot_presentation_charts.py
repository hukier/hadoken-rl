from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = REPORTS_DIR / "presentation_plots"

PALETTE: Dict[str, str] = {
    "Rainbow D4 (10M)": "#0072B2",
    "Rainbow D4": "#0072B2",
    "PPO D4 (10M)": "#D55E00",
    "PPO D4": "#D55E00",
    "PPO D7 (10M)": "#009E73",
    "Rainbow D7 (3M)": "#CC79A7",
    "Rainbow D4 (3M)": "#56B4E9",
    "Aleatorio": "#7F7F7F",
}


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.9,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "font.sans-serif": ["DejaVu Sans"],
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })


def moving_average(vals: np.ndarray, window: int) -> np.ndarray:
    if len(vals) < window:
        return vals
    kernel = np.ones(window, dtype=np.float64) / window
    # Pad edges so output has same length without boundary drop
    pad_l = window // 2
    pad_r = window - 1 - pad_l
    padded = np.pad(vals, (pad_l, pad_r), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_01_comparativa_10m(bench: dict) -> Path:
    proto = bench["results"]["independent_noop_100"]
    agents = ["Rainbow D4 (10M)", "PPO D4 (10M)", "PPO D7 (10M)", "Aleatorio"]
    diffs = [1, 4, 7]
    diff_labels = ["Dif. 1 (Fácil)", "Dif. 4 (Principal)", "Dif. 7 (Difícil)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)
    x = np.arange(len(diffs))
    w = 0.19

    for i, ag in enumerate(agents):
        offset = (i - (len(agents) - 1) / 2.0) * w
        wrs = [proto[ag][f"difficulty_{d}"]["win_rate_pct"] for d in diffs]
        err_low = [wrs[j] - proto[ag][f"difficulty_{d}"]["win_rate_ci95_low"] for j, d in enumerate(diffs)]
        err_high = [proto[ag][f"difficulty_{d}"]["win_rate_ci95_high"] - wrs[j] for j, d in enumerate(diffs)]
        bars = ax1.bar(
            x + offset, wrs, w,
            yerr=[err_low, err_high],
            capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
            label=ag, color=PALETTE[ag], edgecolor="white", linewidth=0.6, zorder=3,
        )
        for j, b in enumerate(bars):
            top = wrs[j] + err_high[j] + 1.8
            ax1.text(b.get_x() + b.get_width() / 2, min(top, 108), f"{wrs[j]:.0f}%",
                     ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#222222")

    ax1.axhline(75, color="#B22222", linestyle="--", linewidth=1.4, zorder=4, label="Meta presentación (>75 % en Dif. 4)")
    ax1.axhline(45, color="#E69F00", linestyle=":", linewidth=1.2, zorder=4, label="Ref. Hito S4 (45 %)")
    ax1.axhline(12, color="#666666", linestyle="-.", linewidth=1.1, zorder=4, label="Ref. Aleatorio presentación (12 %)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(diff_labels)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Tasa de victoria — Win Rate (%) [IC 95 % Wilson]")
    ax1.set_title("Win Rate por dificultad (100 combates independientes)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    for i, ag in enumerate(agents):
        offset = (i - (len(agents) - 1) / 2.0) * w
        hps = [proto[ag][f"difficulty_{d}"]["net_hp_mean"] for d in diffs]
        bars = ax2.bar(
            x + offset, hps, w,
            label=ag, color=PALETTE[ag], edgecolor="white", linewidth=0.6, zorder=3,
        )
        for j, b in enumerate(bars):
            val = hps[j]
            va = "bottom" if val >= 0 else "top"
            dy = 3.0 if val >= 0 else -3.5
            ax2.text(b.get_x() + b.get_width() / 2, val + dy, f"{val:+.0f}",
                     ha="center", va=va, fontsize=8.2, fontweight="bold", color="#222222")

    ax2.axhline(0, color="#222222", linewidth=1.0, zorder=4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(diff_labels)
    ax2.set_ylim(-115, 160)
    ax2.set_ylabel("Diferencial de HP neto medio (HP_agente - HP_rival)")
    ax2.set_title("Contundencia táctica (ΔHP neto medio)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

    fig.suptitle(
        "Comparativa a igual presupuesto (10M pasos): Rainbow D4 vs PPO D4 vs PPO D7 vs Aleatorio [MEDIDO]",
        fontsize=13.5, fontweight="bold",
    )
    out = PLOTS_DIR / "01_comparativa_10M_generalizacion.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_02_determinista_vs_independiente(bench: dict) -> Path:
    det = bench["results"]["deterministic_official"]
    ind = bench["results"]["independent_noop_100"]
    agents = ["Rainbow D4 (10M)", "PPO D4 (10M)", "PPO D7 (10M)", "Aleatorio"]
    diffs = [1, 4, 7]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), sharey=True, constrained_layout=True)
    x = np.arange(len(agents))
    w = 0.34

    for ax, d in zip(axes, diffs):
        dk = f"difficulty_{d}"
        wr_det = [det[ag][dk]["win_rate_pct"] for ag in agents]
        wr_ind = [ind[ag][dk]["win_rate_pct"] for ag in agents]
        err_l = [wr_ind[i] - ind[ag][dk]["win_rate_ci95_low"] for i, ag in enumerate(agents)]
        err_h = [ind[ag][dk]["win_rate_ci95_high"] - wr_ind[i] for i, ag in enumerate(agents)]

        b1 = ax.bar(x - w / 2, wr_det, w, label="Determinista oficial (4 estados fijos ×25)",
                    color="#4C72B0", alpha=0.88, edgecolor="white", zorder=3)
        b2 = ax.bar(x + w / 2, wr_ind, w, yerr=[err_l, err_h], capsize=3,
                    error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
                    label="100 combates independientes (0–30 NOOP)",
                    color="#DD8452", alpha=0.95, edgecolor="white", zorder=3)

        for i in range(len(agents)):
            ax.text(b1[i].get_x() + b1[i].get_width() / 2, wr_det[i] + 1.8, f"{wr_det[i]:.0f}%",
                    ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#2B4C7E")
            ax.text(b2[i].get_x() + b2[i].get_width() / 2, wr_ind[i] + err_h[i] + 1.8, f"{wr_ind[i]:.0f}%",
                    ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#9C4A1A")

        if d == 4:
            ax.axhline(75, color="#B22222", linestyle="--", linewidth=1.2, zorder=4, label="Meta (>75 %)")
        ax.set_xticks(x)
        ax.set_xticklabels(["Rainbow\nD4 (10M)", "PPO\nD4 (10M)", "PPO\nD7 (10M)", "Aleatorio"], fontsize=9)
        ax.set_title(f"Dificultad {d}" + (" (Principal)" if d == 4 else ""))
        ax.set_ylim(0, 118)
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("Tasa de victoria — Win Rate (%)")
    axes[1].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    fig.suptitle(
        "Efecto del determinismo en Retro: Protocolo oficial vs 100 combates independientes [MEDIDO]",
        fontsize=13.5, fontweight="bold",
    )
    out = PLOTS_DIR / "02_protocolo_determinista_vs_independiente.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_03_rivales_y_dano(bench: dict) -> Path:
    ind = bench["results"]["independent_noop_100"]
    agents = ["Rainbow D4 (10M)", "PPO D4 (10M)", "PPO D7 (10M)", "Aleatorio"]
    opponents = ["ChunLi", "Guile", "Ken", "Zangief"]

    fig = plt.figure(figsize=(15.5, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.25])

    # Heatmaps Dif 4 y Dif 7
    for idx, d in enumerate([4, 7]):
        ax = fig.add_subplot(gs[0, idx])
        mat = np.zeros((len(agents), len(opponents)))
        for r, ag in enumerate(agents):
            for c, opp in enumerate(opponents):
                mat[r, c] = ind[ag][f"difficulty_{d}"]["by_opponent"][opp]["win_rate_pct"]
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(np.arange(len(opponents)))
        ax.set_xticklabels(opponents, fontweight="bold")
        ax.set_yticks(np.arange(len(agents)))
        ax.set_yticklabels(["Rainbow D4\n(10M)", "PPO D4\n(10M)", "PPO D7\n(10M)", "Aleatorio"] if idx == 0 else [])
        ax.grid(False)
        ax.set_title(f"Win Rate (%) por rival — Dif. {d}")
        for r in range(len(agents)):
            for c in range(len(opponents)):
                v = mat[r, c]
                txt_color = "white" if v >= 58 else "#111111"
                ax.text(c, r, f"{v:.0f}%", ha="center", va="center",
                        color=txt_color, fontsize=10, fontweight="bold")
        if idx == 1:
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Win Rate (%)")

    # Panel derecho: Daño infligido vs recibido en Dif 4 y desenlaces
    ax3 = fig.add_subplot(gs[0, 2])
    y = np.arange(len(agents))
    h = 0.34
    dealt = [ind[ag]["difficulty_4"]["damage_dealt_mean"] for ag in agents]
    taken = [ind[ag]["difficulty_4"]["damage_taken_mean"] for ag in agents]
    b_dealt = ax3.barh(y - h / 2, dealt, h, label="Daño infligido medio (máx 176)", color="#2B8CBE", zorder=3)
    b_taken = ax3.barh(y + h / 2, taken, h, label="Daño recibido medio (máx 176)", color="#E34A33", zorder=3)

    for i in range(len(agents)):
        outs = ind[agents[i]]["difficulty_4"]["outcomes"]
        ko_w = outs.get("ko_win", 0)
        to_w = outs.get("timeout_win", 0)
        ax3.text(dealt[i] + 2.5, y[i] - h / 2, f"{dealt[i]:.1f} ({ko_w} KO / {to_w} T)",
                 va="center", ha="left", fontsize=8.3, color="#1A5276", fontweight="bold")
        ax3.text(taken[i] + 2.5, y[i] + h / 2, f"{taken[i]:.1f}",
                 va="center", ha="left", fontsize=8.3, color="#922B21", fontweight="bold")

    ax3.set_yticks(y)
    ax3.set_yticklabels(["Rainbow D4\n(10M)", "PPO D4\n(10M)", "PPO D7\n(10M)", "Aleatorio"])
    ax3.set_ylim(len(agents) - 0.15, -0.65)
    ax3.set_xlim(0, 250)
    ax3.axvline(176, color="#444444", linestyle=":", linewidth=1.0, label="HP máximo por ronda (176)")
    ax3.set_xlabel("HP medio por ronda (Dif. 4)")
    ax3.set_title("Balance de daño y victorias K.O./Tiempo (Dif. 4)")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

    fig.suptitle(
        "Desglose táctico por rival y balance de daño en 100 combates independientes [MEDIDO]",
        fontsize=13.5, fontweight="bold",
    )
    out = PLOTS_DIR / "03_desglose_rivales_y_dano_10M.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_04_comparativa_3m(bench: dict) -> Path:
    ind = bench["results"]["independent_noop_100"]
    agents = ["Rainbow D4 (3M)", "Rainbow D7 (3M)", "Aleatorio"]
    diffs = [1, 4, 7]
    diff_labels = ["Dif. 1 (Fácil)", "Dif. 4 (Principal)", "Dif. 7 (Difícil)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.3), constrained_layout=True)
    x = np.arange(len(diffs))
    w = 0.24

    for i, ag in enumerate(agents):
        offset = (i - (len(agents) - 1) / 2.0) * w
        wrs = [ind[ag][f"difficulty_{d}"]["win_rate_pct"] for d in diffs]
        el = [wrs[j] - ind[ag][f"difficulty_{d}"]["win_rate_ci95_low"] for j, d in enumerate(diffs)]
        eh = [ind[ag][f"difficulty_{d}"]["win_rate_ci95_high"] - wrs[j] for j, d in enumerate(diffs)]
        bars = ax1.bar(
            x + offset, wrs, w, yerr=[el, eh], capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
            label=ag, color=PALETTE[ag], edgecolor="white", zorder=3,
        )
        for j, b in enumerate(bars):
            ax1.text(b.get_x() + b.get_width() / 2, min(wrs[j] + eh[j] + 1.8, 108), f"{wrs[j]:.0f}%",
                     ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax1.axhline(75, color="#B22222", linestyle="--", linewidth=1.3, label="Meta Dif. 4 (>75 %)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(diff_labels)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Win Rate (%) [IC 95 % Wilson]")
    ax1.set_title("Win Rate a 3M pasos (100 combates independientes)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    for i, ag in enumerate(agents):
        offset = (i - (len(agents) - 1) / 2.0) * w
        hps = [ind[ag][f"difficulty_{d}"]["net_hp_mean"] for d in diffs]
        lens = [ind[ag][f"difficulty_{d}"]["episode_len_mean"] for d in diffs]
        bars = ax2.bar(x + offset, hps, w, label=ag, color=PALETTE[ag], edgecolor="white", zorder=3)
        for j, b in enumerate(bars):
            val = hps[j]
            va = "bottom" if val >= 0 else "top"
            dy = 3.0 if val >= 0 else -3.5
            ax2.text(b.get_x() + b.get_width() / 2, val + dy, f"{val:+.0f}\n({lens[j]:.0f}p)",
                     ha="center", va=va, fontsize=7.8, fontweight="bold")

    ax2.axhline(0, color="#222222", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(diff_labels)
    ax2.set_ylim(-115, 155)
    ax2.set_ylabel("ΔHP neto medio (y duración media en pasos)")
    ax2.set_title("ΔHP neto y duración de ronda (Rainbow D7 juega más pasivo)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    fig.suptitle(
        "Comparativa justa a presupuesto 3M: Rainbow D4 (3M) vs Rainbow D7 (3M) [MEDIDO]",
        fontsize=13.5, fontweight="bold",
    )
    out = PLOTS_DIR / "04_comparativa_3M_vs_3M_rainbow.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_05_evolucion_hitos(bench: dict) -> Path:
    ind = bench["results"]["independent_noop_100"]

    rb_steps = [3, 6, 7, 8, 9, 10]
    rb_labels = [f"Rainbow D4 ({s}M)" for s in rb_steps]
    rb_wr = [ind[lbl]["difficulty_4"]["win_rate_pct"] for lbl in rb_labels]
    rb_lo = [rb_wr[i] - ind[lbl]["difficulty_4"]["win_rate_ci95_low"] for i, lbl in enumerate(rb_labels)]
    rb_hi = [ind[lbl]["difficulty_4"]["win_rate_ci95_high"] - rb_wr[i] for i, lbl in enumerate(rb_labels)]
    rb_hp = [ind[lbl]["difficulty_4"]["net_hp_mean"] for lbl in rb_labels]

    ppo_steps = [9, 10]
    ppo_labels = [f"PPO D4 ({s}M)" for s in ppo_labels_raw] if False else [f"PPO D4 ({s}M)" for s in ppo_steps]
    ppo_wr = [ind[lbl]["difficulty_4"]["win_rate_pct"] for lbl in ppo_labels]
    ppo_hp = [ind[lbl]["difficulty_4"]["net_hp_mean"] for lbl in ppo_labels]

    rand_wr = ind["Aleatorio"]["difficulty_4"]["win_rate_pct"]
    rand_hp = ind["Aleatorio"]["difficulty_4"]["net_hp_mean"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3), constrained_layout=True)

    ax1.errorbar(
        rb_steps, rb_wr, yerr=[rb_lo, rb_hi], fmt="-o", capsize=4, linewidth=2.3, markersize=7,
        color=PALETTE["Rainbow D4"], label="Rainbow D4 (hitos 3M–10M)", zorder=4,
    )
    for s, v, hi in zip(rb_steps, rb_wr, rb_hi):
        ax1.text(s, min(v + hi + 1.5, 98.5), f"{v:.0f}%", ha="center", va="bottom",
                 fontsize=8.8, fontweight="bold", color=PALETTE["Rainbow D4"])

    ax1.plot(ppo_steps, ppo_wr, "-s", linewidth=2.2, markersize=7,
             color=PALETTE["PPO D4"], label="PPO D4 (9M, 10M disponibles en Git)", zorder=4)
    for s, v in zip(ppo_steps, ppo_wr):
        ax1.text(s, v - 4.2, f"{v:.0f}%", ha="center", va="top",
                 fontsize=8.8, fontweight="bold", color=PALETTE["PPO D4"])

    ax1.axhline(75, color="#B22222", linestyle="--", linewidth=1.4, label="Meta presentación (>75 %)")
    ax1.axhline(rand_wr, color="#7F7F7F", linestyle=":", linewidth=1.4,
                label=f"Baseline Aleatorio medido ({rand_wr:.0f} %)")
    ax1.set_xticks(rb_steps)
    ax1.set_xticklabels([f"{s}M" for s in rb_steps])
    ax1.set_ylim(25, 104)
    ax1.set_xlabel("Presupuesto acumulado de entrenamiento (timesteps)")
    ax1.set_ylabel("Win Rate (%) en Dif. 4 [100 combates indep.]")
    ax1.set_title("Evolución del Win Rate por hito de checkpoint")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    ax2.plot(rb_steps, rb_hp, "-o", linewidth=2.3, markersize=7,
             color=PALETTE["Rainbow D4"], label="Rainbow D4 (ΔHP neto)", zorder=4)
    for s, v in zip(rb_steps, rb_hp):
        dy = 4.0 if s != 8 else 4.5
        ax2.text(s, v + dy, f"{v:+.1f}", ha="center", va="bottom",
                 fontsize=8.8, fontweight="bold", color=PALETTE["Rainbow D4"])

    ax2.plot(ppo_steps, ppo_hp, "-s", linewidth=2.2, markersize=7,
             color=PALETTE["PPO D4"], label="PPO D4 (9M, 10M)", zorder=4)
    for s, v in zip(ppo_steps, ppo_hp):
        ax2.text(s, v - 6.0, f"{v:+.1f}", ha="center", va="top",
                 fontsize=8.8, fontweight="bold", color=PALETTE["PPO D4"])

    ax2.axhline(0, color="#222222", linewidth=0.9)
    ax2.axhline(rand_hp, color="#7F7F7F", linestyle=":", linewidth=1.4,
                label=f"Baseline Aleatorio ({rand_hp:+.1f})")
    ax2.set_xticks(rb_steps)
    ax2.set_xticklabels([f"{s}M" for s in rb_steps])
    ax2.set_ylim(-25, 120)
    ax2.set_xlabel("Presupuesto acumulado de entrenamiento (timesteps)")
    ax2.set_ylabel("ΔHP neto medio en Dif. 4")
    ax2.set_title("Evolución de la contundencia táctica (ΔHP neto)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    fig.suptitle(
        "Curva de aprendizaje en Dificultad 4: Hitos reales de checkpoints (3M → 10M) [MEDIDO]",
        fontsize=13.5, fontweight="bold",
    )
    out = PLOTS_DIR / "05_curva_evolucion_rainbow_d4.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_06_tensorboard_6m_10m(tb: dict) -> Path:
    scalars = tb["scalars"]
    panels = [
        ("combat/win_rate_window", "Win Rate en ventana móvil (%)", "combat/win_rate_window", "#0072B2", 250, (75, "Meta >75 %")),
        ("combat/net_hp_diff_mean", "ΔHP neto medio por episodio", "combat/net_hp_diff_mean", "#009E73", 250, (0, "Empate (0)")),
        ("rollout/ep_rew_mean", "Recompensa episódica media (100 eps)", "rollout/ep_rew_mean", "#D55E00", 250, None),
        ("train/loss", "Pérdida C51 / KL (train/loss)", "train/loss", "#CC79A7", 120, None),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2), constrained_layout=True)
    for ax, (tag, ylabel, title, color, win, ref_line) in zip(axes.flat, panels):
        evs = scalars[tag]
        steps = np.array([e["step"] / 1e6 for e in evs])
        vals = np.array([e["value"] for e in evs])
        smooth = moving_average(vals, win)

        ax.plot(steps, vals, color=color, alpha=0.20, linewidth=0.7, label="Valor crudo")
        ax.plot(steps, smooth, color=color, linewidth=2.1, label=f"Media móvil ({win} pts)")
        if ref_line is not None:
            ax.axhline(ref_line[0], color="#B22222" if ref_line[0] > 0 else "#444444",
                       linestyle="--", linewidth=1.2, label=ref_line[1])

        ax.set_xlim(6.0, 10.0)
        ax.set_xlabel("Timesteps (millones)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}  (inicio: {vals[0]:.2f} → fin: {vals[-1]:.2f})")
        ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)

    fig.suptitle(
        "Registro TensorBoard de Rainbow DQN D4 — Continuación 6M → 10M (16,009 episodios) [MEDIDO]",
        fontsize=13.5, fontweight="bold",
    )
    out = PLOTS_DIR / "06_tensorboard_rainbow_6M_10M.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_07_infra_y_arquitectura(fps_prof: dict, bench: dict) -> Path:
    rows = fps_prof["results"]
    n_envs = [r["n_envs"] for r in rows]
    sps = [r["timesteps_per_sec_sps"] for r in rows]
    fps_emu = [r["emulated_frames_per_sec_fps"] for r in rows]
    speedup = [r["speedup_vs_first"] for r in rows]

    meta = bench["model_metadata"]
    ppo_m = meta["PPO D4 (10M)"]
    rb_m = meta["Rainbow D4 (10M)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.3), constrained_layout=True)

    x = np.arange(len(n_envs))
    colors = ["#7FB3D5" if n != 8 else "#0072B2" for n in n_envs]
    bars = ax1.bar(x, sps, width=0.55, color=colors, edgecolor="white", zorder=3, label="SPS (steps/s reales)")
    for i, b in enumerate(bars):
        ax1.text(b.get_x() + b.get_width() / 2, sps[i] + 75,
                 f"{sps[i]:.0f} SPS\n({speedup[i]:.2f}x)",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{n} env" if n == 1 else f"{n} envs" for n in n_envs])
    ax1.set_ylim(0, 2450)
    ax1.set_xlabel("Procesos paralelos (SubprocVecEnv, frame_skip=4)")
    ax1.set_ylabel("Throughput del entorno (timesteps / seg)")
    ax1.set_title("Escalado paralelo en WSL2 (pico: 1,929.7 SPS / 7,718.7 FPS emulados)")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, [f / 1000.0 for f in fps_emu], "-o", color="#D55E00", linewidth=2.0,
               label="kFPS emulados (eje der.)")
    ax1_r.set_ylabel("Frames emulados (miles / seg)", color="#D55E00")
    ax1_r.set_ylim(0, 9.8)
    ax1_r.grid(False)

    # Comparativa de complejidad de arquitectura
    categories = [
        "Parámetros\nentrenables",
        "Tamaño\ncheckpoint",
        "Entornos\nparalelos",
        "WR Dif. 4\n10M (%)",
        "ΔHP neto\nDif. 4 (10M)",
    ]
    ppo_vals = [
        ppo_m["trainable_params"] / 1000.0,
        ppo_m["size_mb"] * 10.24,
        ppo_m["n_envs_train"],
        bench["results"]["independent_noop_100"]["PPO D4 (10M)"]["difficulty_4"]["win_rate_pct"],
        bench["results"]["independent_noop_100"]["PPO D4 (10M)"]["difficulty_4"]["net_hp_mean"],
    ]
    rb_vals = [
        rb_m["trainable_params"] / 1000.0,
        rb_m["size_mb"] * 10.24,
        rb_m["n_envs_train"],
        bench["results"]["independent_noop_100"]["Rainbow D4 (10M)"]["difficulty_4"]["win_rate_pct"],
        bench["results"]["independent_noop_100"]["Rainbow D4 (10M)"]["difficulty_4"]["net_hp_mean"],
    ]
    # Normalizar a barra horizontal relativa + etiqueta real para lectura inmediata
    max_vals = [max(a, b, 1.0) for a, b in zip(ppo_vals, rb_vals)]
    ppo_norm = [a / m * 100.0 for a, m in zip(ppo_vals, max_vals)]
    rb_norm = [b / m * 100.0 for b, m in zip(rb_vals, max_vals)]

    y = np.arange(len(categories))
    h = 0.34
    ax2.barh(y - h / 2, rb_norm, h, color=PALETTE["Rainbow D4"], label="Rainbow DQN D4 (10M) — 725.5k params")
    ax2.barh(y + h / 2, ppo_norm, h, color=PALETTE["PPO D4"], label="PPO D4 (10M) — 142.1k params")

    raw_labels_rb = [
        f"{rb_m['trainable_params']:,}",
        f"{rb_m['size_mb']:.2f} MB",
        f"{rb_m['n_envs_train']} env",
        f"{rb_vals[3]:.0f}%",
        f"{rb_vals[4]:+.1f}",
    ]
    raw_labels_ppo = [
        f"{ppo_m['trainable_params']:,}",
        f"{ppo_m['size_mb']:.2f} MB",
        f"{ppo_m['n_envs_train']} envs",
        f"{ppo_vals[3]:.0f}%",
        f"{ppo_vals[4]:+.1f}",
    ]
    for i in range(len(categories)):
        ax2.text(rb_norm[i] + 2.0, y[i] - h / 2, raw_labels_rb[i], va="center", ha="left",
                 fontsize=8.6, fontweight="bold", color=PALETTE["Rainbow D4"])
        ax2.text(ppo_norm[i] + 2.0, y[i] + h / 2, raw_labels_ppo[i], va="center", ha="left",
                 fontsize=8.6, fontweight="bold", color=PALETTE["PPO D4"])

    ax2.set_yticks(y)
    ax2.set_yticklabels(categories)
    ax2.set_ylim(len(categories) - 0.15, -0.65)
    ax2.set_xlim(0, 130)
    ax2.set_xlabel("Escala relativa por métrica (% respecto al máximo)")
    ax2.set_title("Arquitectura, capacidad de red y rendimiento en Dif. 4")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.3)

    fig.suptitle(
        "Infraestructura SubprocVecEnv y Complejidad de Modelo: PPO vs Rainbow DQN [MEDIDO]",
        fontsize=13.5, fontweight="bold",
    )
    out = PLOTS_DIR / "07_infraestructura_y_arquitectura.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads((REPORTS_DIR / "presentation_benchmark.json").read_text(encoding="utf-8"))
    tb = json.loads((REPORTS_DIR / "tensorboard_rainbow_6m_10m.json").read_text(encoding="utf-8"))
    fps_prof = json.loads((REPORTS_DIR / "fps_profile.json").read_text(encoding="utf-8"))

    outs = [
        plot_01_comparativa_10m(bench),
        plot_02_determinista_vs_independiente(bench),
        plot_03_rivales_y_dano(bench),
        plot_04_comparativa_3m(bench),
        plot_05_evolucion_hitos(bench),
        plot_06_tensorboard_6m_10m(tb),
        plot_07_infra_y_arquitectura(fps_prof, bench),
    ]
    for p in outs:
        print("Generated:", p)


if __name__ == "__main__":
    main()
