from __future__ import annotations

import concurrent.futures
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

HIST_DIR = Path("/tmp/hadoken_hist_ckpts")
REPORTS_DIR = PROJECT_ROOT / "reports"
TB_LOG_DIR = PROJECT_ROOT / "logs" / "tensorboard" / "Rainbow_1"

GIT_HIST_OBJECTS: Dict[str, str] = {
    "rainbow_d4_3m.pt": "9bee56e:checkpoints/rainbow_street_fighter_final.pt",
    "rainbow_d4_6m.pt": "e672b22:checkpoints/rainbow_street_fighter_final.pt",
    "ppo_d4_9m.zip": "109c34f:checkpoints/ppo_street_fighter_final.zip",
}


def extract_historical_checkpoints() -> Dict[str, Path]:
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for filename, git_spec in GIT_HIST_OBJECTS.items():
        out_path = HIST_DIR / filename
        res = subprocess.run(
            ["git", "show", git_spec],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=True,
        )
        out_path.write_bytes(res.stdout)
        paths[filename] = out_path
    return paths


def export_tensorboard_scalars() -> Path:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(TB_LOG_DIR))
    ea.Reload()
    payload: Dict[str, Any] = {
        "source_dir": str(TB_LOG_DIR.relative_to(PROJECT_ROOT)),
        "scalars": {},
    }
    for tag in ea.Tags().get("scalars", []):
        events = ea.Scalars(tag)
        payload["scalars"][tag] = [
            {
                "step": int(ev.step),
                "value": float(ev.value),
                "wall_time": float(ev.wall_time),
            }
            for ev in events
        ]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "tensorboard_rainbow_6m_10m.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return out_path


def collect_model_metadata(hist_paths: Dict[str, Path]) -> Dict[str, Any]:
    from stable_baselines3 import PPO
    from hadoken_rl.agents.rainbow_dqn import RainbowDQN

    specs = [
        ("PPO D4 (10M)", "ppo", PROJECT_ROOT / "checkpoints" / "ppo_street_fighter_final.zip", 4),
        ("PPO D7 (10M)", "ppo", PROJECT_ROOT / "checkpoints" / "diff7" / "ppo_street_fighter_final.zip", 7),
        ("PPO D4 (9M)", "ppo", hist_paths["ppo_d4_9m.zip"], 4),
        ("Rainbow D4 (10M)", "rainbow", PROJECT_ROOT / "checkpoints" / "rainbow_street_fighter_final.pt", 4),
        ("Rainbow D7 (3M)", "rainbow", PROJECT_ROOT / "checkpoints" / "rainbow_diff7_3M.pt", 7),
        ("Rainbow D4 (3M)", "rainbow", hist_paths["rainbow_d4_3m.pt"], 4),
        ("Rainbow D4 (6M)", "rainbow", hist_paths["rainbow_d4_6m.pt"], 4),
        ("Rainbow D4 (7M)", "rainbow", PROJECT_ROOT / "checkpoints" / "rainbow_history" / "rainbow_step_7000000.pt", 4),
        ("Rainbow D4 (8M)", "rainbow", PROJECT_ROOT / "checkpoints" / "rainbow_history" / "rainbow_step_8000000.pt", 4),
        ("Rainbow D4 (9M)", "rainbow", PROJECT_ROOT / "checkpoints" / "rainbow_history" / "rainbow_step_9000000.pt", 4),
    ]
    meta: Dict[str, Any] = {}
    for label, kind, path, train_diff in specs:
        size_mb = round(path.stat().st_size / (1024 * 1024), 3)
        if kind == "ppo":
            m = PPO.load(str(path), device="cpu")
            n_params = int(sum(p.numel() for p in m.policy.parameters()))
            timesteps = int(m.num_timesteps)
            meta[label] = {
                "algo": "PPO",
                "train_difficulty": train_diff,
                "path": str(path),
                "size_mb": size_mb,
                "trainable_params": n_params,
                "num_timesteps": timesteps,
                "obs_dim": 12,
                "n_actions": 14,
                "n_envs_train": int(m.n_envs),
                "hparams": {
                    "n_steps": int(m.n_steps),
                    "batch_size": int(m.batch_size),
                    "gamma": float(m.gamma),
                    "ent_coef": float(m.ent_coef),
                    "net_arch": "MLP 2x256 (Tanh, pi+vf)",
                },
            }
        else:
            m = RainbowDQN.load(path, device="cpu")
            n_params = int(sum(p.numel() for p in m.online_net.parameters()))
            meta[label] = {
                "algo": "Rainbow DQN",
                "train_difficulty": train_diff,
                "path": str(path),
                "size_mb": size_mb,
                "trainable_params": n_params,
                "num_timesteps": int(m.num_timesteps),
                "obs_dim": 12,
                "n_actions": 14,
                "n_envs_train": 1,
                "hparams": {
                    "learning_rate": float(m.learning_rate),
                    "gamma": float(m.gamma),
                    "n_step": int(m.n_step),
                    "batch_size": int(m.batch_size),
                    "n_atoms": int(m.n_atoms),
                    "v_min": float(m.v_min),
                    "v_max": float(m.v_max),
                    "net_arch": "MLP 2x256 + Dueling NoisyLinear + C51",
                },
            }
    return meta


def wilson_ci_95(wins: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = wins / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - margin) * 100.0, 2), round(min(1.0, center + margin) * 100.0, 2))


def classify_outcome(agent_hp: float, enemy_hp: float) -> str:
    if enemy_hp <= 0 and agent_hp > 0:
        return "ko_win"
    if agent_hp <= 0 and enemy_hp > 0:
        return "ko_loss"
    if enemy_hp <= 0 and agent_hp <= 0:
        return "double_ko"
    if agent_hp > enemy_hp:
        return "timeout_win"
    if agent_hp < enemy_hp:
        return "timeout_loss"
    return "draw"


def summarize_episodes(episodes: List[Dict[str, Any]], difficulty: int, protocol: str) -> Dict[str, Any]:
    n = len(episodes)
    wins = sum(1 for e in episodes if e["is_win"])
    net_hps = [e["net_hp"] for e in episodes]
    dmg_dealt = [e["damage_dealt"] for e in episodes]
    dmg_taken = [e["damage_taken"] for e in episodes]
    ep_lens = [e["steps"] for e in episodes]

    outcomes: Dict[str, int] = defaultdict(int)
    by_opp_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in episodes:
        outcomes[e["outcome"]] += 1
        by_opp_raw[e["opponent"]].append(e)

    by_opponent = {}
    for opp, rows in sorted(by_opp_raw.items()):
        ow = sum(1 for r in rows if r["is_win"])
        on = len(rows)
        ci_l, ci_h = wilson_ci_95(ow, on)
        by_opponent[opp] = {
            "episodes": on,
            "wins": ow,
            "win_rate_pct": round(ow / on * 100.0, 2),
            "win_rate_ci95_low": ci_l,
            "win_rate_ci95_high": ci_h,
            "net_hp_mean": round(float(np.mean([r["net_hp"] for r in rows])), 2),
            "net_hp_std": round(float(np.std([r["net_hp"] for r in rows])), 2),
            "damage_dealt_mean": round(float(np.mean([r["damage_dealt"] for r in rows])), 2),
            "damage_taken_mean": round(float(np.mean([r["damage_taken"] for r in rows])), 2),
            "episode_len_mean": round(float(np.mean([r["steps"] for r in rows])), 2),
        }

    ci_low, ci_high = wilson_ci_95(wins, n)
    return {
        "protocol": protocol,
        "difficulty": difficulty,
        "episodes": n,
        "wins": wins,
        "win_rate_pct": round(wins / n * 100.0, 2),
        "win_rate_ci95_low": ci_low,
        "win_rate_ci95_high": ci_high,
        "net_hp_mean": round(float(np.mean(net_hps)), 2),
        "net_hp_std": round(float(np.std(net_hps)), 2),
        "damage_dealt_mean": round(float(np.mean(dmg_dealt)), 2),
        "damage_taken_mean": round(float(np.mean(dmg_taken)), 2),
        "episode_len_mean": round(float(np.mean(ep_lens)), 2),
        "outcomes": dict(outcomes),
        "by_opponent": by_opponent,
    }


class PairedNoopResetWrapper(gym.Wrapper):
    """Inyecta una secuencia determinista de frames NOOP al inicio de cada episodio."""

    def __init__(self, env: gym.Env, noop_seq: List[int]):
        super().__init__(env)
        self._noop_seq = noop_seq
        self._idx = 0
        self._zero = np.zeros(12, dtype=np.int8)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        n_noops = int(self._noop_seq[self._idx % len(self._noop_seq)])
        self._idx += 1
        for _ in range(n_noops):
            obs, _, term, trunc, info = self.env.step(self._zero)
            if term or trunc:
                break
        info["noop_frames"] = n_noops
        return obs, info


def _load_agent(kind: str, model_path: Optional[str], env: gym.Env, seed: int = 0):
    if kind == "ppo":
        from stable_baselines3 import PPO
        return PPO.load(model_path, device="cpu")
    if kind == "rainbow":
        from hadoken_rl.agents.rainbow_dqn import RainbowDQN
        return RainbowDQN.load(Path(model_path), device="cpu")
    if kind == "random":
        from hadoken_rl.agents.random_agent import RandomAgent
        return RandomAgent(env.action_space, env.observation_space, seed=seed)
    raise ValueError(f"Tipo de agente desconocido: {kind}")


def _run_episode(env: gym.Env, agent: Any, noop_frames: int = 0) -> Dict[str, Any]:
    obs, info = env.reset()
    actual_noop = int(info.get("noop_frames", noop_frames))
    done = False
    steps = 0
    while not done:
        act, _ = agent.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        steps += 1
        done = term or trunc

    final_agent_hp = float(info.get("health", 0.0))
    final_enemy_hp = float(info.get("enemy_health", 0.0))
    return {
        "opponent": str(info.get("enemy_name", "Unknown")),
        "state_name": str(info.get("state_name", "")),
        "noop_frames": actual_noop,
        "is_win": bool(info.get("is_win", False)),
        "agent_hp": final_agent_hp,
        "enemy_hp": final_enemy_hp,
        "net_hp": round(final_agent_hp - final_enemy_hp, 2),
        "damage_dealt": round(176.0 - final_enemy_hp, 2),
        "damage_taken": round(176.0 - final_agent_hp, 2),
        "steps": steps,
        "outcome": classify_outcome(final_agent_hp, final_enemy_hp),
    }


def _eval_worker(job: Dict[str, Any]) -> Tuple[str, str, int, Dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    from hadoken_rl.envs.action_wrapper import StreetFighterActionWrapper
    from hadoken_rl.envs.base_env import make_base_sf_env
    from hadoken_rl.envs.factory import DEFAULT_LAYOUT_PATH, EnvConfig, make_env
    from hadoken_rl.envs.observation_wrapper import StreetFighterRAMWrapper
    from hadoken_rl.envs.reward_wrapper import StreetFighterRewardWrapper

    label = job["label"]
    kind = job["kind"]
    model_path = job["model_path"]
    difficulty = int(job["difficulty"])
    protocol = job["protocol"]

    if protocol == "deterministic_official":
        env = make_env(EnvConfig(difficulty=difficulty), for_eval=True)
        agent = _load_agent(kind, model_path, env, seed=0)
        if kind == "random":
            episodes = [_run_episode(env, agent) for _ in range(100)]
            summary = summarize_episodes(episodes, difficulty, protocol)
            summary["verified_deterministic"] = False
            summary["raw_episodes_executed"] = 100
        else:
            # 2 ciclos completos de los 4 rivales para verificar determinismo exacto
            episodes = [_run_episode(env, agent) for _ in range(8)]
            sig1 = [(e["opponent"], e["is_win"], e["net_hp"], e["steps"]) for e in episodes[:4]]
            sig2 = [(e["opponent"], e["is_win"], e["net_hp"], e["steps"]) for e in episodes[4:8]]
            if sig1 == sig2:
                # En 100 combates (25 ciclos) la estadística exacta equivale a replicar el ciclo x25
                replicated = episodes[:4] * 25
                summary = summarize_episodes(replicated, difficulty, protocol)
                summary["verified_deterministic"] = True
                summary["raw_episodes_executed"] = 8
                summary["unique_cycle_episodes"] = episodes[:4]
                episodes = episodes[:4]
            else:
                episodes.extend(_run_episode(env, agent) for _ in range(92))
                summary = summarize_episodes(episodes, difficulty, protocol)
                summary["verified_deterministic"] = False
                summary["raw_episodes_executed"] = 100
        env.close()
        summary["episodes_detail"] = episodes
        return (protocol, label, difficulty, summary)

    if protocol == "independent_noop_100":
        noop_seq = list(job["noop_seq"])
        base = make_base_sf_env(difficulty=difficulty, frame_skip=1, max_episode_steps=10000)
        wrapped_base = PairedNoopResetWrapper(base, noop_seq=noop_seq)
        env = StreetFighterActionWrapper(wrapped_base, hold_frames=4)
        env = StreetFighterRewardWrapper(env)
        env = StreetFighterRAMWrapper(env, layout_path=DEFAULT_LAYOUT_PATH)
        agent = _load_agent(kind, model_path, env, seed=0)
        episodes = [_run_episode(env, agent) for _ in range(len(noop_seq))]
        env.close()
        summary = summarize_episodes(episodes, difficulty, protocol)
        summary["episodes_detail"] = episodes
        return (protocol, label, difficulty, summary)

    raise ValueError(f"Protocolo desconocido: {protocol}")


def main() -> None:
    t_start = time.perf_counter()
    print("[1/4] Extrayendo checkpoints históricos desde Git...")
    hist_paths = extract_historical_checkpoints()

    print("[2/4] Exportando escalares de TensorBoard...")
    tb_out = export_tensorboard_scalars()
    print(f"      -> {tb_out}")

    print("[3/4] Recolectando metadatos de modelos...")
    model_meta = collect_model_metadata(hist_paths)

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    main_models = [
        ("PPO D4 (10M)", "ppo", str(ckpt_dir / "ppo_street_fighter_final.zip")),
        ("Rainbow D4 (10M)", "rainbow", str(ckpt_dir / "rainbow_street_fighter_final.pt")),
        ("PPO D7 (10M)", "ppo", str(ckpt_dir / "diff7" / "ppo_street_fighter_final.zip")),
        ("Rainbow D4 (3M)", "rainbow", str(hist_paths["rainbow_d4_3m.pt"])),
        ("Rainbow D7 (3M)", "rainbow", str(ckpt_dir / "rainbow_diff7_3M.pt")),
        ("Aleatorio", "random", None),
    ]

    milestone_models_d4 = [
        ("Rainbow D4 (6M)", "rainbow", str(hist_paths["rainbow_d4_6m.pt"])),
        ("Rainbow D4 (7M)", "rainbow", str(ckpt_dir / "rainbow_history" / "rainbow_step_7000000.pt")),
        ("Rainbow D4 (8M)", "rainbow", str(ckpt_dir / "rainbow_history" / "rainbow_step_8000000.pt")),
        ("Rainbow D4 (9M)", "rainbow", str(ckpt_dir / "rainbow_history" / "rainbow_step_9000000.pt")),
        ("PPO D4 (9M)", "ppo", str(hist_paths["ppo_d4_9m.zip"])),
    ]

    noop_sequences: Dict[int, List[int]] = {}
    for diff in [1, 4, 7]:
        rng = np.random.default_rng(1000 + diff)
        noop_sequences[diff] = [int(x) for x in rng.integers(0, 31, size=100)]

    jobs: List[Dict[str, Any]] = []
    # Protocolo 1: determinista oficial
    for label, kind, mpath in main_models:
        for diff in [1, 4, 7]:
            jobs.append({
                "protocol": "deterministic_official",
                "label": label,
                "kind": kind,
                "model_path": mpath,
                "difficulty": diff,
            })

    # Protocolo 2: 100 combates independientes pareados
    for label, kind, mpath in main_models:
        for diff in [1, 4, 7]:
            jobs.append({
                "protocol": "independent_noop_100",
                "label": label,
                "kind": kind,
                "model_path": mpath,
                "difficulty": diff,
                "noop_seq": noop_sequences[diff],
            })

    for label, kind, mpath in milestone_models_d4:
        jobs.append({
            "protocol": "independent_noop_100",
            "label": label,
            "kind": kind,
            "model_path": mpath,
            "difficulty": 4,
            "noop_seq": noop_sequences[4],
        })

    print(f"[4/4] Ejecutando {len(jobs)} evaluaciones en paralelo (max_workers=6)...")
    results: Dict[str, Dict[str, Dict[str, Any]]] = {
        "deterministic_official": defaultdict(dict),
        "independent_noop_100": defaultdict(dict),
    }

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(_eval_worker, job) for job in jobs]
        done_count = 0
        for fut in concurrent.futures.as_completed(futures):
            protocol, label, diff, summary = fut.result()
            results[protocol][label][f"difficulty_{diff}"] = summary
            done_count += 1
            print(
                f"  [{done_count:2d}/{len(jobs)}] {protocol:22s} | {label:18s} | Dif {diff} -> "
                f"WR={summary['win_rate_pct']:6.2f}% | HPnet={summary['net_hp_mean']:+7.2f}",
                flush=True,
            )

    out_payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "noop_sequences": {str(k): v for k, v in noop_sequences.items()},
        "model_metadata": model_meta,
        "results": {
            "deterministic_official": dict(results["deterministic_official"]),
            "independent_noop_100": dict(results["independent_noop_100"]),
        },
    }
    out_file = REPORTS_DIR / "presentation_benchmark.json"
    out_file.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[✓] Completado en {out_payload['elapsed_sec']}s -> {out_file}")


if __name__ == "__main__":
    main()
