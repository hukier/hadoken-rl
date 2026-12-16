# hadoken-rl

Agente autónomo para **Street Fighter II' - Special Champion Edition** (Sega Genesis) entrenado mediante aprendizaje por refuerzo profundo (*Deep Reinforcement Learning*) utilizando **Stable-Retro**, **Gymnasium**, **Stable-Baselines3 (PPO)**, **Rainbow DQN (PyTorch)** y **TensorBoard**.

## Descripción del entorno y protocolo

- **Juego / Integración:** `StreetFighterIISpecialChampionEdition-Genesis-v0` en modo **Champion** (velocidad estándar).
- **Episodio:** 1 ronda (corte exacto en K.O. o al agotarse el reloj de la ronda).
- **Enfrentamientos:** `Ryu` (P1) contra 4 rivales rotativos (`Guile`, `Ken`, `Chun-Li`, `Zangief`) usando 12 estados iniciales `.state` en `configs/states/` para dificultades `1`, `4` y `7`.
- **Pipeline de wrappers:**
  ```text
  StreetFighterBaseEnv (RAM + MultiBinary(12), frame_skip=4)
    -> StreetFighterActionWrapper (Discrete(14) -> 12 botones)
    -> StreetFighterRewardWrapper (ΔHP + distancia + victoria/derrota)
    -> StreetFighterRAMWrapper (vector normalizado de 12 dimensiones)
    -> SubprocVecEnv (8 entornos paralelos)
  ```

## Estructura del repositorio

```text
hadoken-rl/
├── configs/                  # Estados iniciales (.state), mapeo RAM y datos del juego
├── reports/                  # Resultados de benchmark, curvas exportadas y gráficas
│   └── presentation_plots/   # Gráficas finales de resultados y arquitectura
├── roms/                     # Carpeta local para ROMs (ignorada en Git)
├── scripts/                  # Entrenamiento, evaluación, profiling FPS y generación de gráficas
├── src/hadoken_rl/
│   ├── envs/                 # Entorno base, wrappers de RAM/acción/recompensa y vec_env
│   ├── agents/               # PPO (SB3), Rainbow DQN (PyTorch) y agente aleatorio
│   └── evaluation/           # Win Rate, ΔHP neto, callbacks de TensorBoard y benchmark
└── tests/                    # Pruebas unitarias y de integración
```

## Instalación (Python 3.12)

> `stable-retro` requiere Linux (o WSL2 en Windows) para ejecutar el emulador real.

### Con `uv` (recomendado)

```bash
uv sync
uv run python -c "import hadoken_rl, stable_retro, gymnasium, stable_baselines3, torch; print('OK')"
```

### Con `venv` + `pip`

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Importación local de la ROM

Coloca la ROM compatible (`Street Fighter II' - Special Champion Edition (USA)`) en `roms/` e impórtala localmente:

```bash
uv run python -m stable_retro.import ./roms
```

## Uso

### Entrenamiento

```bash
# PPO
uv run python scripts/train.py --algo ppo --n-envs 8 --difficulty 4 --timesteps 10000000

# Rainbow DQN
uv run python scripts/train.py --algo rainbow --n-envs 8 --difficulty 4 --timesteps 10000000

# Línea base aleatoria
uv run python scripts/train.py --algo random --timesteps 1000000
```

### Monitoreo en TensorBoard

```bash
tensorboard --logdir logs/tensorboard
```

### Evaluación y benchmark (100 combates independientes)

```bash
uv run python scripts/evaluate.py \
    --ppo-path checkpoints/ppo_street_fighter_final.zip \
    --rainbow-path checkpoints/rainbow_street_fighter_final.pt \
    --episodes 100 --output-dir reports
```

### Pruebas y *profiling*

```bash
uv run python scripts/smoke_test_env.py
uv run python tests/test_base_and_vec_env.py
uv run python scripts/profile_fps.py
uv run python scripts/plot_presentation_charts.py
```

## Resultados principales (100 combates independientes)

Evaluación con inicio aleatorio (`noop`) sobre 100 combates independientes por dificultad (ver detalle completo en [reports/presentation_summary.md](reports/presentation_summary.md) y gráficas en [reports/presentation_plots/](reports/presentation_plots/)):

| Agente | Dif. 1 (Fácil) | Dif. 4 (Principal) | Dif. 7 (Difícil) |
|---|---:|---:|---:|
| **Rainbow D4 (10M)** | 96 % | **92 %** | 62 % |
| **PPO D4 (10M)** | 51 % | 52 % | 39 % |
| **PPO D7 (10M)** | 32 % | 36 % | 26 % |
| **Aleatorio** | 26 % | 30 % | 20 % |
