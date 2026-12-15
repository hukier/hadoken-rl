# Reporte Comparativo y Gráficos para la Presentación — `hadoken-rl`

> **Fuentes verificadas:** [presentation_benchmark.json](file:///home/martin/hadoken-rl/reports/presentation_benchmark.json), [tensorboard_rainbow_6m_10m.json](file:///home/martin/hadoken-rl/reports/tensorboard_rainbow_6m_10m.json), [fps_profile.json](file:///home/martin/hadoken-rl/reports/fps_profile.json), [contexto_proyecto_street_fighter_rl.md](file:///home/martin/hadoken-rl/contexto_proyecto_street_fighter_rl.md) y [README.md](file:///home/martin/hadoken-rl/README.md).
> **Scripts reproducibles:** [run_presentation_benchmark.py](file:///home/martin/hadoken-rl/scripts/run_presentation_benchmark.py) y [plot_presentation_charts.py](file:///home/martin/hadoken-rl/scripts/plot_presentation_charts.py).

---

## 1. Resumen Ejecutivo (`MEDIDO` vs `DEFINIDO EN LA PRESENTACIÓN`)

- **Meta principal (`DEFINIDO EN LA PRESENTACIÓN`):** superar el **75 % de tasa de victoria (*Win Rate*)** en **100 combates independientes** contra la CPU en **dificultad 4**.
- **Cumplimiento de la meta a `10M` pasos (`MEDIDO` en 100 combates independientes con desfase `0–30` frames NOOP):**
  - **Rainbow DQN D4 (`10M`):** **87.00 %** (IC 95 % Wilson: `[79.0 %, 92.2 %]`), $\Delta HP$ neto medio **$+83.26 \pm 66.1$** (84 K.O. + 3 por tiempo). **Supera la meta.**
  - **PPO D4 (`10M`):** **81.00 %** (IC 95 % Wilson: `[72.2 %, 87.5 %]`), $\Delta HP$ neto medio **$+65.24 \pm 71.6$** (78 K.O. + 3 por tiempo). **Supera la meta.**
  - **PPO D7 (`10M`):** **75.00 %** en Dif. 4 (`+47.06`), **92.00 %** en Dif. 1 (`+109.06`), **32.00 %** en Dif. 7 (`-47.98`). Entrenar directamente en dificultad 7 no superó al entrenamiento en dificultad 4.
  - **Baseline Aleatorio:** **45.00 %** en Dif. 4 (`-6.67`), **81.00 %** en Dif. 1 (`+60.23`), **4.00 %** en Dif. 7 (`-89.14`).
- **Comparativa justa a `3M` pasos (`MEDIDO`):** `Rainbow D4 (3M)` supera ampliamente a `Rainbow D7 (3M)` en las tres dificultades (`100 % vs 64 %` en Dif. 1; `80 % vs 60 %` en Dif. 4; `44 % vs 26 %` en Dif. 7), porque entrenar desde cero en Dif. 7 indujo una política más pasiva (duración media `471–503` pasos vs `245–294` pasos).
- **Hallazgo metodológico crítico (`MEDIDO`):** con el protocolo determinista estándar (`deterministic=True` sobre 4 estados `.state` fijos por dificultad), el emulador es 100 % determinista y 100 combates repiten exactamente las mismas 4 peleas 25 veces (inflando o sesgando métricas: p. ej. `Rainbow D4 3M` marca `100 %` en Dif. 7 determinista vs `44 %` en 100 combates independientes). Reportar ambos protocolos aporta rigor experimental a la presentación.

---

## 2. Comparativa a Igual Presupuesto: `10M` Timesteps (`MEDIDO`)

### Protocolo Principal: 100 combates independientes por dificultad (0–30 frames NOOP pareados, semilla fija)

| Agente | Dif. | Win Rate (%) | IC 95 % Wilson | $\Delta HP$ neto (media ± std) | Daño infligido | Daño recibido | Duración (pasos) | Desenlaces (KO / Tiempo) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Rainbow D4 (10M)** | 1 | **100.00 %** | [96.3, 100.0] | **+130.01 ± 43.4** | 175.6 | 45.6 | 268.6 | 96 KO / 4 T win |
| **PPO D4 (10M)** | 1 | 88.00 % | [80.2, 93.0] | +110.61 ± 61.6 | 174.2 | 63.6 | 302.9 | 88 KO win / 12 KO loss |
| **PPO D7 (10M)** | 1 | 92.00 % | [85.0, 95.9] | +109.06 ± 68.5 | 170.0 | 60.9 | 343.9 | 88 KO, 4 T win / 3 KO, 5 T loss |
| **Aleatorio** | 1 | 81.00 % | [72.2, 87.5] | +60.23 ± 70.2 | 166.4 | 106.2 | 346.1 | 79 KO, 2 T win / 17 KO, 2 T loss |
| **Rainbow D4 (10M)** | **4** | **87.00 %** | [79.0, 92.2] | **+83.26 ± 66.1** | 170.7 | 87.5 | 294.1 | 84 KO, 3 T win / 11 KO, 2 T loss |
| **PPO D4 (10M)** | **4** | **81.00 %** | [72.2, 87.5] | **+65.24 ± 71.6** | 168.7 | 103.4 | 316.6 | 78 KO, 3 T win / 19 KO loss |
| **PPO D7 (10M)** | **4** | 75.00 % | [65.7, 82.5] | +47.06 ± 87.5 | 156.0 | 109.0 | 357.2 | 74 KO, 1 T win / 21 KO, 4 T loss |
| **Aleatorio** | **4** | 45.00 % | [35.6, 54.8] | -6.67 ± 64.9 | 146.7 | 153.3 | 361.1 | 44 KO, 1 T win / 55 KO loss |
| **Rainbow D4 (10M)** | 7 | 34.00 % | [25.5, 43.7] | **-16.28 ± 68.6** | 139.0 | 155.2 | 350.0 | 32 KO, 2 T win / 60 KO, 6 T loss |
| **PPO D4 (10M)** | 7 | **39.00 %** | [30.0, 48.8] | -24.71 ± 84.1 | 126.8 | 151.6 | 328.0 | 39 KO win / 59 KO, 2 T loss |
| **PPO D7 (10M)** | 7 | 32.00 % | [23.7, 41.7] | -47.98 ± 96.6 | 106.8 | 154.8 | 345.2 | 30 KO, 2 T win / 68 KO loss |
| **Aleatorio** | 7 | 4.00 % | [1.6, 9.8] | -89.14 ± 51.2 | 86.1 | 175.2 | 295.5 | 4 KO win / 96 KO loss |

### Contraste con Protocolo Determinista Oficial (`deterministic=True`, 4 `.state` fijos × 25)

| Agente | Dif. 1 (Det vs Indep) | Dif. 4 (Det vs Indep) | Dif. 7 (Det vs Indep) |
|---|---:|---:|---:|
| **Rainbow D4 (10M)** | 100 % vs 100 % | **100 % vs 87 %** | 50 % vs 34 % |
| **PPO D4 (10M)** | 100 % vs 88 % | 75 % vs **81 %** | 50 % vs 39 % |
| **PPO D7 (10M)** | 75 % vs 92 % | 50 % vs **75 %** | 25 % vs 32 % |
| **Rainbow D4 (3M)** | 100 % vs 100 % | 75 % vs 80 % | **100 % vs 44 %** |
| **Rainbow D7 (3M)** | **100 % vs 64 %** | 50 % vs 60 % | **75 % vs 26 %** |
| **Aleatorio** | 85 % vs 81 % | 47 % vs 45 % | 5 % vs 4 % |

---

## 3. Comparativa a Igual Presupuesto: `3M` Timesteps (`MEDIDO`)

| Agente | Dif. | Win Rate (%) | IC 95 % Wilson | $\Delta HP$ neto (media ± std) | Duración (pasos) |
|---|---:|---:|---:|---:|---:|
| **Rainbow D4 (3M)** | 1 | **100.00 %** | [96.3, 100.0] | **+123.57 ± 40.7** | 245.4 |
| **Rainbow D7 (3M)** | 1 | 64.00 % | [54.2, 72.7] | +31.88 ± 84.8 | 502.9 |
| **Rainbow D4 (3M)** | 4 | **80.00 %** | [71.1, 86.7] | **+69.84 ± 67.2** | 294.1 |
| **Rainbow D7 (3M)** | 4 | 60.00 % | [50.2, 69.1] | +28.13 ± 73.3 | 471.4 |
| **Rainbow D4 (3M)** | 7 | **44.00 %** | [34.7, 53.8] | **-3.90 ± 76.0** | 312.8 |
| **Rainbow D7 (3M)** | 7 | 26.00 % | [18.4, 35.4] | -49.01 ± 78.7 | 434.6 |

---

## 4. Evolución por Hitos en Dificultad 4 (`MEDIDO`)

| Checkpoint | Presupuesto | Win Rate (%) | IC 95 % Wilson | $\Delta HP$ neto medio |
|---|---:|---:|---:|---:|
| Rainbow D4 (3M) | 3,000,000 | 80.00 % | [71.1, 86.7] | +69.84 |
| Rainbow D4 (6M) | 6,000,000 | 81.00 % | [72.2, 87.5] | +67.39 |
| **Rainbow D4 (7M)** | 7,000,000 | **91.00 %** | [83.8, 95.2] | +86.62 |
| **Rainbow D4 (8M)** | 8,000,000 | 88.00 % | [80.2, 93.0] | **+100.79** |
| Rainbow D4 (9M) | 9,000,000 | 84.00 % | [75.6, 89.9] | +81.85 |
| Rainbow D4 (10M) | 10,000,000 | 87.00 % | [79.0, 92.2] | +83.26 |
| PPO D4 (9M) | 9,000,960 | 76.00 % | [66.8, 83.3] | +28.54 |
| **PPO D4 (10M)** | 10,002,432 | **81.00 %** | [72.2, 87.5] | **+65.24** |

- **TensorBoard (`Rainbow D4`, tramo `6M -> 10M`, `16,009` episodios registrados):**
  - `combat/win_rate_window`: media `91.3 %` (`6.1–6.5M`, tras llenar la ventana inicial) → **`94.3 %`** (`9.5–10.0M`).
  - `combat/net_hp_diff_mean`: media `+106.8` (`6.1–6.5M`) → **`+111.4`** (`9.5–10.0M`).
  - `rollout/ep_rew_mean`: media `119.8` (`6.1–6.5M`) → **`128.2`** (`9.5–10.0M`).
  - `train/loss`: descenso sostenido de media `2.35` (`6.1–6.5M`) → **`2.10`** (`9.5–10.0M`).

---

## 5. Arquitectura e Infraestructura (`IMPLEMENTADO` / `MEDIDO`)

- **PPO (`142,095` parámetros entrenables, `1.66 MB`):** Actor-Crítico MLP `2×256` (`Tanh`), entrenado en paralelo con `SubprocVecEnv` (`n_envs=8`, `n_steps=256`, `batch_size=256`).
- **Rainbow DQN (`725,498` parámetros en `online_net`, `4.03 MB`):** MLP `2×256` + Dueling `NoisyLinear` + C51 (`51` átomos, soporte `[-250, 250]`), `n_step=3`, `buffer_size=500,000`, `1` entorno.
- **Escalado paralelo ([fps_profile.json](file:///home/martin/hadoken-rl/reports/fps_profile.json), `frame_skip=4`):**
  - `1` env: `540.7 SPS` (`2,162.9 FPS` emulados, `1.00x`)
  - `8` envs (óptimo): **`1,929.7 SPS`** (**`7,718.7 FPS` emulados**, **`3.57x`** *speedup*).

---

## 6. Transparencia: Diferencias entre [contexto_proyecto_street_fighter_rl.md](file:///home/martin/hadoken-rl/contexto_proyecto_street_fighter_rl.md) y lo `IMPLEMENTADO`

1. **Presupuesto de entrenamiento:** `DEFINIDO EN LA PRESENTACIÓN` era `1M` timesteps (Hito S10); los checkpoints finales alcanzan `10M` (`PPO D4`, `Rainbow D4`, `PPO D7`) y `3M` (`Rainbow D7`).
2. **Vector de observación (12 dimensiones en [ram_layout.json](file:///home/martin/hadoken-rl/configs/ram_layout.json)):** no incluye variables de estado de animación; utiliza `(x, y)` de ambos jugadores, HP, `timer` BCD, IDs de personaje y diferencias `(dx, dy, health_diff)`.
3. **Resolución temporal:** [factory.py](file:///home/martin/hadoken-rl/src/hadoken_rl/envs/factory.py) fija `frame_skip=1` en `BaseEnv` y [action_wrapper.py](file:///home/martin/hadoken-rl/src/hadoken_rl/envs/action_wrapper.py) mantiene cada macroacción durante `hold_frames=4` (`6` frames para `HADOKEN` y `SHORYUKEN`).
4. **Baseline aleatorio en Dif. 4:** el `12 %` de la presentación era un valor ilustrativo; medido sobre la ROM en rondas de 1 round contra 4 rivales, el agente aleatorio obtiene `45 %` en Dif. 4 y `4 %` en Dif. 7.

---

## 7. Gráficos Generados (`reports/presentation_plots/`)

1. [01_comparativa_10M_generalizacion.png](file:///home/martin/hadoken-rl/reports/presentation_plots/01_comparativa_10M_generalizacion.png) — Comparativa 10M vs 10M (Win Rate con IC 95 % y $\Delta HP$ neto en Dif. 1, 4 y 7).
2. [02_protocolo_determinista_vs_independiente.png](file:///home/martin/hadoken-rl/reports/presentation_plots/02_protocolo_determinista_vs_independiente.png) — Efecto del determinismo: protocolo oficial vs 100 combates independientes.
3. [03_desglose_rivales_y_dano_10M.png](file:///home/martin/hadoken-rl/reports/presentation_plots/03_desglose_rivales_y_dano_10M.png) — Heatmap por rival (`ChunLi`, `Guile`, `Ken`, `Zangief`) y balance de daño / K.O.
4. [04_comparativa_3M_vs_3M_rainbow.png](file:///home/martin/hadoken-rl/reports/presentation_plots/04_comparativa_3M_vs_3M_rainbow.png) — Comparativa justa a 3M (`Rainbow D4 3M` vs `Rainbow D7 3M`).
5. [05_curva_evolucion_rainbow_d4.png](file:///home/martin/hadoken-rl/reports/presentation_plots/05_curva_evolucion_rainbow_d4.png) — Evolución por hitos (`3M -> 10M`) en Dif. 4.
6. [06_curvas_entrenamiento_0M_10M_D4.png](file:///home/martin/hadoken-rl/reports/presentation_plots/06_curvas_entrenamiento_0M_10M_D4.png) — Curvas de entrenamiento 0M–10M en Dif. 4 (Rainbow vs PPO vs Aleatorio: Win Rate, ΔHP, recompensa, loss).
8. [08_curvas_entrenamiento_D7.png](file:///home/martin/hadoken-rl/reports/presentation_plots/08_curvas_entrenamiento_D7.png) — Igual en Dif. 7 (PPO 0–10M, Rainbow 0–3M, Aleatorio).
7. [07_infraestructura_y_arquitectura.png](file:///home/martin/hadoken-rl/reports/presentation_plots/07_infraestructura_y_arquitectura.png) — Escalado `SubprocVecEnv` y comparación de capacidad de red.
