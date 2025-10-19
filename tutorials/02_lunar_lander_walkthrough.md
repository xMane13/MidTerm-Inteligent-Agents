# Tutorial 02 — LunarLander (TD Q-learning & MC)

## 1) Entrenar (TD Q-learning)
```bash
python src/lunar_lander/TD_lunar_lander_final.py --mode train --episodes 5000 --out_dir runs/tdq_lander
```
- Guarda `lander_q_stable.npz` con la Q-table + bins.
- Exporta CSVs de rewards y success_rate (bloques de 100).

## 2) Evaluar y grabar video
```bash
python src/lunar_lander/TD_lunar_lander_final.py --mode eval --out_dir runs/tdq_lander --render_mode none
python scripts/record_lunar_video.py --q_path runs/tdq_lander/lander_q_stable.npz --out demos/videos --episodes 1
```

## 3) Monte Carlo (opcional)
```bash
python src/lunar_lander/mc_firstvisit_lunar.py 3000 false 0
```
