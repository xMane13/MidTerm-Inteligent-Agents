# Tutorial 01 — Setup & Smoke Test

## 1) Crear ambiente
- **pip**: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- **conda**: `conda env create -f environment.yml && conda activate rl-gym`

> **MuJoCo** (FetchReach) requiere drivers de video (X11/GL). En servidores headless, considera usar `xvfb-run`.

## 2) Prueba rápida LunarLander
```bash
python src/lunar_lander/TD_lunar_lander_final.py --mode train --episodes 2000 --out_dir runs/tdq_lander --render_mode none
```

## 3) Prueba rápida FetchReach
```bash
python src/fetch_reach/train_fetchreach.py --episodes 2000 --use_dense 1 --q_out runs/fetch/q_table.npy
python src/fetch_reach/eval_fetchreach.py --q_path runs/fetch/q_table.npy --episodes 50
```
