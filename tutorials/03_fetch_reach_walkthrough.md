# Tutorial 03 — FetchReach (Wrappers + Q-learning tabular)

## 1) Entrenamiento con recompensa densa
```bash
python src/fetch_reach/train_fetchreach.py --episodes 20000 --use_dense 1 --q_out runs/fetch/q_table.npy --log_csv runs/fetch/train.csv
```

## 2) Evaluación con recompensa *sparse*
```bash
python src/fetch_reach/eval_fetchreach.py --q_path runs/fetch/q_table.npy --episodes 100
```

## 3) Video de política
```bash
python scripts/record_fetch_video.py --policy qtable --q_path runs/fetch/q_table.npy --out demos/videos --episodes 1
```

> Si prefieres la versión `mc_gym_rob.py`, ejecútala y usa el `RecordVideo` integrado (ver archivo).
