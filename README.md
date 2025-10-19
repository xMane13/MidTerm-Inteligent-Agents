# RL Gym Experiments (LunarLander & FetchReach)

Repo estructurado para tus experimentos de *Reinforcement Learning* con **Gymnasium**:
- **LunarLander-v3**: Q-learning tabular estable (TD) y Monte Carlo First-Visit.
- **FetchReach-v4** (Robotics): Q-learning tabular con wrappers y discretización sencilla.

Incluye **demos**, **videos**, y **tutoriales paso a paso**.

---

## 📁 Estructura

```
.
├─ src/
│  ├─ algorithms/
│  │  └─ q_learning.py
│  ├─ envs/
│  │  ├─ robotics_wrappers.py
│  │  └─ discretizer.py
│  ├─ lunar_lander/
│  │  ├─ TD_lunar_lander_final.py
│  │  └─ mc_firstvisit_lunar.py
│  └─ fetch_reach/
│     ├─ train_fetchreach.py
│     ├─ eval_fetchreach.py
│     └─ mc_gym_rob.py
├─ scripts/
│  ├─ record_lunar_video.py
│  └─ record_fetch_video.py
├─ demos/
│  └─ videos/  (salida .mp4)
├─ tutorials/
│  ├─ 01_setup.md
│  ├─ 02_lunar_lander_walkthrough.md
│  └─ 03_fetch_reach_walkthrough.md
├─ assets/
├─ requirements.txt
├─ environment.yml
├─ Makefile
├─ LICENSE
└─ .gitignore
```

---

## 🚀 Instalación rápida

**Opción A (pip):**
```bash
python -m venv .venv
source ./.venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Opción B (Conda):**
```bash
conda env create -f environment.yml
conda activate rl-gym
```

> **Notas**:
> - Para *FetchReach* necesitas **MuJoCo** (incluido vía `mujoco`), pero en algunos sistemas puede requerir librerías del sistema (X11/GL).  
> - Para *LunarLander* se instala `gymnasium[box2d]` (Box2D).

---

## 🧠 Demos: comandos esenciales

### LunarLander (TD Q-learning estable)
Entrena + evalúa + guarda todo en `runs/tdq_lander`:
```bash
python src/lunar_lander/TD_lunar_lander_final.py --mode both --episodes 5000 --out_dir runs/tdq_lander
```

Graba un video (1 episodio) con la Q aprendida:
```bash
python scripts/record_lunar_video.py --q_path runs/tdq_lander/lander_q_stable.npz --out demos/videos --episodes 1
```

### LunarLander (Monte Carlo First-Visit)
```bash
python src/lunar_lander/mc_firstvisit_lunar.py 2000 false 42
```

### FetchReach (Q-learning con wrappers)
Entrenamiento (con recompensa densa para estabilidad):
```bash
python src/fetch_reach/train_fetchreach.py --episodes 20000 --use_dense 1 --q_out runs/fetch/q_table.npy --log_csv runs/fetch/train.csv
```
Evaluación (recompensa *sparse*, éxito real):
```bash
python src/fetch_reach/eval_fetchreach.py --q_path runs/fetch/q_table.npy --episodes 100
```

Grabar video de política (usa `RecordVideo`):
```bash
python scripts/record_fetch_video.py --policy mc --seed 1 --out demos/videos
# o si ya tienes Q-table de train_fetchreach, usa --policy qtable
```

> Los scripts de `scripts/` usan las mismas envolturas que tus programas para grabar `.mp4` automáticos.

---

## 🧪 Makefile (atajos)
```bash
make install            # pip install -r requirements.txt
make demo-lander        # entrena + graba video de LunarLander
make demo-fetch         # entrena + graba video de FetchReach
make demos              # corre ambos demos y genera videos en demos/videos
```

---

## 📚 Tutoriales
- `tutorials/01_setup.md`: instalación, troubleshooting (MuJoCo/Box2D), test rápido.
- `tutorials/02_lunar_lander_walkthrough.md`: flujo de entrenamiento/evaluación, dónde mirar métricas, cómo interpretar MA100 y success rate.
- `tutorials/03_fetch_reach_walkthrough.md`: wrappers, discretización de deltas, éxito *sparse* vs recompensa *densa*, y cómo cortar episodios al éxito.

---

## 📝 Referencias de código (tus archivos originales)
- Agente tabular Q-learning (`src/algorithms/q_learning.py`).
- Wrappers y discretización de delta para FetchReach (`src/envs/robotics_wrappers.py`, `src/envs/discretizer.py`).
- Entrenamiento/evaluación para FetchReach y LunarLander (carpetas respectivas).

---

## 📤 Publicar en GitHub
1. Crea el repositorio en GitHub (vacío).
2. En tu máquina:
```bash
git init
git remote add origin <URL-DEL-REPO>
git add .
git commit -m "Initial commit: RL Gym Experiments (LunarLander & FetchReach)"
git branch -M main
git push -u origin main
```
3. Sube los **videos** como *release assets* o mantenlos ignorados por Git (ya están en `.gitignore`).

---

¡Listo! Revisa `tutorials/` para un recorrido detallado y usa `make demos` para generar videos de ejemplo.
