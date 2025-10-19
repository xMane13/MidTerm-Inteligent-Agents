# ===== Makefile: TD + MC para LunarLander y FetchReach =====
.PHONY: install init video-deps demo-lander-td demo-lander-mc demo-fetch-td demo-fetch-mc demos demos-td demos-mc

PYTHON ?= python
PIP    ?= pip
ROOT   := $(shell pwd)
export PYTHONPATH := $(ROOT)
TS := $(shell date +%Y%m%d_%H%M%S)

install:
	$(PIP) install -r requirements.txt

# Marca paquetes para imports (src.*) y asegura que Python vea ./src
init:
	@touch src/__init__.py src/envs/__init__.py src/algorithms/__init__.py src/fetch_reach/__init__.py src/lunar_lander/__init__.py

# MoviePy/FFmpeg para RecordVideo + extras de Gymnasium
video-deps:
	$(PIP) install "gymnasium[other]" moviepy imageio-ffmpeg

# ---------- TD DEMOS ----------
demo-lander-td: init video-deps
	mkdir -p runs/tdq_lander demos/videos/lander-td-$(TS)
	$(PYTHON) src/lunar_lander/TD_lunar_lander_final.py --mode both --episodes 5000 --out_dir runs/tdq_lander --render_mode none
	$(PYTHON) scripts/record_lunar_video.py --q_path runs/tdq_lander/lander_q_stable.npz --out demos/videos/lander-td-$(TS) --episodes 1

demo-fetch-td: init video-deps
	mkdir -p runs/fetch demos/videos/fetch-td-$(TS)
	$(PYTHON) -m src.fetch_reach.train_fetchreach --episodes 2000 --use_dense 1 --q_out runs/fetch/q_table.npy --log_csv runs/fetch/train.csv
	$(PYTHON) scripts/record_fetch_video.py --policy qtable --q_path runs/fetch/q_table.npy --out demos/videos/fetch-td-$(TS) --episodes 1

# ---------- MC DEMOS ----------
# Nota: mc_firstvisit_lunar.py NO guarda video; ejecuta entrenamiento/metricas.
demo-lander-mc: init
	$(PYTHON) src/lunar_lander/mc_firstvisit_lunar.py 3000 false 0

# mc_gym_rob.py suele grabar video con RecordVideo dentro del propio script.
# Si lo deja en demos/videos/, lo movemos a una subcarpeta para no pisar otros videos.
demo-fetch-mc: init video-deps
	mkdir -p demos/videos/fetch-mc-$(TS)
	# Ejecuta MC en FetchReach (usa defaults del script)
	$(PYTHON) -m src.fetch_reach.mc_gym_rob || true
	# Mueve cualquier mp4 que haya dejado en demos/videos/ hacia la carpeta con timestamp:
	@if ls demos/videos/*.mp4 >/dev/null 2>&1; then \
	   echo "Moviendo videos MC de FetchReach a demos/videos/fetch-mc-$(TS)"; \
	   mv demos/videos/*.mp4 demos/videos/fetch-mc-$(TS)/ ; \
	 else \
	   echo "No se encontraron MP4 nuevos en demos/videos/ (mc_gym_rob puede haber guardado en otra ruta)."; \
	 fi

# ---------- AGRUPADOS ----------
demos-td: install demo-lander-td demo-fetch-td
demos-mc: install demo-lander-mc demo-fetch-mc

# Ejecuta TODO: TD + MC (ambos entornos)
demos: demos-td demos-mc
# ===== fin =====
