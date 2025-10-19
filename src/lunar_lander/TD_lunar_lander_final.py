#!/usr/bin/env python3
import argparse
import csv
import os
import time
from typing import Dict, List
from collections import defaultdict

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# ============================
# Utilidades de archivos/plots
# ============================
def ensure_outdir(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

def path_in(out_dir: str, name: str) -> str:
    return name if os.path.isabs(name) else os.path.join(out_dir, name)

def savefig(path: str):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

# ============================
# 1) Discretización y bins
# ============================
def build_bins():
    """Edges UNIFORMES (n_edges -> n_edges+1 bins). Config estable."""
    x_edges      = np.linspace(-1.0,  1.0, 10)   # X
    ydot_edges   = np.linspace(-1.8,  1.8, 12)   # y_dot
    ang_edges    = np.linspace(-1.2,  1.2, 14)   # theta
    angvel_edges = np.linspace(-3.0,  3.0, 14)   # theta_dot
    return (x_edges, ydot_edges, ang_edges, angvel_edges)

def discretize_state(state, x_edges, ydot_edges, ang_edges, angvel_edges):
    """Estado continuo -> tupla discreta (x, y_dot, angle, ang_vel)."""
    x      = np.clip(state[0],  x_edges[0],      x_edges[-1])
    y_dot  = np.clip(state[3],  ydot_edges[0],   ydot_edges[-1])
    angle  = np.clip(state[4],  ang_edges[0],    ang_edges[-1])
    angvel = np.clip(state[5],  angvel_edges[0], angvel_edges[-1])
    xb   = np.digitize(x,      x_edges)
    ydb  = np.digitize(y_dot,  ydot_edges)
    ab   = np.digitize(angle,  ang_edges)
    adb  = np.digitize(angvel, angvel_edges)
    return (xb, ydb, ab, adb)

# ============================
# 2) Q-learning (train)
# ============================
def td_q_learning_control(env,
                          num_episodes: int,
                          alpha: float = 0.08,
                          gamma: float = 0.99,
                          eps_start: float = 1.0,
                          eps_end: float = 0.05,
                          eps_decay_portion: float = 0.95,
                          seed: int = 0):
    """
    Entrena Q-learning (off-policy) con ε-decay lineal y α constante.
    Devuelve Q, bins, rewards, success_rates(100), ma100 y dq_per_episode.
    """
    np.random.seed(seed)
    env.reset(seed=seed)

    bins = build_bins()
    n_actions = env.action_space.n
    Q = defaultdict(lambda: np.zeros(n_actions, dtype=np.float32))

    rewards, success_rates = [], []
    success_count = 0

    ma_window = 100
    ma100 = []
    dq_per_episode = []  # ΔQ promedio por episodio

    print(f"Entrenando (TD Q-learning, config estable) seed={seed} ...")
    for i in range(1, num_episodes + 1):
        if i % 1000 == 0:
            print(f"  Episodio: {i}/{num_episodes} (seed={seed})")

        # ε-decay lineal
        frac = min(1.0, i / (eps_decay_portion * num_episodes))
        epsilon_t = eps_end + (eps_start - eps_end) * (1.0 - frac)

        obs, _ = env.reset(seed=seed + i)
        done = False
        ep_ret = 0.0

        # Acumuladores de ΔQ del episodio
        dq_sum = 0.0
        dq_count = 0

        while not done:
            s = discretize_state(obs, *bins)

            # ε-greedy
            if np.random.rand() < epsilon_t:
                a = env.action_space.sample()
            else:
                a = int(np.argmax(Q[s]))

            next_obs, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            s2 = discretize_state(next_obs, *bins)

            # Target Q-learning
            td_target = r if done else (r + gamma * np.max(Q[s2]))

            # Actualización y medición ΔQ
            old_q = Q[s][a]
            new_q = old_q + alpha * (td_target - old_q)
            Q[s][a] = new_q
            dq_sum += abs(new_q - old_q)
            dq_count += 1

            obs = next_obs
            ep_ret += r

        rewards.append(ep_ret)
        if ep_ret >= 200.0:
            success_count += 1
        if i % 100 == 0:
            success_rates.append(success_count / 100.0)
            success_count = 0
        if i >= ma_window:
            ma100.append(float(np.mean(rewards[i - ma_window:i])))

        dq_per_episode.append(dq_sum / dq_count if dq_count > 0 else 0.0)

    return Q, bins, rewards, success_rates, ma100, dq_per_episode

# ============================
# 3) Guardar / Cargar Q-table
# ============================
def save_q_npz(path: str, Q: Dict[tuple, np.ndarray], bins, n_actions: int):
    """Guarda Q-table (keys y values), bins y n_actions en un .npz comprimido."""
    if not Q:
        raise ValueError("Q está vacío; nada que guardar.")
    py_keys = list(Q.keys())                                 # lista de tuplas Python
    keys = np.array(py_keys, dtype=np.int16)                 # (N, 4)
    values = np.stack([Q[k] for k in py_keys], axis=0).astype(np.float32)  # (N, n_actions)
    x_edges, ydot_edges, ang_edges, angvel_edges = bins
    np.savez_compressed(
        path,
        keys=keys, values=values,
        x_edges=x_edges, ydot_edges=ydot_edges,
        ang_edges=ang_edges, angvel_edges=angvel_edges,
        n_actions=np.int16(n_actions),
    )
    print(f"Q guardada en: {path}  (estados: {len(keys)}, acciones: {n_actions})")

def load_q_npz(path: str):
    """Carga Q, bins y n_actions desde un .npz guardado con save_q_npz."""
    data = np.load(path, allow_pickle=False)
    keys = data["keys"]
    values = data["values"]
    n_actions = int(data["n_actions"])
    bins = (data["x_edges"], data["ydot_edges"], data["ang_edges"], data["angvel_edges"])
    Q = {}
    for k, v in zip(keys, values):
        Q[tuple(int(x) for x in k.tolist())] = v.astype(np.float32)
    print(f"Cargada Q desde: {path}  (estados: {len(Q)}, acciones: {n_actions})")
    return Q, bins, n_actions

# ============================
# 4) Evaluación (con/ sin render)
# ============================
def evaluate_greedy(env_id: str,
                    Q: Dict[tuple, np.ndarray],
                    bins,
                    episodes: int = 10,
                    max_steps: int = 1000,
                    render_mode: str = "human",
                    fps: int = 50,
                    seed: int = 123,
                    out_dir: str = "."):
    """Evalúa GREEDY. Devuelve lista de retornos y success_rate. Guarda eval_returns.csv."""
    rm = None if render_mode == "none" else render_mode
    env = gym.make(env_id, render_mode=rm)
    n_actions = env.action_space.n
    returns, successes = [], 0

    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_ret = 0.0
        steps = 0
        while not done and steps < max_steps:
            s = discretize_state(obs, *bins)
            a = int(np.argmax(Q.get(s, np.zeros(n_actions, dtype=np.float32))))
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            ep_ret += r
            steps += 1
            if render_mode == "human":
                time.sleep(1.0 / fps)
        returns.append(ep_ret)
        if ep_ret >= 200.0:
            successes += 1
        print(f"[Eval {ep}] return={ep_ret:.1f}")

    env.close()
    avg_ret = float(np.mean(returns))
    med_ret = float(np.median(returns))
    success_rate = successes / episodes
    print(f"Evaluación: media={avg_ret:.1f}  mediana={med_ret:.1f}  success_rate={success_rate*100:.1f}%")

    # Guardar CSV de evaluación
    eval_csv = path_in(out_dir, "eval_returns.csv")
    with open(eval_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eval_episode", "return"])
        for i, r in enumerate(returns, start=1):
            w.writerow([i, float(r)])
    print(f"CSV guardado: {eval_csv}")

    return returns, success_rate

# ============================
# 5) Métricas de convergencia
# ============================
def estimate_convergence_episode(ma100: List[float], target_level: float = 0.0, window: int = 100):
    """Convergence speed (return): primer episodio donde MA100 >= target_level."""
    for idx, val in enumerate(ma100):
        if val >= target_level:
            return idx + window  # ma100[0] corresponde al episodio #window
    return None

def estimate_success_convergence(success_rates, block_size: int = 100, threshold: float = 0.01):
    """Convergence speed (éxito): primer bloque con success_rate >= threshold."""
    for i, sr in enumerate(success_rates, start=1):
        if sr >= threshold:
            return i * block_size
    return None

def estimate_qdelta_convergence(dq_list, window: int = 200, eps: float = 1e-3, patience: int = 3):
    """
    Convergencia por 'value stability':
    Primer episodio donde la media móvil de ΔQ (ventana=window) cae por debajo de 'eps'
    y se mantiene por 'patience' ventanas consecutivas.
    """
    if len(dq_list) < window:
        return None
    roll = np.convolve(dq_list, np.ones(window)/window, mode='valid')
    below = roll < eps
    streak = 0
    for i, ok in enumerate(below):
        streak = streak + 1 if ok else 0
        if streak >= patience:
            first_ok_i = i - patience + 1
            ep_at_first_ok = first_ok_i + window
            return ep_at_first_ok
    return None

# ============================
# 6) Visualización de política (guardada a archivo)
# ============================
def visualize_policy(Q, bins, save_path: str):
    """Heatmap de la política greedy en (x, y_dot) con θ=0, θ̇=0. Se guarda en archivo."""
    x_edges, ydot_edges, ang_edges, angvel_edges = bins
    fixed_angle_bin   = np.digitize(0.0, ang_edges)
    fixed_ang_vel_bin = np.digitize(0.0, angvel_edges)

    n_actions = len(next(iter(Q.values()))) if len(Q) > 0 else 4

    grid = np.zeros((len(ydot_edges), len(x_edges)), dtype=int)
    for i, ydot_edge in enumerate(ydot_edges):
        for j, x_edge in enumerate(x_edges):
            s = (
                np.digitize(np.clip(x_edge,   x_edges[0],   x_edges[-1]),   x_edges),
                np.digitize(np.clip(ydot_edge,ydot_edges[0],ydot_edges[-1]),ydot_edges),
                fixed_angle_bin,
                fixed_ang_vel_bin
            )
            grid[i, j] = int(np.argmax(Q.get(s, np.zeros(n_actions, dtype=np.float32))))

    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(
        np.flipud(grid),
        xticklabels=np.round(x_edges, 2),
        yticklabels=np.round(np.flipud(ydot_edges), 2),
        cmap="viridis",
        cbar=True
    )
    plt.xlabel("Posición X (edges)")
    plt.ylabel("Velocidad vertical y_dot (edges, invertido)")
    plt.title("Política Greedy (θ=0, θ̇=0) en (x, y_dot)")
    cbar = ax.collections[0].colorbar
    cbar.set_ticks([0, 1, 2, 3])
    cbar.set_ticklabels(['0: Nada', '1: Izq', '2: Principal', '3: Der'])
    savefig(save_path)
    print(f"Figura guardada: {save_path}")

# ============================
# 7) Guardar CSVs de training
# ============================
def save_training_csvs(out_dir: str,
                       rewards: List[float], ma100: List[float],
                       success_rates: List[float],
                       rewards_csv_name="rewards_log.csv",
                       success_csv_name="success_rates_100.csv"):
    """
    Guarda:
      - rewards_log.csv: episodio, reward, ma100 (vacío hasta 99)
      - success_rates_100.csv: block_end_episode, success_rate
    """
    rewards_csv_path = path_in(out_dir, rewards_csv_name)
    success_csv_path = path_in(out_dir, success_csv_name)

    with open(rewards_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "ma100"])
        for ep, r in enumerate(rewards, start=1):
            if ep >= 100:
                ma = ma100[ep - 100]
                writer.writerow([ep, float(r), float(ma)])
            else:
                writer.writerow([ep, float(r), ""])
    print(f"CSV guardado: {rewards_csv_path}")

    with open(success_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["block_end_episode", "success_rate"])
        for i, sr in enumerate(success_rates, start=1):
            writer.writerow([i * 100, float(sr)])
    print(f"CSV guardado: {success_csv_path}")

def save_qdelta_csv(out_dir: str, dq_list, window=200, name="qdelta_log.csv"):
    """
    Guarda CSV con:
      - episode
      - dq_mean (ΔQ ep promedio)
      - dq_ma_window (media móvil de ΔQ con 'window'; vacío hasta tener ventana)
    """
    path = path_in(out_dir, name)
    dq_ma = []
    if len(dq_list) >= window:
        kernel = np.ones(window)/window
        dq_ma = np.convolve(dq_list, kernel, mode='valid')

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "dq_mean", f"dq_ma_{window}"])
        for ep, dq in enumerate(dq_list, start=1):
            if ep >= window:
                w.writerow([ep, float(dq), float(dq_ma[ep - window])])
            else:
                w.writerow([ep, float(dq), ""])
    print(f"CSV guardado: {path}")

# ============================
# 8) CLI + modos (incluye multiseed)
# ============================
def parse_args():
    ap = argparse.ArgumentParser(description="TD Q-learning para LunarLander-v3 (discretización tabular + métricas)")

    ap.add_argument("--mode", choices=["train", "eval", "both", "multi"], default="both",
                    help="Entrenar, evaluar, ambos o multiseed.")
    ap.add_argument("--env_id", type=str, default="LunarLander-v3")

    # Carpeta de salida
    ap.add_argument("--out_dir", type=str, default="runs/tdq_lander",
                    help="Carpeta donde guardar Q, CSVs y figuras.")
    ap.add_argument("--show_plots", action="store_true",
                    help="Además de guardar, mostrar figuras en pantalla.")

    # Hiperparámetros
    ap.add_argument("--episodes", type=int, default=40000)
    ap.add_argument("--alpha", type=float, default=0.08)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_portion", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)

    # Multiseed
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="Lista de semillas para --mode multi.")
    ap.add_argument("--save_q_prefix", type=str, default="lander_q_stable",
                    help="Prefijo para guardar Q por seed en modo multi.")

    # Guardado/carga
    ap.add_argument("--save_q", type=str, default="lander_q_stable.npz")
    ap.add_argument("--load_q", type=str, default="lander_q_stable.npz")

    # Eval/render
    ap.add_argument("--eval_episodes", type=int, default=10)
    ap.add_argument("--render_mode", choices=["none", "human"], default="human")
    ap.add_argument("--fps", type=int, default=50)

    # CSVs
    ap.add_argument("--rewards_csv", type=str, default="rewards_log.csv")
    ap.add_argument("--success_csv", type=str, default="success_rates_100.csv")
    ap.add_argument("--qdelta_csv", type=str, default="qdelta_log.csv")

    # Convergencia
    ap.add_argument("--ma_target", type=float, default=0.0)
    ap.add_argument("--success_threshold", type=float, default=0.01)
    ap.add_argument("--qdelta_window", type=int, default=200)
    ap.add_argument("--qdelta_eps", type=float, default=1e-3)
    ap.add_argument("--qdelta_patience", type=int, default=3)

    return ap.parse_args()

def run_multi(args):
    ensure_outdir(args.out_dir)
    print(f"== Multiseed: {args.seeds} ==")
    all_ma100 = []
    summary_rows = []
    episodes = args.episodes

    for s in args.seeds:
        env = gym.make(args.env_id)
        Q, bins, rewards, success_rates, ma100, dq_per_episode = td_q_learning_control(
            env,
            num_episodes=episodes,
            alpha=args.alpha, gamma=args.gamma,
            eps_start=args.eps_start, eps_end=args.eps_end,
            eps_decay_portion=args.eps_decay_portion,
            seed=s
        )
        env.close()

        # Métricas por seed
        avg_last100 = float(np.mean(rewards[-100:]))
        sr_last100 = float(np.mean([1 if r >= 200 else 0 for r in rewards[-100:]]))
        conv_ep = estimate_convergence_episode(ma100, target_level=args.ma_target, window=100)
        succ_conv_ep = estimate_success_convergence(success_rates, block_size=100, threshold=args.success_threshold)
        conv_q = estimate_qdelta_convergence(dq_per_episode,
                                             window=args.qdelta_window,
                                             eps=args.qdelta_eps,
                                             patience=args.qdelta_patience)

        print(f"[seed={s}] avg_last100={avg_last100:.1f}  success_last100={sr_last100*100:.1f}%  "
              f"conv_MA100={conv_ep}  conv_SR>={100*args.success_threshold:.1f}% -> {succ_conv_ep}  "
              f"conv_ΔQ={conv_q}")

        # Guardar Q/CSVs por seed
        save_q_npz(path_in(args.out_dir, f"{args.save_q_prefix}_seed{s}.npz"),
                   Q, bins, n_actions=env.action_space.n)
        save_training_csvs(args.out_dir, rewards, ma100, success_rates,
                           rewards_csv_name=f"rewards_log_seed{s}.csv",
                           success_csv_name=f"success_rates_100_seed{s}.csv")
        save_qdelta_csv(args.out_dir, dq_per_episode, window=args.qdelta_window,
                        name=f"qdelta_log_seed{s}.csv")

        # --- FIGURAS POR SEED (además del agregado) ---
        # 1) Curva de recompensas + MA100
        plt.figure(figsize=(12, 6))
        plt.plot(rewards, alpha=0.6, label='Return')
        if len(rewards) >= 100:
            ma = [np.mean(rewards[i-100:i]) for i in range(100, len(rewards)+1)]
            plt.plot(range(100, len(rewards)+1), ma, label='MA100')
        plt.xlabel("Episodes"); plt.ylabel("Return")
        plt.title(f"Seed {s} - Rewards")
        plt.grid(True); plt.legend()
        savefig(path_in(args.out_dir, f"rewards_curve_seed{s}.png"))

        # 2) Tasa de éxito (bloques de 100)
        plt.figure(figsize=(12, 6))
        xs = list(range(100, episodes + 1, 100))
        plt.plot(xs, success_rates, marker='o')
        plt.xlabel("Episodes"); plt.ylabel("Success rate")
        plt.title(f"Seed {s} - Success rate (blocks of 100)")
        plt.grid(True)
        ax = plt.gca()
        ax.set_yticklabels(['{:.0f}%'.format(y*100) for y in ax.get_yticks()])
        savefig(path_in(args.out_dir, f"success_rate_seed{s}.png"))

        # 3) Heatmap de política para la Q de esa seed
        visualize_policy(Q, bins, save_path=path_in(args.out_dir, f"policy_heatmap_seed{s}.png"))

        all_ma100.append(np.array(ma100, dtype=np.float32))
        summary_rows.append([
            s, avg_last100, sr_last100,
            conv_ep if conv_ep is not None else -1,
            succ_conv_ep if succ_conv_ep is not None else -1,
            conv_q if conv_q is not None else -1
        ])

    # Agregado MA100 (media ± std) y CSV resumen
    if len(all_ma100) > 0:
        ma100_mat = np.stack(all_ma100, axis=0)  # [num_seeds, episodes-99]
        mean_ma = ma100_mat.mean(axis=0)
        std_ma = ma100_mat.std(axis=0)
        xs = np.arange(100, episodes + 1)

        plt.figure(figsize=(12, 6))
        plt.plot(xs, mean_ma, label='MA100 (mean across seeds)')
        plt.fill_between(xs, mean_ma - std_ma, mean_ma + std_ma, alpha=0.3, label='±1 std')
        plt.xlabel("Episodes"); plt.ylabel("Return (MA100)")
        plt.title("Multiseed stability: MA100 mean ± std")
        plt.grid(True); plt.legend()
        savefig(path_in(args.out_dir, "ma100_multi.png"))
        print(f"Figura guardada: {path_in(args.out_dir, 'ma100_multi.png')}")

    with open(path_in(args.out_dir, "multi_seed_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "avg_return_last100", "success_rate_last100", "conv_ep_MA100", "conv_ep_success", "conv_ep_qdelta"])
        w.writerows(summary_rows)
    print(f"CSV guardado: {path_in(args.out_dir, 'multi_seed_summary.csv')}")

def main():
    args = parse_args()
    ensure_outdir(args.out_dir)

    Q = None
    bins = None

    if args.mode == "multi":
        run_multi(args)
        return

    if args.mode in ("train", "both"):
        env = gym.make(args.env_id)
        n_actions = env.action_space.n

        Q, bins, rewards, success_rates, ma100, dq_per_episode = td_q_learning_control(
            env,
            num_episodes=args.episodes,
            alpha=args.alpha, gamma=args.gamma,
            eps_start=args.eps_start, eps_end=args.eps_end,
            eps_decay_portion=args.eps_decay_portion,
            seed=args.seed
        )
        env.close()

        # --- MÉTRICAS DE ENTRENAMIENTO ---
        print("\n==== MÉTRICAS DE ENTRENAMIENTO ====")
        print(f"Episodios: {args.episodes}")
        print(f"Average return (últimos 100): {np.mean(rewards[-100:]):.1f}")
        print(f"Success rate (últimos 100): {100.0 * np.mean([1 if r>=200 else 0 for r in rewards[-100:]]):.1f}%")

        conv_ep = estimate_convergence_episode(ma100, target_level=args.ma_target, window=100)
        if conv_ep is not None:
            print(f"Convergence speed (MA100 ≥ {args.ma_target}): episodio ~{conv_ep}")
        else:
            print(f"Convergence speed (MA100 ≥ {args.ma_target}): no alcanzado")

        succ_conv_ep = estimate_success_convergence(success_rates, block_size=100, threshold=args.success_threshold)
        if succ_conv_ep is not None:
            print(f"Convergence speed (success rate ≥ {100*args.success_threshold:.1f}%): episodio ~{succ_conv_ep}")
        else:
            print(f"Convergence speed (success rate ≥ {100*args.success_threshold:.1f}%): no alcanzado")

        conv_q = estimate_qdelta_convergence(dq_per_episode,
                                             window=args.qdelta_window,
                                             eps=args.qdelta_eps,
                                             patience=args.qdelta_patience)
        if conv_q is not None:
            print(f"Convergence speed (ΔQ MA{args.qdelta_window} < {args.qdelta_eps} con paciencia={args.qdelta_patience}): episodio ~{conv_q}")
        else:
            print("Convergence speed (ΔQ): no alcanzado")

        # Guardar Q y CSVs
        save_q_npz(path_in(args.out_dir, args.save_q), Q, bins, n_actions=n_actions)
        save_training_csvs(args.out_dir, rewards, ma100, success_rates,
                           rewards_csv_name=args.rewards_csv,
                           success_csv_name=args.success_csv)
        save_qdelta_csv(args.out_dir, dq_per_episode, window=args.qdelta_window, name=args.qdelta_csv)

        # Figuras (guardar; mostrar si --show_plots)
        # 1) Recompensas
        plt.figure(figsize=(12, 6))
        plt.plot(rewards, label='Recompensa por Episodio', alpha=0.6)
        if len(rewards) >= 100:
            ma = [np.mean(rewards[i-100:i]) for i in range(100, len(rewards)+1)]
            plt.plot(range(100, len(rewards)+1), ma, color='red', label='Media Móvil (100)')
        plt.xlabel("Episodios"); plt.ylabel("Recompensa Total")
        plt.title("TD Q-learning (estable): Recompensa y Convergencia")
        plt.grid(True); plt.legend()
        savefig(path_in(args.out_dir, "rewards_curve.png"))
        if args.show_plots:
            plt.show()

        # 2) Tasa de éxito
        plt.figure(figsize=(12, 6))
        xs = list(range(100, args.episodes + 1, 100))
        plt.plot(xs, success_rates, marker='o')
        plt.xlabel("Episodios"); plt.ylabel("Tasa de Éxito")
        plt.title("Aterrizajes Exitosos (Recompensa ≥ 200)")
        plt.grid(True)
        ax = plt.gca(); ax.set_yticklabels(['{:.0f}%'.format(y*100) for y in ax.get_yticks()])
        savefig(path_in(args.out_dir, "success_rate.png"))
        if args.show_plots:
            plt.show()

        # 3) Heatmap de política
        visualize_policy(Q, bins, save_path=path_in(args.out_dir, "policy_heatmap.png"))

    if args.mode in ("eval", "both"):
        if Q is None or bins is None:
            Q, bins, _ = load_q_npz(path_in(args.out_dir, args.load_q))
        evaluate_greedy(args.env_id, Q, bins,
                        episodes=args.eval_episodes,
                        render_mode=args.render_mode,
                        fps=args.fps,
                        seed=args.seed + 123,
                        out_dir=args.out_dir)

if __name__ == "__main__":
    main()
