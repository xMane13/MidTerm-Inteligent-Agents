# train_fetchreach.py
import argparse, os
import numpy as np
import gymnasium as gym
import gymnasium_robotics

from src.envs.robotics_wrappers import (
    GoalDeltaObsWrapper, DiscreteActionWrapper,
    DenseRewardWrapper, EarlySuccessTerminateWrapper
)
from src.envs.discretizer import DeltaDiscretizer
from src.algorithms.q_learning import QLearningAgent

ENV_ID = "FetchReach-v4"

def linear_schedule(start, end, frac):
    frac = max(0.0, min(1.0, float(frac)))
    return start + (end - start) * frac

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--bins_delta", type=int, default=9)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--macro_step", type=float, default=0.02)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--alpha_start", type=float, default=0.5)
    ap.add_argument("--alpha_end", type=float, default=0.1)
    ap.add_argument("--alpha_decay_frac", type=float, default=0.8)
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_frac", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_csv", type=str, default="fetch_train_seed0.csv")
    ap.add_argument("--q_out", type=str, default="q_table_fetch_seed0.npy")
    ap.add_argument("--use_dense", type=int, default=1)  # 1=ON (train recomendado)
    args = ap.parse_args()

    # ✅ Crear carpetas de salida ANTES de escribir archivos
    for path in (args.q_out, args.log_csv):
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # --- ENV ---
    env = gym.make(ENV_ID)
    env = GoalDeltaObsWrapper(env, clip=args.clip)
    env = DiscreteActionWrapper(env, step=args.macro_step)
    if args.use_dense:
        env = DenseRewardWrapper(env, scale=1.0)
    env = EarlySuccessTerminateWrapper(env)

    # --- Discretizador & Agente ---
    disc = DeltaDiscretizer(bins=args.bins_delta, clip=args.clip)
    n_actions = env.action_space.n
    agent = QLearningAgent(
        n_actions=n_actions,
        gamma=args.gamma,
        alpha_start=args.alpha_start,
        alpha_end=args.alpha_end,
        alpha_decay_episodes=int(args.episodes * args.alpha_decay_frac)
    )

    # --- Logger CSV ---
    import csv
    f = open(args.log_csv, "w", newline="")
    w = csv.writer(f)
    w.writerow(["episode","return","steps","epsilon","success"]); f.flush()

    # --- Loop de entrenamiento ---
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        s = disc.discretize(obs)
        agent.begin_episode(ep)

        eps = linear_schedule(args.eps_start, args.eps_end,
                              ep / (args.episodes * args.eps_decay_frac))

        total_r, success = 0.0, 0
        for t in range(args.max_steps):
            a = agent.act(s, eps)                       # ε-greedy
            obs2, r, terminated, truncated, info = env.step(a)
            s2 = disc.discretize(obs2)
            done = terminated or truncated

            agent.update(s, a, r, done, s2)            # TD update
            total_r += r
            s = s2

            # Éxito (sparse) desde info
            if "is_success" in info:
                success = int(info["is_success"] > 0.5)
            elif "sparse_reward" in info:
                success = int(float(info["sparse_reward"]) == 0.0)

            if done:
                break

        w.writerow([ep, total_r, t+1, round(float(eps),6), success]); f.flush()

        # guardado periódico
        if (ep+1) % 1000 == 0:
            agent.save(args.q_out)

    # guardado final
    agent.save(args.q_out)
    f.close()
    env.close()

if __name__ == "__main__":
    main()
