# eval_fetchreach.py
import argparse, numpy as np
import gymnasium as gym
import gymnasium_robotics

from src.envs.robotics_wrappers import (
    GoalDeltaObsWrapper, DiscreteActionWrapper, EarlySuccessTerminateWrapper
)
from src.envs.discretizer import DeltaDiscretizer
from src.algorithms.q_learning import QLearningAgent

ENV_ID = "FetchReach-v4"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--bins_delta", type=int, default=9)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--macro_step", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q_path", type=str, required=True)
    ap.add_argument("--early_term", type=int, default=1, help="1=terminar episodio al éxito (recomendado)")
    args = ap.parse_args()

    # --- ENV (sin recompensa densa) ---
    env = gym.make(ENV_ID)
    env = GoalDeltaObsWrapper(env, clip=args.clip)
    env = DiscreteActionWrapper(env, step=args.macro_step)
    if args.early_term:
        env = EarlySuccessTerminateWrapper(env)

    disc = DeltaDiscretizer(bins=args.bins_delta, clip=args.clip)
    n_actions = env.action_space.n

    agent = QLearningAgent(n_actions=n_actions)
    agent.load(args.q_path)

    returns, successes = [], []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + 1000 + ep)
        s = disc.discretize(obs)
        total_r, success = 0.0, 0

        for t in range(args.max_steps):
            a = int(np.argmax(agent.Q[s])) if s in agent.Q else int(np.random.randint(n_actions))
            obs2, r, terminated, truncated, info = env.step(a)
            total_r += r
            s = disc.discretize(obs2)

            # éxito real (sparse)
            if "is_success" in info:
                success = int(info["is_success"] > 0.5)
            elif "sparse_reward" in info:
                success = int(float(info["sparse_reward"]) == 0.0)

            if terminated or truncated:
                break

        returns.append(total_r)
        successes.append(success)

    print(f"Episodes: {args.episodes}")
    print(f"Avg sparse return: {np.mean(returns):.3f} ± {np.std(returns):.3f}")
    print(f"Success rate: {100.0 * np.mean(successes):.1f}%")

    env.close()

if __name__ == "__main__":
    main()
