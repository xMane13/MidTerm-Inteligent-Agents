#!/usr/bin/env python3
import argparse, os, numpy as np
import gymnasium as gym
import gymnasium_robotics
from gymnasium.wrappers import RecordVideo

from src.envs.robotics_wrappers import GoalDeltaObsWrapper, DiscreteActionWrapper, EarlySuccessTerminateWrapper
from src.envs.discretizer import DeltaDiscretizer
from src.algorithms.q_learning import QLearningAgent

def make_env(clip=0.15, macro_step=0.02, early_term=True):
    env = gym.make("FetchReach-v4", render_mode="rgb_array")
    env = GoalDeltaObsWrapper(env, clip=clip)
    env = DiscreteActionWrapper(env, step=macro_step)
    if early_term:
        env = EarlySuccessTerminateWrapper(env)
    return env

def load_q_table(q_path):
    agent = QLearningAgent(n_actions=7)
    agent.load(q_path)
    return agent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["mc", "qtable"], default="qtable",
                    help="mc: usa mc_gym_rob para política/seed, qtable: usa Q-learning tabular guardado")
    ap.add_argument("--q_path", type=str, default="runs/fetch/q_table.npy", help="Ruta a Q-table (para policy=qtable)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=str, default="demos/videos")
    ap.add_argument("--bins_delta", type=int, default=9)
    ap.add_argument("--clip", type=float, default=0.15)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    env = make_env(clip=args.clip)
    env = RecordVideo(env, video_folder=args.out, episode_trigger=lambda ep: True)

    disc = DeltaDiscretizer(bins=args.bins_delta, clip=args.clip)

    if args.policy == "qtable":
        agent = load_q_table(args.q_path)

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        done = False
        total = 0.0

        s = disc.discretize(obs)
        while not done:
            if args.policy == "qtable":
                a = int(np.argmax(agent.Q[s])) if s in agent.Q else int(np.random.randint(7))
            else:
                # Política aleatoria simple (placeholder MC); usa mc_gym_rob.py para entrenar y grabar si deseas.
                a = env.action_space.sample()

            obs2, r, term, trunc, info = env.step(a)
            total += r
            s = disc.discretize(obs2)
            done = term or trunc

        print(f"[Fetch video] ep={ep+1} return={total:.2f} "
              f"| success={int(info.get('is_success', 0) > 0.5) if 'is_success' in info else 'n/a'}")

    env.close()
    print(f"Videos guardados en: {args.out}")

if __name__ == "__main__":
    main()
