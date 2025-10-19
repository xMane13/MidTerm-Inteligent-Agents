#!/usr/bin/env python3
import argparse, os, numpy as np
import gymnasium as gym
from gymnasium.wrappers import RecordVideo

# Load Q-table saved with npz (from TD_lunar_lander_final.py)
def load_q_npz(path: str):
    import numpy as np
    data = np.load(path, allow_pickle=False)
    keys = data["keys"]
    values = data["values"]
    n_actions = int(data["n_actions"])
    bins = (data["x_edges"], data["ydot_edges"], data["ang_edges"], data["angvel_edges"])
    Q = {}
    for k, v in zip(keys, values):
        Q[tuple(int(x) for x in k.tolist())] = v.astype(np.float32)
    return Q, bins, n_actions

def discretize_state(state, x_edges, ydot_edges, ang_edges, angvel_edges):
    import numpy as np
    x      = np.clip(state[0],  x_edges[0],      x_edges[-1])
    y_dot  = np.clip(state[3],  ydot_edges[0],   ydot_edges[-1])
    angle  = np.clip(state[4],  ang_edges[0],    ang_edges[-1])
    angvel = np.clip(state[5],  angvel_edges[0], angvel_edges[-1])
    xb   = np.digitize(x,      x_edges)
    ydb  = np.digitize(y_dot,  ydot_edges)
    ab   = np.digitize(angle,  ang_edges)
    adb  = np.digitize(angvel, angvel_edges)
    return (xb, ydb, ab, adb)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_id", type=str, default="LunarLander-v3")
    ap.add_argument("--q_path", type=str, required=True)
    ap.add_argument("--out", type=str, default="demos/videos")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    Q, bins, n_actions = load_q_npz(args.q_path)

    env = gym.make(args.env_id, render_mode="rgb_array")
    env = RecordVideo(env, video_folder=args.out, episode_trigger=lambda ep: True)

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done, total = False, 0.0
        steps = 0
        while not done and steps < 1000:
            s = discretize_state(obs, *bins)
            a = int(np.argmax(Q.get(s, np.zeros(n_actions, dtype=np.float32))))
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            total += r
            steps += 1
        print(f"[Lander video] ep={ep+1} return={total:.1f}")

    env.close()
    print(f"Videos guardados en: {args.out}")

if __name__ == "__main__":
    main()
