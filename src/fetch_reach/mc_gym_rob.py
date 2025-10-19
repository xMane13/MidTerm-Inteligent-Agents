import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import gymnasium_robotics
import os
import pandas as pd
from gymnasium.wrappers import RecordVideo
import shutil

# =========================
# Discretizador de acciones 
# =========================
class DeltaDiscretizer:
    """
    Discretiza delta (3D) por eje con 'bins' uniformes en [-clip, clip].
    Retorna tupla (bx, by, bz) en [0..bins-1].
    """
    def __init__(self, bins=9, clip=0.15):
        assert bins >= 2
        self.bins = int(bins)
        self.clip = float(clip)
        edges = np.linspace(-self.clip, self.clip, self.bins + 1, dtype=np.float32)
        self.edges = [edges[1:-1], edges[1:-1], edges[1:-1]]

    def discretize(self, delta):
        delta = np.asarray(delta, dtype=np.float32)
        delta = np.clip(delta, -self.clip, self.clip)
        idxs = [int(np.clip(np.digitize(delta[i], self.edges[i]), 0, self.bins - 1)) for i in range(3)]
        return tuple(idxs)

# =========================
# Discretización del estado 
# =========================
def discretize_state(obs, bins):
    grip_pos = obs['observation'][0:3]
    object_pos = obs['observation'][3:6]
    rel_pos = obs['observation'][6:9]
    combined = np.concatenate([grip_pos, object_pos, rel_pos])
    discretized = tuple(np.digitize(combined[i], bins[i]) for i in range(len(combined)))
    return discretized

# =========================
# Control Monte Carlo adaptado a DeltaDiscretizer
# =========================
def first_visit_mc_control(env, num_episodes=100, gamma=0.9, epsilon=0.3, bins_state=10, action_bins=5, clip=0.3, seed=1):
    
    discretizer = DeltaDiscretizer(bins=action_bins, clip=clip)

    bins = [np.linspace(-1.2, 1.2, bins_state) for _ in range(9)]
    Q = defaultdict(lambda: np.zeros((action_bins, action_bins, action_bins)))
    returns_sum = defaultdict(float)
    returns_count = defaultdict(float)
    rewards_per_episode = []
    success_rate = []


    old_success_rate = -1.000 # Inicializar a un valor imposible
    patience_counter = 0
    PATIENCE_LIMIT = 5 # Debe estabilizarse por 5 ciclos (500 episodios) antes de parar
    success_count = 0
    successes_over_time = []


    print("Entrenando política con Monte Carlo Control...")

    for i in range(1, num_episodes + 1):
        obs, _ = env.reset(seed=1)
        episode = []
        done = False
        total_reward = 0
        success = False

        while not done:
            s = discretize_state(obs, bins)

            # Política epsilon-greedy
            if np.random.rand() < epsilon:
                a_delta = np.random.uniform(-clip, clip, size=3)
            else:
                a_discrete = np.unravel_index(np.argmax(Q[s]), Q[s].shape)
                edges = np.linspace(-clip, clip, action_bins)
                a_delta = np.array([edges[idx] for idx in a_discrete], dtype=np.float32)

            # Acción 4D (gripper)
            a_cont = np.concatenate([a_delta, [0.0]], dtype=np.float32)

            next_obs, reward, terminated, truncated, info = env.step(a_cont)
            done = terminated or truncated

            episode.append((s, discretizer.discretize(a_delta), reward))
            obs = next_obs
            total_reward += reward

            if "is_success" in info and info["is_success"] > 0.5:
                success = True

        rewards_per_episode.append(total_reward)
        success_rate.append(1.0 if success else 0.0)

        # Actualización First-Visit MC
        visited = set()
        for t, (s, a, r) in enumerate(episode):
            sa_key = (s, a)
            if sa_key not in visited:
                visited.add(sa_key)
                G = sum([x[2] * (gamma ** j) for j, x in enumerate(episode[t:])])
                returns_sum[sa_key] += G
                returns_count[sa_key] += 1.0
                Q[s][a] = returns_sum[sa_key] / returns_count[sa_key]

        if i % 10 == 0:
            avg_r = np.mean(rewards_per_episode[-10:])
            avg_s = np.mean(success_rate[-10:]) * 100
            print(f"Episodio {i}/{num_episodes} | Recompensa Promedio: {avg_r:.2f} | Éxito: {avg_s:.1f}%")

        # Criterio de parada mejorado
        if total_reward >= 200:
            success_count += 1

        if i % 100 == 0:
            success_rate_in = success_count / 100.0
            successes_over_time.append(success_rate_in)
            success_count = 0

            if abs(success_rate_in - old_success_rate) < 0.02 and success_rate_in > 0:
                patience_counter += 1
            else:
                patience_counter = 0

            if patience_counter >= PATIENCE_LIMIT:
                print(f"Semilla {seed}: Tasa de éxito estabilizada en {success_rate_in*100:.2f}% en el episodio {i}. Deteniendo.")
                break

            old_success_rate = success_rate_in

    return Q, rewards_per_episode, success_rate, discretizer


# =========================
# Visualización
# =========================
def visualize_episode(env, policy=None, bins=None, discretizer=None):
    obs, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        if policy is not None:
            s = discretize_state(obs, bins)
            a_discrete = np.unravel_index(np.argmax(policy[s]), policy[s].shape)
            edges = np.linspace(-discretizer.clip, discretizer.clip, discretizer.bins)
            a_delta = np.array([edges[idx] for idx in a_discrete], dtype=np.float32)
            action = np.concatenate([a_delta, [0.0]], dtype=np.float32)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        env.render()

    print(f"Recompensa total: {total_reward:.2f}")
    env.close()

# =========================
# Ejecución principal
# =========================
if __name__ == "__main__":

    os.makedirs("results", exist_ok=True)

    seeds = [1, 2, 3, 4, 5]

    for seed in seeds:
        print(f"\n=== Ejecutando seed {seed} ===")
        np.random.seed(seed)
        env = gym.make("FetchReach-v4")#, render_mode="human")

        # Entrenamiento
        Q, rewards, success_rate, discretizer = first_visit_mc_control(env, num_episodes=100, seed=seed)
        env.close()

        # --- Gráfica de Recompensas ---
        plt.figure(figsize=(10, 5))
        plt.plot(rewards, label="Reward total por episodio", alpha=0.6)
        moving_avg = np.convolve(rewards, np.ones(100)/100, mode="valid")
        plt.plot(range(len(moving_avg)), moving_avg, label="Media móvil (100 ep)", color="red")
        plt.xlabel("Episodios")
        plt.ylabel("Recompensa")
        plt.title(f"Recompensa por Episodio - Seed {seed}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/reward_seed_{seed}.jpg")
        plt.close()

        # --- Gráfica de Success Rate ---
        plt.figure(figsize=(10, 5))
        success_cum = np.cumsum(success_rate) / np.arange(1, len(success_rate) + 1)
        plt.plot(success_cum * 100, label="Success Rate (%)")
        plt.xlabel("Episodios")
        plt.ylabel("Tasa de Éxito (%)")
        plt.title(f"Tasa de Éxito por Episodio - Seed {seed}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/success_rate_seed_{seed}.jpg")
        plt.close()

        # Guardamos los resultados 
        df = pd.DataFrame({"episode": np.arange(1, len(rewards)+1), "reward": rewards, "success": success_rate})
        df.to_csv(f"results/results_seed_{seed}.csv", index=False)
        # --- Visualización de un episodio con la política aprendida ---

        env = gym.make("FetchReach-v4", render_mode="rgb_array")
        env = RecordVideo(env, video_folder="results/videos", episode_trigger=lambda x: True)

        visualize_episode(env, policy=Q, bins=[np.linspace(-1.2, 1.2, 10) for _ in range(9)], discretizer=discretizer)
        env.close()

        # Renombrar último video grabado
        last_video = max([f for f in os.listdir("results/videos") if f.endswith(".mp4")])
        shutil.move(f"results/videos/{last_video}", f"results/videos/policy_seed_{seed}.mp4")
