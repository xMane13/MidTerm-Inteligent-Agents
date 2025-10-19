import os
import gymnasium as gym
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import csv

PATH = "results_test"
os.makedirs(PATH, exist_ok=True)

def discretize_state(state, pos_bins, vel_bins, angle_bins, ang_vel_bins):
    """
    Convierte un estado continuo en un estado discreto.
    """
    pos_x_bin = np.digitize(state[0], pos_bins)
    pos_y_bin = np.digitize(state[1], vel_bins)
    angle_bin = np.digitize(state[4], angle_bins)
    ang_vel_bin = np.digitize(state[5], ang_vel_bins)
    return (pos_x_bin, pos_y_bin, angle_bin, ang_vel_bin)

def first_visit_mc_control(env, num_episodes, gamma=0.99, epsilon=0.1, seed=42):
    """
    Implementación del algoritmo Monte Carlo de Primera Visita con recolección de métricas.
    """
    pos_space = np.linspace(-1.0, 1.0, 10)
    vel_space = np.linspace(0, 1.5, 10)
    angle_space = np.linspace(-np.pi/2, np.pi/2, 10)
    ang_vel_space = np.linspace(-1.5, 1.5, 10)
    bins = (pos_space, vel_space, angle_space, ang_vel_space)

    Q = defaultdict(lambda: np.zeros(env.action_space.n))
    returns_sum = defaultdict(float)
    returns_count = defaultdict(float)
    
    rewards_per_episode = []
    successes_over_time = []
    success_count = 0
    
    # --- CORRECCIÓN 1: Lógica de detención con "paciencia" ---
    old_success_rate = -1.000 # Inicializar a un valor imposible
    patience_counter = 0
    PATIENCE_LIMIT = 5 # Debe estabilizarse por 5 ciclos (500 episodios) antes de parar

    print(f"Iniciando entrenamiento para la semilla {seed}...")
    for i in range(1, num_episodes + 1):
        if i % 1000 == 0: # Imprimir cada 1000 para no saturar el log
            print(f"Semilla {seed}, Episodio: {i}/{num_episodes}")
            
        episode = []
        state_tuple = env.reset(seed=seed)
        state = state_tuple[0]
        done = False
        episode_reward = 0

        while not done:
            discretized_s = discretize_state(state, *bins)
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(Q[discretized_s])
            
            next_state_tuple = env.step(action)
            next_state, reward, done, _, _ = next_state_tuple
            episode.append((discretized_s, action, reward))
            state = next_state
            episode_reward += reward
        
        rewards_per_episode.append(episode_reward)
        if episode_reward >= 200:
            success_count += 1

        if i % 100 == 0:
            success_rate = success_count / 100.0
            successes_over_time.append(success_rate)
            success_count = 0
            
            # --- Lógica de detención mejorada ---
            # Solo se activa si la tasa de éxito no ha cambiado mucho
            if abs(success_rate - old_success_rate) < 0.02:
                # Pero no si la tasa es 0, para darle tiempo a aprender
                if success_rate > 0:
                    patience_counter += 1
            else:
                # Si hay una mejora, reseteamos la paciencia
                patience_counter = 0
            
            if patience_counter >= PATIENCE_LIMIT:
                print(f"Semilla {seed}: Tasa de éxito estabilizada en {success_rate*100:.2f}% en el episodio {i}. Deteniendo.")
                break # Salir del bucle principal
            
            old_success_rate = success_rate

        visited_state_action_pairs = set()
        for t, (s, a, r) in enumerate(episode):
            if (s, a) not in visited_state_action_pairs:
                visited_state_action_pairs.add((s, a))
                G = sum([x[2] * (gamma ** j) for j, x in enumerate(episode[t:])])
                returns_sum[(s, a)] += G
                returns_count[(s, a)] += 1.0
                Q[s][a] = returns_sum[(s, a)] / returns_count[(s, a)]

    # Guardar los resultados en CSV al final del entrenamiento
    with open(f'{PATH}/{seed}/success_rate.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Episode', 'Success Rate'])
        for idx, rate in enumerate(successes_over_time):
            writer.writerow([(idx+1)*100, rate])
            
    return Q, bins, rewards_per_episode, successes_over_time

def visualize_policy(Q, bins, seed):
    pos_bins, vel_bins, angle_bins, ang_vel_bins = bins
    fixed_angle_bin = np.digitize(0, angle_bins)
    fixed_ang_vel_bin = np.digitize(0, ang_vel_bins)
    policy_grid = np.zeros((len(vel_bins), len(pos_bins)))

    for i, y in enumerate(vel_bins):
        for j, x in enumerate(pos_bins):
            state = (np.digitize(x, pos_bins), np.digitize(y, vel_bins), fixed_angle_bin, fixed_ang_vel_bin)
            policy_grid[i, j] = np.argmax(Q[state])

    plt.figure(figsize=(10, 8))
    heatmap = sns.heatmap(np.flipud(policy_grid), xticklabels=np.round(pos_bins,1), yticklabels=np.round(np.flipud(vel_bins),1), annot=False, cmap='viridis')
    plt.xlabel("Posición X")
    plt.ylabel("Posición Y")
    plt.title(f"Visualización de la Política (Semilla {seed})")
    
    # Corregir los ticks de la leyenda
    cbar = heatmap.collections[0].colorbar
    num_actions = len(Q[list(Q.keys())[0]]) if Q else 4
    half_bin_size = (cbar.vmax - cbar.vmin) / (2 * num_actions)
    tick_positions = np.linspace(cbar.vmin + half_bin_size, cbar.vmax - half_bin_size, num_actions)
    tick_labels = ['0: Nada', '1: Izquierda', '2: Principal', '3: Derecha']
    cbar.set_ticks(tick_positions)
    cbar.set_ticklabels(tick_labels)
    
    plt.savefig(f"{PATH}/{seed}/politica_heatmap.png")
    # plt.show() # Descomentar si se ejecuta localmente

if __name__ == '__main__':
    if len(sys.argv) < 4:
        print("Uso: python mc_firstvisit_lunar.py [num_episodes] [render:true/false] [seed]")
        sys.exit(1)
        
    num_episodes = int(sys.argv[1])
    render = sys.argv[2].lower() == 'true'
    seed = int(sys.argv[3])
    np.random.seed(seed)

    os.makedirs(f'{PATH}/{seed}', exist_ok=True)
    
    render_mode = 'human' if render else None
    env = gym.make('LunarLander-v3', render_mode=render_mode) # Usar v2 que es la estándar

    Q_final, bins, rewards, success_rates = first_visit_mc_control(env, num_episodes, seed=seed, epsilon=0.3)
    env.close()

    print(f"Semilla {seed}: Entrenamiento finalizado. Guardando gráficos...")

    plt.figure(figsize=(12, 6))
    plt.plot(rewards, label='Recompensa por Episodio', alpha=0.6)
    if len(rewards) > 100:
        moving_avg = [np.mean(rewards[i-100:i]) for i in range(100, len(rewards))]
        plt.plot(range(100, len(rewards)), moving_avg, color='red', label='Media Móvil (100 ep.)')
    plt.xlabel("Episodios")
    plt.ylabel("Recompensa Total")
    plt.title(f"Recompensa y Convergencia (Semilla {seed})")
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{PATH}/{seed}/recompensa_convergencia.png")
    # plt.show()

    plt.figure(figsize=(12, 6))
    # --- CORRECCIÓN 2: Graficado robusto ---
    # El eje X ahora depende de la longitud real de success_rates
    num_success_points = len(success_rates)
    if num_success_points > 0:
        x_axis_episodes = range(100, (num_success_points * 100) + 1, 100)
        plt.plot(x_axis_episodes, success_rates, marker='o')
    plt.xlabel("Episodios")
    plt.ylabel("Tasa de Éxito (%)")
    plt.title(f"Tasa de Aterrizajes Exitosos (Semilla {seed})")
    plt.grid(True)
    plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()])
    plt.savefig(f"{PATH}/{seed}/tasa_exito.png")
    # plt.show()

    if Q_final:
        visualize_policy(Q_final, bins, seed)
    
    print(f"Semilla {seed}: Gráficos guardados en {PATH}/{seed}/")
