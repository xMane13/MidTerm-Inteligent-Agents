# q_learning.py
import numpy as np
from collections import defaultdict

class QLearningAgent:
    """
    Q-Learning tabular para acción discreta.
    - Q: defaultdict( state_tuple -> np.array(n_actions) )
    - Política: epsilon-greedy
    - Update TD: r + gamma * max_a' Q[s2,a']
    """
    def __init__(self, n_actions, gamma=0.995,
                 alpha_start=0.5, alpha_end=0.1, alpha_decay_episodes=16000):
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.alpha_start = float(alpha_start)
        self.alpha_end = float(alpha_end)
        self.alpha_decay_episodes = int(alpha_decay_episodes)
        self.Q = defaultdict(lambda: np.zeros(self.n_actions, dtype=np.float32))
        self._alpha_now = self.alpha_start

    def _alpha(self, episode):
        if self.alpha_decay_episodes <= 0:
            return self.alpha_end
        frac = min(1.0, max(0.0, episode / self.alpha_decay_episodes))
        return self.alpha_start + frac * (self.alpha_end - self.alpha_start)

    def begin_episode(self, episode):
        self._alpha_now = self._alpha(episode)

    def act(self, state_key, epsilon):
        # epsilon-greedy
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.n_actions))
        return int(np.argmax(self.Q[state_key]))

    def update(self, s, a, r, done, s2):
        qsa = self.Q[s][a]
        target = r if done else r + self.gamma * np.max(self.Q[s2])
        self.Q[s][a] = qsa + self._alpha_now * (target - qsa)

    def save(self, path):
        # Guardamos como dict nativo: (clave tupla) -> np.array
        data = dict(self.Q)
        np.save(path, data, allow_pickle=True)

    def load(self, path):
        data = np.load(path, allow_pickle=True).item()
        self.Q = defaultdict(lambda: np.zeros(self.n_actions, dtype=np.float32), data)
