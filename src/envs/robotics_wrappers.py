import gymnasium as gym
import numpy as np
from gymnasium import spaces

class GoalDeltaObsWrapper(gym.Wrapper):
    """
    Observación = delta = desired_goal - achieved_goal (3D), con clipping ±clip.
    Devuelve obs = delta (float32, shape (3,)).
    Además, copia la recompensa sparse original en info["sparse_reward"].
    """
    def __init__(self, env, clip=0.15):
        super().__init__(env)
        self.clip = float(clip)
        low  = -np.ones(3, dtype=np.float32) * self.clip
        high =  np.ones(3, dtype=np.float32) * self.clip
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        delta = np.clip(
            obs["desired_goal"] - obs["achieved_goal"],
            -self.clip, self.clip
        ).astype(np.float32)
        return delta, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        delta = np.clip(
            obs["desired_goal"] - obs["achieved_goal"],
            -self.clip, self.clip
        ).astype(np.float32)
        info = dict(info)
        info["sparse_reward"] = reward  # 0 = éxito, -1 si no (defecto de GoalEnv)
        info["delta"] = delta
        return delta, reward, terminated, truncated, info


class DiscreteActionWrapper(gym.ActionWrapper):
    """
    7 macro-acciones discretas para FetchReach (acción base continua 4D):
      0: stay; 1:+x; 2:-x; 3:+y; 4:-y; 5:+z; 6:-z
    'step_size' es la magnitud (en el espacio de acción continuo normalizado).
    OJO: el entorno luego escala ese vector (≈0.05 m por 1.0 en cada eje).
    """
    def __init__(self, env, step=0.02):
        super().__init__(env)
        self.step_size = float(step)
        self.action_space = spaces.Discrete(7)

    def action(self, a):
        v = np.zeros(4, dtype=np.float32)  # [dx, dy, dz, gripper]
        if   a == 0: pass
        elif a == 1: v[0] =  self.step_size    # +x
        elif a == 2: v[0] = -self.step_size    # -x
        elif a == 3: v[1] =  self.step_size    # +y
        elif a == 4: v[1] = -self.step_size    # -y
        elif a == 5: v[2] =  self.step_size    # +z
        elif a == 6: v[2] = -self.step_size    # -z
        return v

    def reverse_action(self, v):
        raise NotImplementedError


class DenseRewardWrapper(gym.Wrapper):
    """
    Sustituye reward por r = -||delta||_2 (entrenamiento más estable).
    Mantiene info["sparse_reward"] como referencia de éxito real.
    *APLICAR DESPUÉS de GoalDeltaObsWrapper* (obs ya debe ser delta).
    """
    def __init__(self, env, scale=1.0):
        super().__init__(env)
        self.scale = float(scale)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        delta = obs  # obs ya es delta
        dense = -float(np.linalg.norm(delta)) * self.scale
        info = dict(info)
        if "sparse_reward" not in info:
            info["sparse_reward"] = reward
        return obs, dense, terminated, truncated, info


class EarlySuccessTerminateWrapper(gym.Wrapper):
    """
    Termina el episodio cuando el entorno reporta éxito.
    Funciona tanto si usas recompensa densa como si no:
      - si info["is_success"] > 0.5  (cuando el entorno lo provee), o
      - si info["sparse_reward"] == 0.0  (umbral de logro)
    """
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        is_succ = info.get("is_success", None)
        sparse_r = info.get("sparse_reward", None)

        success = False
        if is_succ is not None:
            success = float(is_succ) > 0.5
        if (sparse_r is not None) and (float(sparse_r) == 0.0):
            success = True

        if success:
            terminated = True

        return obs, reward, terminated, truncated, info
