# discretizer.py
import numpy as np

class DeltaDiscretizer:
    """
    Discretiza delta (3D) por eje con 'bins' uniformes en [-clip, clip].
    Retorna tupla (bx, by, bz) en [0..bins-1].
    """
    def __init__(self, bins=9, clip=0.15):
        assert bins >= 2
        self.bins = int(bins)
        self.clip = float(clip)
        # edges: K+1 cortes → quitamos extremos y dejamos K-1 puntos internos
        edges = np.linspace(-self.clip, self.clip, self.bins + 1, dtype=np.float32)
        self.edges = [edges[1:-1], edges[1:-1], edges[1:-1]]

    def discretize(self, delta):
        delta = np.asarray(delta, dtype=np.float32)
        delta = np.clip(delta, -self.clip, self.clip)
        idxs = [int(np.clip(np.digitize(delta[i], self.edges[i]), 0, self.bins - 1)) for i in range(3)]
        return tuple(idxs)


# tail -f fetch_step001_seed0.csv
