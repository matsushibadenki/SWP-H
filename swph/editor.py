"""One candidate, one validation decision. Arrays use row-vector conventions."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Patch:
    bank: int
    left: np.ndarray
    right: np.ndarray

    def apply(self, base):
        if not 0 <= self.bank < len(base):
            raise IndexError(self.bank)
        if (self.left.shape, self.right.shape) != ((base.shape[1],), (base.shape[2],)):
            raise ValueError("incompatible patch")
        candidate = base.copy()
        candidate[self.bank] += np.outer(self.left, self.right)
        return candidate

    def save(self, path):
        np.savez(path, bank=self.bank, left=self.left, right=self.right)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(int(data["bank"].item()), data["left"], data["right"])


def compile_patch(bank, x, residual, protected):
    """Fit the dominant residual component with a ridge-regularized direction."""
    direction = np.linalg.svd(residual, full_matrices=False)[2][0]
    # protected columns must form an orthonormal basis.
    design = x - (x @ protected) @ protected.T
    gram = design.T @ design + 0.5 * np.eye(x.shape[1])
    left = np.linalg.solve(gram, design.T @ (residual @ direction))
    left -= protected @ (protected.T @ left)
    return Patch(bank, left, direction)


def mse(a, b):
    return float(np.mean((a - b)**2))


def validate(before, after, x, desired, guard):
    original = mse(x @ before, desired)
    revised = mse(x @ after, desired)
    drift = float(np.max(np.abs(guard @ (after - before))))
    accepted = revised < 0.95 * original and drift <= 1e-9
    return bool(accepted), drift


def propose(trial, bank, seed, protect=True):
    residual = trial.labels(bank, "fit", seed) - trial.fit @ trial.damaged[bank]
    basis = trial.protected if protect else trial.protected[:, :0]
    patch = compile_patch(bank, trial.fit, residual, basis)
    candidate = patch.apply(trial.damaged)
    accepted, drift = validate(trial.damaged[bank], candidate[bank],
                               trial.validation, trial.labels(bank, "validation", seed),
                               trial.guard)
    return patch, accepted, drift
