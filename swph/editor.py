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
        if (
            self.left.ndim != 2
            or self.right.ndim != 2
            or self.left.shape[0] != base.shape[1]
            or self.right.shape[0] != base.shape[2]
            or self.left.shape[1] != self.right.shape[1]
        ):
            raise ValueError("incompatible patch")
        candidate = base.copy()
        candidate[self.bank] += self.left @ self.right.T
        return candidate

    def save(self, path):
        np.savez(path, bank=self.bank, left=self.left, right=self.right)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(int(data["bank"].item()), data["left"], data["right"])


def compile_patch(bank, x, residual, protected, rank=1):
    """Fit leading residual components with ridge-regularized directions."""
    _, singular, vt = np.linalg.svd(residual, full_matrices=False)
    if rank is None:
        rank = max(1, min(4, int(np.sum(singular > 0.35 * singular[0]))))
    if not 1 <= rank <= min(residual.shape):
        raise ValueError("invalid patch rank")
    direction = vt[:rank].T
    # protected columns must form an orthonormal basis.
    design = x - (x @ protected) @ protected.T
    gram = design.T @ design + 0.5 * np.eye(x.shape[1])
    left = np.linalg.solve(gram, design.T @ (residual @ direction))
    left -= protected @ (protected.T @ left)
    return Patch(bank, left, direction)


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def validate(before, after, x, desired, guard):
    original = mse(x @ before, desired)
    revised = mse(x @ after, desired)
    drift = float(np.max(np.abs(guard @ (after - before))))
    accepted = revised < 0.95 * original and drift <= 1e-9
    return bool(accepted), drift


def propose(trial, bank, seed, protect=True, rank=1):
    residual = trial.labels(bank, "fit", seed) - trial.fit @ trial.damaged[bank]
    basis = trial.protected if protect else trial.protected[:, :0]
    patch = compile_patch(bank, trial.fit, residual, basis, rank)
    # Validation only reads the selected bank. Keep the full copy for export.
    candidate = trial.damaged[bank] + patch.left @ patch.right.T
    accepted, drift = validate(
        trial.damaged[bank],
        candidate,
        trial.validation,
        trial.labels(bank, "validation", seed),
        trial.guard,
    )
    return patch, accepted, drift
