"""Synthetic delayed read task and an independent latent observer."""

from dataclasses import dataclass

import numpy as np

BANKS, WIDTH, OUT = 64, 64, 32
LATENT, KEEP, STEPS = 8, 16, 16
RANK = {"single": 1, "bursts": 1, "rank4": 4, "blind": 1, "healthy": 0}


def remember(tokens, write):
    """Selective diagonal state space with a binary input gate."""
    state = np.zeros_like(tokens[0])
    for token, gate in zip(tokens, write, strict=True):
        state = (1 - gate) * state + gate * token
    return state


def delayed_xor():
    """Exhaustive two-bit logic with all possible four-bit distractor strings."""
    bits = (np.arange(64)[None, :] >> np.arange(6)[:, None]) & 1
    h = remember(bits[:-1], [1, 0, 0, 0, 0])
    w = np.array([[1, -1], [-1, 1]])

    def correct(first):
        hidden = np.maximum(0, w @ np.stack([first, bits[-1]]))
        return int(np.sum(hidden.sum(axis=0) == (bits[0] ^ bits[-1])))

    return {
        "sequences": bits.shape[1],
        "selective": correct(h),
        "last": correct(bits[-2]),
    }


@dataclass(frozen=True)
class Trial:
    clean: np.ndarray
    damaged: np.ndarray
    protected: np.ndarray
    fault: int | None
    evidence: np.ndarray
    forgetful: np.ndarray
    fit: np.ndarray
    validation: np.ndarray
    guard: np.ndarray
    test: np.ndarray
    retention: np.ndarray

    def labels(self, bank, split, seed):
        """Noisy desired output for just the requested bank and split."""
        x = {"fit": self.fit, "validation": self.validation}[split]
        rng = np.random.default_rng([seed, bank, 1 if split == "fit" else 2])
        return x @ self.clean[bank] + rng.normal(0, 0.1, (len(x), OUT))


def latent_error(context, forecast, observed):
    residual = observed - (context @ forecast).reshape(observed.shape)
    energy = np.mean(residual**2, axis=-1)
    return energy / np.maximum(np.median(energy, axis=1, keepdims=True), 1e-12)


def projection(seed=71):
    return np.linalg.qr(np.random.default_rng(seed).normal(size=(OUT, LATENT)))[0]


def fit_observer(train, targets):
    return np.linalg.solve(train.T @ train + np.eye(WIDTH), train.T @ targets)


def make_trial(seed, scenario, mixed=False, *, rotate=False, burst_length=3):
    if not 1 <= burst_length <= STEPS:
        raise ValueError("invalid burst length")
    # Separate streams keep all scenarios paired, including the zero-fault control.
    streams = np.random.SeedSequence(seed).spawn(5)
    model, fault_rng, monitor, noise, data = map(np.random.default_rng, streams)
    clean = model.normal(size=(BANKS, WIDTH, OUT)) / np.sqrt(WIDTH)
    basis = np.linalg.qr(model.normal(size=(WIDTH, WIDTH)))[0]
    protected = basis[:, :KEEP]
    rank = 1 if scenario == "null" else RANK[scenario]
    damaged = clean.copy()
    fault = None
    if rank:
        fault = int(fault_rng.integers(BANKS))
        # Equal Frobenius norm for both ranks. The editor never sees these factors.
        left = np.linalg.qr(fault_rng.normal(size=(WIDTH - KEEP, 4)))[0]
        right = np.linalg.qr(fault_rng.normal(size=(OUT, 4)))[0]
        if scenario == "blind":
            right[:LATENT, 0] = 0
            right[:, 0] /= np.linalg.norm(right[:, 0])
        if scenario == "null":
            fixed = projection()
            right[:, 0] -= fixed @ (fixed.T @ right[:, 0])
            right[:, 0] /= np.linalg.norm(right[:, 0])
        delta = basis[:, KEEP:] @ left[:, :rank] @ right[:, :rank].T
        damaged[fault] += 2.5 * delta / np.sqrt(rank)
    clean.setflags(write=False)
    damaged.setflags(write=False)

    # Same eight-dimensional observation budget. Fixed projection across trials.
    if mixed or rotate:
        sensor = projection([seed, 72]) if rotate else projection()
        normal, current = clean @ sensor, damaged @ sensor
    else:
        normal, current = clean[:, :, :LATENT], damaged[:, :, :LATENT]
    train = monitor.normal(size=(96, WIDTH))
    targets = train @ normal.transpose(1, 0, 2).reshape(WIDTH, -1)
    targets += monitor.normal(0, 0.16, targets.shape)
    forecast = fit_observer(train, targets)
    tokens = monitor.normal(size=(5, STEPS, WIDTH))
    state = remember(tokens, [1, 0, 0, 0, 0])
    observed = (state @ current).transpose(1, 0, 2)
    observed += monitor.normal(0, 0.16, observed.shape)
    if scenario != "single":
        # Instrument noise only. It does not change weights or supervision.
        for bank in noise.choice(BANKS, 6, replace=False):
            start = int(noise.integers(STEPS + 1 - burst_length))
            observed[start : start + burst_length, bank] += noise.normal(
                0, 1.5, (burst_length, LATENT)
            )

    def inputs(n):
        return data.normal(size=(n, WIDTH))

    def safe_inputs(n):
        return data.normal(size=(n, KEEP)) @ protected.T

    return Trial(
        clean,
        damaged,
        protected,
        fault,
        latent_error(state, forecast, observed),
        latent_error(tokens[-1], forecast, observed),
        inputs(40),
        inputs(48),
        safe_inputs(32),
        inputs(128),
        safe_inputs(128),
    )
