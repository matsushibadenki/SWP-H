"""Two-level routing, recurrent spiking competition and local reward learning."""

from dataclasses import dataclass

import numpy as np

from .sara.lif import LIFNeuron
from .sara.three_factor_learning import ThreeFactorLearningManager


@dataclass
class Decision:
    bank: int
    candidates: np.ndarray
    spikes: int
    events: np.ndarray
    posts: np.ndarray


def route(evidence, focus=False):
    """Pool clipped errors within each group of eight. Expand the best two."""
    grouped = np.minimum(evidence, 5).reshape(len(evidence), -1, 8)
    if focus:
        scores = np.sort(grouped.mean(axis=0), axis=1)[:, -2:].mean(axis=1)
    else:
        scores = grouped.mean(axis=(0, 2))
    groups = np.argsort(-scores, kind="stable")[:2]
    return (groups[:, None] * 8 + np.arange(8)).ravel()


class Controller:
    def __init__(self):
        # Shared synapses across banks. No bank-specific prior.
        self.weights = np.array([0.28, 0.35, 0.6])
        self.traces = ThreeFactorLearningManager(
            lr=0.035, trace_decay=0.92, baseline_decay=0.95, max_trace_age=24
        )
        self.time = 0

    def select(self, evidence, flat=False, recurrent=True, focus=False):
        banks = np.arange(evidence.shape[1]) if flat else route(evidence, focus)
        local = evidence[:, banks]
        events = local[..., None] > np.array([1.6, 3.0, 12.0])
        drive = events @ self.weights
        cells = [LIFNeuron(int(bank)) for bank in banks]
        posts = np.zeros_like(local, dtype=bool)
        for tick, current in enumerate(drive):
            if tick and recurrent:
                prev = posts[tick - 1]
                # Recurrent excitation and lateral inhibition from other cells.
                current = np.maximum(
                    0, current + 0.16 * prev - 0.025 * (prev.sum() - prev)
                )
            for i, cell in enumerate(cells):
                posts[tick, i] = cell.add_stimulus(float(current[i]), tick)
        counts = posts.sum(axis=0)
        # Resolve equal spike counts by the remaining membrane voltage.
        best = int(np.argmax(counts + [c.v for c in cells]))
        return Decision(
            int(banks[best]), banks, int(counts.sum()), events[:, best], posts[:, best]
        )

    def reward(self, decision, accepted):
        """Replay only the winning cell's event pairs, then deliver delayed feedback."""
        last_pre = {}
        last_post = None
        for tick, (events, fired) in enumerate(
            zip(decision.events, decision.posts, strict=True)
        ):
            for channel, active in enumerate(events):
                if active:
                    last_pre[channel] = tick
                    if not fired and last_post is not None:
                        self.traces.update_trace(
                            channel,
                            0,
                            -0.5 * np.exp((last_post - tick) / 2),
                            self.time + tick,
                        )
                if fired and channel in last_pre:
                    strength = np.exp((last_pre[channel] - tick) / 2)
                    self.traces.update_trace(channel, 0, strength, self.time + tick)
            if fired:
                last_post = tick
        changes = self.traces.apply_reward(
            1 if accepted else -1, time=self.time + len(decision.posts) + 1
        )
        for (channel, _), delta in changes.items():
            self.weights[channel] = np.clip(self.weights[channel] + delta, 0.02, 1.0)
        # Expire spike traces between independent trials, retain the reward baseline.
        self.time += len(decision.posts) + 32
