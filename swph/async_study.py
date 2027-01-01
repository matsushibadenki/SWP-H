"""Deterministic toy study of causal group scheduling, inspired by arXiv:2612.48624."""

import argparse
import json
import random
from collections import deque
from itertools import product
from pathlib import Path

GROUPS = 8
STEPS = 256
SEEDS = range(30000, 30032)


def connections(topology, lag):
    return tuple(
        tuple((p, lag) for p in range(GROUPS) if p != g)
        if topology == "dense"
        else (((g - 1) % GROUPS, lag),)
        for g in range(GROUPS)
    )


def impulses(seed):
    rng = random.Random(seed)
    return [
        [rng.randrange(6) if rng.random() < 0.38 else 0 for _ in range(STEPS)]
        for _ in range(GROUPS)
    ]


def simulate(edges, drive, asynchronous):
    spikes = [[] for _ in range(GROUPS)]
    voltage = [0] * GROUPS

    def eligible(g):
        t = len(spikes[g])
        return t < STEPS and all(len(spikes[p]) > t - lag for p, lag in edges[g])

    def step(g):
        t = len(spikes[g])
        assert eligible(g)
        incoming = sum(3 * spikes[p][t - lag] for p, lag in edges[g] if t >= lag)
        next_voltage = max(0, voltage[g] - 1) + incoming + drive[g][t]
        fired = next_voltage >= 6
        voltage[g] = 0 if fired else next_voltage
        spikes[g].append(int(fired))

    if asynchronous:
        # Choose ready workers in a deliberately non-global-time order.
        order = deque(range(GROUPS))
        while order:
            group = order.pop()
            for _ in range(3):
                if not eligible(group):
                    break
                step(group)
            if len(spikes[group]) < STEPS:
                order.appendleft(group)
            if order:
                assert any(eligible(g) for g in order)
    else:
        for _ in range(STEPS):
            for group in range(GROUPS):
                step(group)
    return spikes, voltage


def schedule_cost(edges, spikes, phase):
    # Synthetic service times per worker step. Spikes add work, and groups
    # alternate short heavy periods. These units are not hardware timings.
    elapsed_barrier = 0
    done = [[0] * STEPS for _ in range(GROUPS)]
    for t in range(STEPS):
        costs = []
        for g in range(GROUPS):
            offset = 0 if phase == "aligned" else 3 * g
            cost = 1 + 2 * spikes[g][t] + 5 * int((t + offset) % 24 < 5)
            dependencies = [done[p][t - lag] for p, lag in edges[g] if t >= lag]
            previous = done[g][t - 1] if t else 0
            done[g][t] = cost + max([previous, *dependencies])
            costs.append(cost)
        elapsed_barrier += max(costs)
    return elapsed_barrier, max(trace[-1] for trace in done)


def study():
    result = {}
    for topology, lag, phase in product(
        ("ring", "dense"), (1, 4), ("aligned", "staggered")
    ):
        edges = connections(topology, lag)
        barrier = local = events = 0
        for seed in SEEDS:
            drive = impulses(seed)
            expected = simulate(edges, drive, False)
            assert expected == simulate(edges, drive, True)
            spikes, _ = expected
            a, b = schedule_cost(edges, spikes, phase)
            barrier += a
            local += b
            events += sum(
                sum(spikes[p][: STEPS - delay]) for ep in edges for p, delay in ep
            )
        possible = sum(len(group) for group in edges) * STEPS * len(SEEDS)
        result[f"{topology}-{lag}-{phase}"] = dict(
            trials=len(SEEDS),
            barrier_units=barrier,
            local_units=local,
            relative=local / barrier,
            delivered_spike_records=events,
            possible_step_records=possible,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(study(), indent=2) + "\n")
