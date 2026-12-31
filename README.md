# SWP-H

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

**Hierarchical Spiking Weight Programming** investigates whether a recurrent spiking controller can locate and repair a faulty neural circuit without backpropagation. The central question is whether spikes improve on simple statistics when every method can propose just one local edit.

The CPU experiment holds a delayed input in memory, predicts a healthy readout, and uses prediction errors to select one of 64 weight matrices. A low-rank edit must improve validation error while preserving a specified input subspace. The original weights remain available for rollback. A separate delayed XOR task tests a circuit written directly from a specification.

## Findings

On 200 synthetic trials with transient sensor noise, the trained controller found **84%** of rank-one faults and removed **68.7%** of held-out error on average. A clipped mean found **93%** and removed **76.0%**. These results leave the benefit of spiking control unproven.

In a separate 200-seed study, mixing output coordinates and changing group selection raised localization from **1% to 90%** for faults hidden from the original sensor. With the same localization, selecting the edit rank from the residual spectrum raised recovery on rank-four faults from **21.4% to 79.6%**.

The target consists of 131,072 synthetic linear weights. Repair requires healthy reference data, noisy desired outputs and a known protected subspace. The study does not establish LLM performance, energy savings or autonomous discovery of logic.

## Reproduce

Use Python 3.10 or 3.11 with NumPy 1.25.2. The recorded runs used Python 3.10.18 on macOS arm64. No model download or GPU is required.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m swph.experiment
python -m swph.experiment --followup
```

The two runs write to `runs/main/` and `runs/followup/`. Each produces a training log, trial CSV, JSON summary and an example patch if a baseline edit passes validation under burst noise. Use `--seeds 5 --out runs/smoke` for a short run. To revisit the pilot seeds with the current comparison methods, use `--first-test 1000 --seeds 30 --out runs/pilot`.

## Research files

- [Design and primary sources](docs/design.md), [experiment log](docs/experiments.md) and [roadmap](docs/roadmap.md) are in Japanese.
- [Main results](docs/results/main/summary.json) and [follow-up results](docs/results/followup/summary.json) include paired bootstrap intervals. Trial-level CSV files sit alongside each summary.

## License

SWP-H is released under the [MIT License](LICENSE). The [SARA components](swph/sara/) include the LIF neuron and three-factor learning manager from `sara-engine-project` and retain their [original MIT notice](swph/sara/LICENSE).
