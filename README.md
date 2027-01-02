# SWP-H

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

**Hierarchical Spiking Weight Programming** investigates whether a recurrent spiking controller can locate and repair a faulty neural circuit without backpropagation. The central question is whether spikes improve on simple statistics when every method can propose just one local edit.

The CPU experiment holds a delayed input in memory, predicts a healthy readout, and uses prediction errors to select one of 64 weight matrices. A low-rank edit must improve validation error while preserving a specified input subspace. The original weights remain available for rollback. A separate delayed XOR task tests a circuit written directly from a specification.

## Architecture overview

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 210, "nodeSpacing": 24, "rankSpacing": 26}}}%%
flowchart TD
    Inputs["Synthetic observations"]

    subgraph Core["Model construction and adaptation"]
        Build["Selective memory<br/>and readout"]
        Monitor["Latent prediction<br/>and monitoring"]
        Select["Hierarchical search<br/>Statistical or spiking control"]
        Edit["Local update<br/>or memory restore"]
        Verify{"Validation and<br/>protection passed?"}
        Use["Use the candidate"]
        Hold["Hold and monitor"]

        Build --> Monitor --> Select --> Edit --> Verify
        Verify -->|Pass| Use
        Verify -->|Fail or expire| Hold
        Use -.-> Monitor
        Hold -.-> Monitor
    end

    subgraph Studies["Separate research experiments"]
        Transfer["Weight transfer<br/>Align, validate, apply or hold"]
        Revision["Claim revision<br/>Check evidence origin and scope"]
        Transfer ~~~ Revision
    end

    Engine["Rust CPU · Metal kernels<br/>Python reference and analysis"]
    Inputs --> Core
    Inputs --> Studies
    Core -.-> Engine
    Studies -.-> Engine
```

The diagram summarizes the adaptation loop and the separate benchmarks. [Integrated model](docs/adaptive.md) · [Rust and Metal design](docs/rust-metal.md) · [Roadmap](docs/roadmap.md)

## Revising claims with independent evidence

E29 used synthetic evidence histories with known changes, shared sources, and missing observations. At the same observation and verification limits, independent verification reduced false rejection from 3.88% to 0.20% and raised retention from 91.35% to 99.15%. Correction fell from 92.19% to 73.31%. [Study and results](docs/hypothesis-revision-experiment.md)

```sh
cargo run --release --offline --bin revision -- cpu
python -m swph.revision_report runs/revision-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin revision -- metal
python -m swph.revision_report runs/revision-cpu --metal runs/revision-metal
```

## Choosing whether to transfer a weight patch

E28 compares direct copying, alignment, and holding the update when the coordinate family is unknown. With an eight-weight limit, adding a protection bound reduced false approvals among committed transfers from 5.70% to 0.71%. The commit rate fell from 55.81% to 46.97%. [Study and results](docs/transfer-routing.md)

```sh
cargo run --release --offline --bin transplant -- cpu runs/transfer-routing-cpu adaptive
python -m swph.transfer_routing_report runs/transfer-routing-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin transplant -- metal runs/transfer-routing-metal adaptive
python -m swph.transfer_routing_report runs/transfer-routing-cpu --metal runs/transfer-routing-metal
```

## Transferring local weights between synthetic circuits

E27 compared direct copying, random placement, and activation alignment with the same eight-weight write budget. Under an unknown orthogonal rotation, aligned transfer achieved 95.14% target accuracy and 97.07% accuracy on the recipient’s existing task. The CPU and Metal runs produced identical trial records. [Study and results](docs/transplant-experiment.md) · [Research plan](docs/weight-transplant.md)

```sh
cargo run --release --offline --bin transplant -- cpu
python -m swph.transplant_report runs/transplant-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin transplant -- metal
python -m swph.transplant_report runs/transplant-cpu --metal runs/transplant-metal
```

## Replaying deliveries after an abrupt change

E26 changes the first training decision and replays the same subsequent observations under a shared budget. Adverse evidence blocked deployment in all 111 paired decisions spanning a real change. After later deliveries, starting with the newest observation reduced mean recovery wait from 3.000 to 2.200 windows compared with holding the update. The initial forecast was never deployed in these paired decisions. [Study and results](docs/replay-recovery.md)

```sh
cargo run --release --offline --bin followup -- cpu
python -m swph.followup_report runs/followup-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin followup -- metal
python -m swph.followup_report runs/followup-cpu --metal runs/followup-metal
```

## Measuring the value of an observation

E25 forks the learner state after monitoring. It compares one regression using the oldest eligible observation, one using the newest, and holding the update. Across 2,428 paired decisions, the newest observation reduced mean MSE at horizons of one, two, and four windows from 0.029198 to 0.020225. In the 115 decisions spanning a real change, both regressions used the initial model at the evaluated horizons. A rule that prioritizes coverage four windows ahead cut the live recovery wait from 1.702 to 1.671 windows compared with Retain. [Study and results](docs/observation-value.md)

```sh
cargo run --release --offline --bin forks -- cpu
python -m swph.forks_report runs/forks-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin forks -- metal
python -m swph.forks_report runs/forks-cpu --metal runs/forks-metal
```

## Checking candidate validity before switching

E24 checks whether the current candidate can still serve the next window before switching on timing alone. Across the same candidate pairs, keeping the older observation when that candidate remains usable reduced switches with no real change from 535 to 484 out of 2,224, with 90 of 96 real changes still followed by a switch. An additional deadline check reduced these switches to 267 and followed 88 real changes. All policies use the same monitoring and training budget. [Study and results](docs/candidate-retention.md)

```sh
cargo run --release --offline --bin retention -- cpu
python -m swph.matched_report runs/retention-cpu --retention
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin retention -- metal
python -m swph.matched_report runs/retention-cpu --retention --metal runs/retention-metal
```

## Comparing observations on the same monitored banks

E23 reserves eight of each observation's 16 monitored banks for direct comparison under the same one-training-step budget. The benchmark varies shared interference and real environment changes independently. On the same candidate pairs, same-bank evidence reduced switches with no real change from 718 to 539 out of 2,253. Switches across a real change fell from 96 to 94 out of 96. With variable delay and outages, the average recovery wait rose from 1.691 to 1.752 windows compared with E22's conditional rule. [Study and results](docs/matched-delivery.md)

```sh
cargo run --release --offline --bin matched -- cpu
python -m swph.matched_report runs/matched-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin matched -- metal
python -m swph.matched_report runs/matched-cpu --metal runs/matched-metal
```

## Switching to the newest observation conditionally

E22 compares timestamp order, always choosing the newest eligible observation, and switching to the newest when at least two signals agree. The signals are the older observation's remaining lifetime, the age gap, and disagreement between monitoring results. With variable delay and outages, the conditional policy recovered in 99 of 512 short stable periods, compared with 98 for each fixed policy. Its wait and weight-write differences against timestamp order were small, with uncertainty intervals that include zero. At a fixed three-window delay all policies matched. [Study and results](docs/conditional-delivery.md)

```sh
cargo run --release --offline --bin conditional -- cpu
python -m swph.batch_report runs/conditional-cpu --conditional
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin conditional -- metal
python -m swph.batch_report runs/conditional-cpu --conditional --metal runs/conditional-metal
```

## Choosing a regression input when deliveries coincide

E21 lets two observations arrive in one window as delays fall. Both policies monitor both observations in timestamp order and have one training slot per window. They differ in whether they choose the oldest or newest eligible observation. With variable delay and outages, both recovered in 71 of 256 short stable periods. Choosing the newest reduced worst-16-window MSE from 0.084776 to 0.084618 and increased the mean wait after observations arrived from 4.026 to 4.125 windows. The histories matched at a fixed three-window delay. [Study and results](docs/batch-delivery.md)

```sh
cargo run --release --offline --bin batch -- cpu
python -m swph.batch_report runs/batch-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin batch -- metal
python -m swph.batch_report runs/batch-cpu --metal runs/batch-metal
```

## Distinguishing outages from delivery delay

E20 compares post-gap regression triggered by delivery time with regression triggered by gaps in observation timestamps. With variable delay and missing observations, the timestamp rule avoided 170 early updates triggered solely by longer delivery intervals. It shortened the mean wait after observations arrived from 3.886 to 3.683 windows compared with E19's delivery-time rule. At a fixed three-window delay, both rules produced identical histories. The overall recovery-rate difference against the baseline remains uncertain. [Study and results](docs/delivery-gaps.md)

```sh
cargo run --release --offline --bin gap -- cpu
python -m swph.gap_report runs/gap-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin gap -- metal
python -m swph.gap_report runs/gap-cpu --metal runs/gap-metal
```

## Allocating deliveries after a gap

E19 compares early selective regression with partial verification under the same budget. Across nine conditions with missing observations, early regression recovered in 612 of 1,152 stable periods, compared with 608 for partial verification priority and 591 for the baseline. With a fixed three-window delay, early regression shortened the mean censored wait after observations arrived from 5.074 to 4.652 windows. Its worst-16-window MSE was 0.088131, compared with 0.088321 for the baseline, with an uncertainty interval that includes zero. [Study and results](docs/resume.md)

```sh
cargo run --release --offline --bin resume -- cpu
python -m swph.resume_report runs/resume-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin resume -- metal
python -m swph.resume_report runs/resume-cpu --metal runs/resume-metal
```

## Forecasting persistence before renewal

E18 tests whether a candidate supported by a reserved sample is likely to remain useful at its next eligible output. Screening before verification cut checks from 1,352 to 430 and raised recoveries from 1,004 to 1,056 of 2,304 stable periods compared with E17-style renewal. The baseline without extra verification recovered in 1,068 periods and recovered sooner after observations arrived. It remains the reference policy. [Study and results](docs/persistence.md)

```sh
cargo run --release --offline --bin persistence -- cpu
python -m swph.renewal_report runs/persistence-cpu --persistence
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin persistence -- metal
python -m swph.renewal_report runs/persistence-cpu --persistence --metal runs/persistence-metal
```

## Renewing a candidate's expiry

E17 tests a two-window expiry extension for the same candidate when a later, independent verification sample supports it. Across 18 conditions, renewal raised recovery from 1,004 to 1,024 of 2,304 stable periods versus verification alone. The baseline without verification recovered in 1,070 periods. Of 446 output windows enabled by renewal, 197 had higher MSE than the initial model. [Study and results](docs/renewal.md)

```sh
cargo run --release --offline --bin renewal -- cpu
python -m swph.renewal_report runs/renewal-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin renewal -- metal
python -m swph.renewal_report runs/renewal-cpu --metal runs/renewal-metal
```

A separate toy study checks deterministic spike output under dependency-based scheduling inspired by Eva. [Asynchronous scheduling study](docs/async-study.md)

## Comparing verification timing

E16 uses eight independent observations reserved for verification. It compares verifying a suspicious candidate in the same delivery with waiting for the next delivery, under the same budget. Across nine conditions with missing observations, same-delivery verification recovered in 594 of 1,152 stable periods versus 547 with next-delivery verification. After three stable observations arrived, the mean censored wait was 4.89 versus 5.38 windows. The baseline without extra verification recovered in 612 periods and waited 4.55 windows. [Study and results](docs/holdout.md)

```sh
cargo run --release --offline --bin holdout -- cpu
python -m swph.holdout_report runs/holdout-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin holdout -- metal
python -m swph.holdout_report runs/holdout-cpu --metal runs/holdout-metal
```

## Separating expiry rules

E15 separates the seven-window deadline from expiry triggered by unfavorable new observations. It crosses three stable-period lengths with four outage positions and compares selective partial verification under the same budget. In 12-window stable periods, unfavorable feedback raised recovery from 32 to 46 of 512 periods when the deadline was active. Adding the deadline to unfavorable-feedback expiry lowered mean worst-16-window MSE across all conditions from 0.087864 to 0.087612. Verifying only candidates with strong unfavorable evidence reached 995 of 1,536 periods, compared with 996 for the baseline and 936 when every outage required verification. [Study and results](docs/expiry.md)

```sh
cargo run --release --offline --bin expiry -- cpu
python -m swph.expiry_report runs/expiry-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin expiry -- metal
python -m swph.expiry_report runs/expiry-cpu --metal runs/expiry-metal
```

## Expiring stale candidates

E14 compares age-aware expiry, persistence checks for state-independent changes, and post-gap validation with the same monitoring and candidate-training budget. With a fixed three-window delay and short stable periods, expiry raised recovery from 106 to 111 of 128 periods. The mean worst-16-window MSE fell from 0.090712 to 0.088342, and its 95% difference interval includes zero. An extra validation pass after missing feedback reduced short-period recovery. [Study and results](docs/validation.md)

```sh
cargo run --release --offline --bin validation -- cpu
python -m swph.validation_report runs/validation-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin validation -- metal
python -m swph.validation_report runs/validation-cpu --metal runs/validation-metal
```

## Rotating monitoring circuits

E13 compares fixed monitoring, rotation, and periodic scans of all 64 circuits under the same monitoring budget and candidate-training cap. Rotation caught 128 of 128 state-dependent changes outside the fixed group. Full scans every fourth delivery caught 127. With three windows of delay and short stable periods, rotation reached the accuracy target in 110 of 128 periods, compared with 68 for full scans and 88 for fixed monitoring. Fixed monitoring had the lowest worst-16-window error in that condition. [Study and results](docs/coverage.md)

```sh
cargo run --release --offline --bin coverage -- cpu
python -m swph.coverage_report runs/coverage-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin coverage -- metal
python -m swph.coverage_report runs/coverage-cpu --metal runs/coverage-metal
```

## Resuming candidate training

E12 monitors 16 observations and 16 circuits during delayed holds. After two consistent comparisons it resumes candidate learning. It also checks the full model periodically and uses the E11 update path for feedback at most one window old. Across eight synthetic conditions, it cut CPU time by **21.93%** and logical weight writes by **26.72%**, with **1.48%** higher mean MSE. With long variable delays and missing observations, mean recovery improved from 25.04 to 22.64 windows. Recovery reached the accuracy target in 56 of 128 short stable spells, up from 40. [Study and results](docs/recovery.md)

```sh
cargo run --release --offline --bin recovery -- cpu
python -m swph.recovery_report runs/recovery-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin recovery -- metal
python -m swph.recovery_report runs/recovery-cpu --metal runs/recovery-metal
```

## Predicting when to resume updates

[E11](docs/lifetime.md) forecasts how long the current environment will last and how long a candidate will keep improving on the initial model. During a hold, the initial weights serve predictions while a separate candidate continues learning. Only timestamped observations update the two forecasts. The controller can resume without a task ID or a signal that the environment has stabilized.

Across seven equally weighted synthetic conditions, E11 reduced pre-update MSE by **5.86%** versus the E10 three-action controller. With 4–10 windows of delay and missing observations, mean recovery time fell from 31.45 to 23.06 windows. CPU time rose by 17.25% and logical weight writes by 51.06%. Under continuous rapid changes with a three-window delay, freezing the initial model still performed better.

```sh
cargo run --release --offline --bin lifetime -- cpu
python -m swph.lifetime_report runs/lifetime-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin lifetime -- metal
python -m swph.lifetime_report runs/lifetime-cpu --metal runs/lifetime-metal
```

[Results](docs/results/lifetime/summary.json) include survival probabilities, recovery times, worst rolling errors and costs for 32 seeds with 512 windows each.

## Adaptive switching

[E10](docs/switching.md) lets a Rust controller restore a snapshot, edit one local map, update several maps by regression or hold the current weights. It estimates the scale and persistence of a change using delivered observations. A Metal kernel compares the observed slopes against the current model, the last observation and up to four snapshots.

Across six equally weighted synthetic conditions, switching reduced mean pre-update MSE by **7.84%** and CPU update time by **67.75%** versus E9 regression with recall. The error improvement depended on the fast, delayed condition. Across the other five, MSE increased by 1.80%. Selective regression with the same recall and hold rules performed about as well without the rank-one branch. A synchronous Metal dispatch per window was slower than CPU execution on the M4.

```sh
cargo run --release --offline --bin switching -- cpu
python -m swph.switching_report runs/switching-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin switching -- metal
python -m swph.switching_report runs/switching-cpu --metal runs/switching-metal
```

[Results and paired comparisons](docs/results/switching/summary.json) cover 14 policies on 32 seeds with 256 windows each. CPU and Metal produced identical decision logs.

## Continual learning

[E9](docs/continual.md) tests 12 policies over 256 windows in each of 32 synthetic environments under six schedules. The learner receives noisy feedback without change times or task IDs. It can recall up to four snapshots and predict the effect of a proposed edit before spending its single validation opportunity.

On the standard schedule, recall reduced the integrated model’s mean **pre-update MSE by 34.8%** compared with removing memory. When a previous regime returned, the mean wait to reach MSE ≤ 0.003 fell from 6.28 windows without memory to 1.00. Clipped scores and a direct gain estimate performed as well as the spiking controller with learned gain correction. Updating all 64 readouts with regression and recall had the lowest error in five schedules, with a larger write budget. With changes every four windows and feedback three windows late, the frozen model won.

```sh
cargo run --release --offline --bin continual -- cpu
python -m swph.continual_report runs/continual-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin continual -- metal
python -m swph.continual_report runs/continual-metal --compare-cpu runs/continual-cpu
```

[Results](docs/results/continual/summary.json) include paired intervals, historical recall, candidate forecasts and the cost of deploying stale updates.

## Integrated experiment

[The E8 model](docs/adaptive.md) learns a state machine and 64 continuous readouts from scratch. Metal predicts a two-dimensional signal before the next reading arrives. Rust uses the residual to select two groups, runs a recurrent spiking controller on 16 candidates, and validates one rank-one update against fresh observations. No backpropagation, pretrained weights or test scores enter the update.

Across 64 synthetic environments, 16 rounds reduced held-out MSE by **82.36%** on average when initial observations were incomplete and **96.58%** after changes to editable weights in the environment. In the first condition, a clipped sum reached **83.99%**. The evidence supports adaptation using future readings. A unique advantage of spiking remains unproven. Changes confined to protected directions could not be learned.

```sh
cargo run --release --offline --bin adaptive -- cpu
python -m swph.adaptive_report runs/adaptive-cpu
# Optional on macOS with Metal
cargo run --release --offline --features metal --bin adaptive -- metal
python -m swph.adaptive_report runs/adaptive-metal --compare-cpu runs/adaptive-cpu
```

The native executable has no external crate dependencies. The reporting step requires NumPy. [E8 results](docs/results/adaptive/summary.json) include paired intervals, controls and error trajectories.

## Earlier experiments

- [Spiking control and cost](docs/controller-study.md) compares five training histories on the same 200 test seeds. Under three-tick bursts, a stabilized RSNN localized **91.3%** of faults, its fixed initialization **91.8%**, and a statistic suppressing sustained outliers **97.8%**. A refractory period helped on long bursts, but a simple spacing rule also worked. The study found no unique spiking advantage.
- A Rust selector and local validation cut median CPU time from **577 to 203 µs** for selection through validation with matched settings. This excludes observation and training.
- [Coordinate correspondence](docs/transport.md) tests known permutations in a synthetic control inspired by [360°-JEPA v4](https://arxiv.org/html/2612.22573v4).
- [From scratch with Rust and Metal](docs/rust-metal.md) learns a small two-register machine by finite search and frequency counts. Apple M4 GPU inference matched Rust on 12,288 sequences. E8 extends this task to continuous forecasts and online edits.

## Initial findings

On 200 synthetic trials with transient sensor noise, the trained controller found **84%** of rank-one faults and removed **68.7%** of held-out error on average. A clipped mean found **93%** and removed **76.0%**. These results leave the benefit of spiking control unproven.

In a separate 200-seed study, mixing output coordinates and changing group selection raised localization from **1% to 90%** for faults hidden from the original sensor. With the same localization, selecting the edit rank from the residual spectrum raised recovery on rank-four faults from **21.4% to 79.6%**.

The initial repair target consists of 131,072 synthetic linear weights. Repair requires healthy reference data, noisy desired outputs and a known protected subspace. The study does not establish LLM performance, energy savings or autonomous discovery of logic.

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

## Native experiments

Run these commands from the project root after the Python setup. The Rust crate has no external dependencies. Build the release library before running the native Python tests. The CPU study uses macOS or Linux and a single OpenBLAS thread.

```sh
cargo test --offline
cargo build --release --offline
export OPENBLAS_NUM_THREADS=1
python -m unittest -v
python -m swph.study
python -m swph.study --stable
python -m swph.profile
python -m swph.transport
cargo run --release --offline --bin scratch
```

Outputs are under `runs/study/`, `runs/stable/`, `runs/profile.json` and `runs/transport/`. The checked-in trial CSVs for E4 and E5 use gzip. The Rust executable prints the model and scores. On a Metal-capable Mac with the macOS SDK, run `cargo run --release --offline --features metal --bin scratch` to compile the shader at runtime and check every output against the CPU.

## Research files

- [Design and primary sources](docs/design.md), [experiment log](docs/experiments.md) and [roadmap](docs/roadmap.md) are in Japanese.
- [Main results](docs/results/main/summary.json) and [follow-up results](docs/results/followup/summary.json) include paired bootstrap intervals. Trial-level CSV files sit alongside each summary.

## License

SWP-H is released under the [MIT License](LICENSE). The [SARA components](swph/sara/) include the LIF neuron and three-factor learning manager from `sara-engine-project` and retain their [original MIT notice](swph/sara/LICENSE).
