# DRL simulation

This folder contains the baseline simulation entry point. The original repository
does not include `videoRD.py` or `RL_brain_all_allo.py`; the local replacements
are approximations, not the authors' implementations. In particular,
`videoRD.video_RD_value` currently returns the input bitrate unchanged. Do not
interpret results produced with these replacements as an exact reproduction of
the paper.

## Windows setup

From this folder in PowerShell, create the environment and install requirements:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run a short smoke test first:

```powershell
.\.venv\Scripts\python.exe main.py --episodes 5 --evaluation-episodes 3 --parameters 1 --runs 1
```

The `--evaluation-episodes` value is the number of final episodes included in
the reported metrics. For example, the smoke-test command evaluates its final
three episodes.

Run the focused unit tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest test_rl_brain.py test_channel_model.py
```

Run the paper's fairness-weight settings with the code's default episode counts:

```powershell
.\.venv\Scripts\python.exe main.py --runs 10
```

The simulation runs in the console, reports progress, and writes PDF plots plus
`outputs\paper_metrics.csv` (one row per run) and
`outputs\paper_metrics_summary.csv` (means and sample standard deviations across
runs). Summary plots show means with standard-deviation error bars. Seeds are
`--seed` through `--seed + --runs - 1`. The full ten-run experiment is
computationally expensive.

## Replication status and reporting

The current implementation is a documented, partial reproduction, not a
bit-for-bit reproduction. The defaults run 2,500 episodes per algorithm and
fairness weight; the final 1,000 episodes (episodes 1,501–2,500) are used for
reported average user rates and Jain fairness. The default fairness weights are
1, 10, and 100, and the ten-run seeds start at 42. A shortened smoke test checks
that the pipeline runs; it is not evidence that the paper's findings have been
replicated. The full default experiment was run with
`.\.venv\Scripts\python.exe main.py --runs 10`: 10 seeds (42–51), 2,500
episodes per algorithm and fairness weight, and the final 1,000 episodes
evaluated. Validation found 150 finite raw rows, 15 ten-run summary groups,
and both summary plots.

The `paper_metrics.csv` rows contain one run/algorithm/fairness-weight result.
`mean_rate_mbps` is the mean of the per-user rates in that evaluation window;
`ue_1_mean_rate_mbps` through `ue_6_mean_rate_mbps` retain the individual-user
means; and `jain_fairness` is computed from those per-user means. The summary
CSV groups by algorithm and fairness weight and reports the across-run mean and
sample standard deviation. Preserve both CSVs when preparing tables or plots,
and report the number of runs, evaluation window, and standard deviation with
any result.

### Paper alignment and known deviations

| Topic | Current implementation | Qualification |
| --- | --- | --- |
| Core settings | 6 UEs, 4 RBs, 180 kHz/RB, 30 dBm, 1 ms slots, 30 Hz Doppler | Confirmed from the supplied paper and code audit. |
| Channel | Per-UE/per-RB Rayleigh fading with a first-order Gauss-Markov process | Matches Jakes correlation at one slot only; not the complete Jakes temporal process. |
| SCMA decoding | Same-RB interference from allocated users with weaker channel gains | The paper gives the rate-gap formula `gamma = -1.5 / ln(5 * BER)` but does not give a BER target; this implementation assumes `gamma = 1`. |
| MARL reward | Achieved allocated rate plus fairness weight times the next-state Jain index | Follows the paper's rate-plus-fairness form; Eq. 12 does not clearly specify how the global fairness index is attributed among multiple users on one RB. |
| MARL allocation | Each RB agent selects a set of users subject to allocation limits; replay stores the full selected-user mask | A multi-user action is represented by per-user Q outputs and multi-hot replay, not an enumerated joint-action Q table. |
| MASR | Candidate allocations are ranked using isolated per-RB rates | The final achieved rates include interference, so selection and realized-throughput objectives differ. |
| Missing author modules | Local `RL_brain_all_allo.py` adapter and identity bitrate mapping | These are substitutes for missing source, not validated equivalents. |

During project reporting, distinguish paper specifications from implementation
choices and unresolved approximations. Do not describe the generated output as
an exact replication or compare smoke-test metrics as if they were the paper's
final results. The full run used Python 3.12.9, NumPy 1.26.4, TensorFlow 2.18.1,
and Keras 3.15.1. TensorFlow emitted graph-reset deprecation and retracing
warnings, but the process completed successfully.

### Full-run results

The table reports across-seed mean ± sample standard deviation from
`outputs\paper_metrics_summary.csv`. Rates are in Mbps; fairness is Jain's
index.

| Fairness weight | Algorithm | Mean rate (Mbps) | Jain fairness |
| ---: | --- | ---: | ---: |
| 1 | MARL | 0.404 ± 0.026 | 0.5748 ± 0.1343 |
| 1 | MARL_SCMA_2_1 | 0.574 ± 0.022 | 0.9968 ± 0.0016 |
| 1 | MARL_SCMA_3_2 | 0.569 ± 0.023 | 0.9929 ± 0.0060 |
| 1 | MASR_SCMA_3_2 | 0.648 ± 0.026 | 0.9962 ± 0.0034 |
| 1 | PF | 0.490 ± 0.024 | 0.9783 ± 0.0076 |
| 10 | MARL | 0.363 ± 0.030 | 0.7561 ± 0.0656 |
| 10 | MARL_SCMA_2_1 | 0.575 ± 0.027 | 0.9954 ± 0.0031 |
| 10 | MARL_SCMA_3_2 | 0.572 ± 0.028 | 0.9914 ± 0.0059 |
| 10 | MASR_SCMA_3_2 | 0.648 ± 0.026 | 0.9962 ± 0.0034 |
| 10 | PF | 0.490 ± 0.024 | 0.9783 ± 0.0076 |
| 100 | MARL | 0.361 ± 0.039 | 0.5137 ± 0.1055 |
| 100 | MARL_SCMA_2_1 | 0.573 ± 0.029 | 0.9903 ± 0.0091 |
| 100 | MARL_SCMA_3_2 | 0.568 ± 0.022 | 0.9816 ± 0.0147 |
| 100 | MASR_SCMA_3_2 | 0.648 ± 0.026 | 0.9962 ± 0.0034 |
| 100 | PF | 0.490 ± 0.024 | 0.9783 ± 0.0076 |

The paper states that fairness improves as its reward weight increases and that
the MARL fairness values exceed 0.99 above weight 20. This run does not
reproduce that trend: standard MARL fairness is non-monotonic and falls to
0.5137 at weight 100; the SCMA MARL variants remain high but also decline at
weight 100. PF and MASR are unchanged across weights, as expected for these
non-learning baselines. Treat these numbers as results from the documented
approximation, not as confirmation of the paper's findings.

### Comparison with the paper

Paper source: [Zhao et al., “Scheduling and resource allocation in 5G SCMA
cellular networks using AI-based methods,” Journal on Wireless Communications
and Networking (2026)](https://link.springer.com/article/10.1186/s13638-026-02602-z).
The cited claims below are from Section 5.1 (pp. 18–19), Figs. 6–7, and
Section 5.3 (pp. 21–22).

The paper's Section 5.1 and Figs. 6–7 report trends, not a result table with
machine-readable point values. The comparisons below therefore use exact
values from this simulation and quote only the paper's stated findings; the
paper's plotted points have not been digitized.

| Comparison | Paper reports | This ten-run simulation | Assessment |
| --- | --- | --- | --- |
| Throughput ordering | SCMA methods outperform PF and standard MARL; MASR_SCMA has the highest average bitrate. | At every weight: MASR 0.648 Mbps, MARL_SCMA variants 0.569–0.575 Mbps, PF 0.490 Mbps, standard MARL 0.361–0.404 Mbps. | Direction broadly matches. |
| Throughput scale | Section 5.3 describes SCMA/MASR/DeepSeek average rates as about 2 Mbps. | The corresponding SCMA/MASR rates here are about 0.57–0.65 Mbps. | Large scale gap: these values are roughly 68–72% below 2 Mbps. Treat as approximate because the paper gives a prose estimate, not exact plotted values. |
| Standard MARL fairness vs. weight | Fig. 6 says fairness increases with the weight; for weights above 20, MARL fairness exceeds 0.99. | Jain fairness is 0.5748 at weight 1, 0.7561 at 10, and 0.5137 at 100. | Does not match: the weight-100 result is far below 0.99, and the trend is non-monotonic. |
| SCMA MARL fairness vs. weight | Fig. 6 says MARL_SCMA_3_2 and MARL_SCMA_2_1 also exceed 0.99 above weight 20; Section 5.1 says fairness improves with the weight. | At weight 100, MARL_SCMA_2_1 is 0.9903 and MARL_SCMA_3_2 is 0.9816. Both decline from their weight-1 fairness of 0.9968 and 0.9929. | 2_1 barely exceeds 0.99; 3_2 misses it. Neither follows the stated increasing trend. |
| MASR fairness | Section 5.1 describes MASR_SCMA as having the worst fairness because it focuses on throughput. | MASR fairness is 0.9962 at all three weights, the highest of these methods in this run. | Does not match the reported fairness characterization. |
| Throughput trade-off | For standard MARL, raising the weight to 100 reduces rate by about 0.03 Mbps; SCMA MARL rate stays stable or improves. | Standard MARL falls by 0.043 Mbps from weight 1 to 100. SCMA MARL rates are nearly flat: 0.569–0.575 Mbps. | SCMA rate stability matches; standard MARL rate falls somewhat more than the paper's approximate 0.03 Mbps. |

These are not a controlled, exact reproduction comparison. The paper's plotted
rates are approximate in the prose, and the simulation has known differences
including the substitute source modules, approximate fading, unspecified BER
rate-gap factor, and an approximate MASR selection objective. The mismatches
identify what to investigate next; they do not by themselves establish which
implementation difference caused each one.

## Channel-model approximation

The simulation applies 30 Hz temporally correlated Rayleigh fading using a
first-order Gauss-Markov process whose one-slot correlation matches the Jakes
correlation at the 1 ms simulation interval, with an independent channel
coefficient for each UE/RB pair. This first-order process matches Jakes only
at a one-slot lag; it is still an approximation, not an exact reproduction.
Each algorithm reuses the same seeded channel trace for comparisons.

For SCMA allocations, rates include same-RB interference from allocated users
with weaker channel gains, following the paper's SIC interference expression.
The paper relates the rate-gap factor to a target BER as
`gamma = -1.5 / ln(5 * BER)`, but does not specify the target BER; the code
assumes a unit factor. Rates are expressed in Mbps, corresponding to the paper's
rate scaling by one million. MARL rewards use achieved instantaneous rate plus
the fairness-weighted next-state Jain index (rather than the change in Jain
index); all users' average rates decay/update each slot. The SCMA replay buffer
stores the full binary user-allocation mask for each RB, and the Q-target update
trains every selected user output against its allocated rate and the shared
next-state value.
