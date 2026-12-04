# 5G SCMA Scheduling: Reproduction Study

> **Project:** Reproducing and evaluating selected results from  
> Zhao et al., *Scheduling and resource allocation in 5G SCMA cellular networks
> using AI-based methods* (2026).

[![Paper](https://img.shields.io/badge/Paper-Journal%20article-blue)](https://doi.org/10.1186/s13638-026-02602-z)
[![Code](https://img.shields.io/badge/Authors%27%20code-GitHub-181717?logo=github)](https://github.com/mczhao1986/SCMA-AI)

This repository documents a **partial, evidence-based reproduction** of the
paper. We ran the available DRL experiments and a ten-seed, local-LLM
variant. The results are useful for understanding the methods and comparing
their behavior, but they are **not an exact reproduction**: some author
modules are missing, several DRL details required approximations, and the
paper's DeepSeek model was not used.

## Results at a glance

| Track | Experiment completed | Main result | Interpretation |
| --- | --- | --- | --- |
| **DRL and SCMA baselines** | 10 seeds; 2,500 episodes per algorithm and fairness weight; final 1,000 episodes evaluated | At fairness weight 1, SCMA methods achieved **0.569–0.648 Mbps**; standard MARL achieved **0.404 Mbps**. | The throughput ordering broadly agrees with the paper, but fairness trends and absolute rates differ. |
| **LLM scheduling variant** | 10 seeds; 80 episodes per seed; local Qwen3 4B | **1.707 ± 0.221 Mbps** mean rate and **0.974 ± 0.024** Jain fairness across runs. | A Qwen-plus-repair result, not the paper's DeepSeek result. 31 of 800 episodes needed allocation repair. |

Rates are in Mbps. `Mean ± SD` is the mean and sample standard deviation
across the 10 run-level results. The paper generally reports plotted trends
and approximate prose values rather than machine-readable tables, so avoid
treating approximate paper values as exact benchmarks.

## Study scope and status

The paper compares proportional fairness (PF), multi-agent reinforcement
learning (MARL), SCMA-aware scheduling variants, and a DeepSeek-based
resource-allocation method. This project investigated two runnable parts of
that work:

1. **DRL track:** ten-seed runs for the available MARL, SCMA-MARL, PF, and
   MASR implementations at fairness weights 1, 10, and 100.
2. **LLM track:** 80 episodes for each of ten seeds using the available
   scheduler with local Ollama Qwen3 4B at fairness weight 50.

The original `DRLLLM/main.py` cannot run as cloned: it imports missing
modules, including `LLM_scheduling_QW.py`, `RL_brain.py`,
`RL_brain_all_allo.py`, and `videoRD.py`. The LLM results below therefore use
an isolated runner for the available scheduler, not the paper's complete
DRLLLM implementation or full method comparison.

## DRL results

Across-seed mean ± sample standard deviation, from the final 1,000 episodes
of each run:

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

### How this compares with the paper

- **Throughput ordering broadly matches:** the SCMA methods outperform PF
  and standard MARL, and MASR_SCMA has the highest rate in these runs.
- **Rate scale differs:** the paper describes SCMA/MASR rates as about
  2 Mbps; the corresponding results here are about 0.57–0.65 Mbps.
- **Fairness-weight trend does not match:** the paper reports fairness
  increasing with the reward weight. Standard MARL fairness in this run is
  non-monotonic and falls to 0.5137 at weight 100. SCMA-MARL fairness also
  declines at weight 100.
- **MASR fairness differs:** the paper describes MASR_SCMA as having the
  worst fairness, whereas this implementation reports 0.9962 at every weight.

These are results from the documented implementation, not evidence that a
specific implementation difference caused a mismatch. See the [DRL
README](DRL/README.md) for the full methods audit, plots, and discussion.

## LLM-track results

The available LLM scheduler was run with **Qwen3 4B (Q4_K_M) locally through
Ollama**, using ten seeds (42–51), 80 episodes per seed, and fairness weight
50. Across the ten run summaries:

| Measure | Result |
| --- | ---: |
| Mean rate | **1.707 ± 0.221 Mbps** |
| Jain fairness | **0.974 ± 0.024** |
| Episodes / saved decisions | **800 / 800** |
| Total Qwen requests | **924** |
| Episodes with deterministic repair | **31 (3.9%)** |
| Assignments removed by repair | **32** |
| Mean episode duration | **28.35 seconds** |

The paper reports a DeepSeek average bitrate approaching 2 Mbps and fairness
above 0.98 for its selected DeepSeek prompt in the overall comparison. Our
rate is of a similar approximate scale, but our mean fairness is lower.
This is **not a controlled model-to-model comparison**: the model, available
code, allocation behavior, and simulator differ. The paper evaluates
fairness weights 1, 10, and 100 and compares two prompts; this Qwen run uses
one prompt and weight 50, so it cannot establish the paper's fairness-weight
trend or prompt comparison.

### Why the LLM result is a hybrid variant

Qwen sometimes returned allocations that exceeded the configured capacity
limits. For each episode, the runner allowed up to five total model
responses, correcting only after a well-formed but invalid allocation. If
all five remained invalid, it applied a deterministic maximum-cardinality
repair that only removes assignments. The raw attempts, validation errors,
repaired matrix, and removed assignments are retained in the decision
records. The final allocations were verified against shape, binary-value,
and capacity requirements.

The reported LLM metrics must therefore be described as **Qwen3 4B with
deterministic constraint repair**, not as raw Qwen performance or an exact
reproduction of the paper's DeepSeek-V3.2-Exp results.

## Important limitations

- **Different LLM:** the paper uses DeepSeek-V3.2-Exp; this project uses the
  locally runnable Qwen3 4B model to avoid paid inference.
- **Incomplete source release:** the original DRLLLM entry point references
  modules absent from the cloned repository. The isolated runner evaluates
  only the scheduler that was available.
- **Different LLM simulation:** the available LLM scheduler uses supplied
  per-user rates as allocation gains and does not model the SCMA SIC
  interference used in the DRL track.
- **Hybrid allocation handling:** 31 LLM episodes required deterministic
  repair after model retries. This affects the method and must be disclosed.
- **DRL approximations:** the channel, reward, action representation, and
  MASR selection include documented substitutions or assumptions. The paper
  also leaves some simulation details unspecified.
- **Limited LLM weight sweep:** only fairness weight 50 was used for the
  full Qwen run; the paper reports 1, 10, and 100.

For these reasons, present this work as a **partial reproduction and
implementation study**. The experiments help evaluate trends and expose
reproducibility gaps; they do not prove exact replication of the paper.

## Reproducibility and result files

### DRL

From the repository root in PowerShell:

```powershell
cd SCMA-AI\DRL
.\.venv\Scripts\python.exe main.py --runs 10
```

The ten-run metrics and summary are saved under
[`DRL/outputs`](DRL/outputs); setup instructions and implementation details
are in the [DRL README](DRL/README.md).

### Local Qwen LLM variant

Install Ollama, download `qwen3:4b`, and start the Ollama service. Then, from
the repository root in PowerShell:

```powershell
cd SCMA-AI\DRLLLM
..\DRL\.venv\Scripts\python.exe run_llm.py `
  --provider ollama --episodes 80 --runs 10 --seed 42 --fairness-weight 50
```

The run uses local inference and does not require an API key. Full setup,
offline tests, and retry/repair behavior are described in the
[DRLLLM README](DRLLLM/README.md).

### Final result artifacts

- [DRL run metrics](DRL/outputs/paper_metrics.csv)
- [DRL across-run summary](DRL/outputs/paper_metrics_summary.csv)
- [LLM per-run metrics](DRLLLM/outputs/llm_metrics.csv)
- [LLM per-episode checkpoints](DRLLLM/outputs/llm_episode_metrics.csv)
- [LLM allocation decisions and repair records](DRLLLM/outputs/llm_decisions)
- [Full LLM run log](DRLLLM/outputs/qwen3_4b_80x10_hybrid_20261204.log)

## Paper and source repository

- **Paper:** [Zhao et al., *Scheduling and resource allocation in 5G SCMA
  cellular networks using AI-based methods*, Journal on Wireless
  Communications and Networking (2026)](https://doi.org/10.1186/s13638-026-02602-z)
- **Authors' code:** [mczhao1986/SCMA-AI on GitHub](https://github.com/mczhao1986/SCMA-AI)
