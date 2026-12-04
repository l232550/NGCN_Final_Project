# LLM scheduling track

## Status

The main `main.py` in this folder is not currently a runnable experiment entry
point. It imports files that are absent from this folder, including
`LLM_scheduling_QW.py`, `RL_brain.py`, `RL_brain_all_allo.py`, and `videoRD.py`,
and its plotting code writes to hard-coded Linux paths. The original paper
entry point therefore cannot run as cloned. A paper-scale run of the available
isolated scheduler has now completed; results and deviations are recorded
below.

`run_llm.py` is an isolated runner for the available
`WirelessResourceScheduler` in `LLM_scheduling.py`. It runs only this scheduler,
not the paper's full algorithm comparison, and it does not restore the missing
Qwen scheduler or DQN modules. The existing LLM scheduler's performance model
uses the supplied per-user rates as allocation gains; it does not model the
SCMA SIC interference in `DRL`.

The paper lists DeepSeek-V3.2-Exp. The current OpenRouter listing shows that
model as paid, with no DeepSeek `:free` variant. This runner therefore defaults
to local Ollama with Qwen3 4B, which is a different model and must not be
described as an exact reproduction. A full-size Qwen run is useful as a
zero-cost variant, but it does not restore the paper's missing modules or
validate its exact findings.

## Setup

From this folder in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`tkinter` is part of the standard Windows Python installation. Install Ollama
for Windows, then download the Qwen3 4B model from PowerShell:

```powershell
ollama pull qwen3:4b
ollama list
```

Start the Ollama application/server before running the experiment. The runner
uses `http://127.0.0.1:11434` only for this provider, needs no API key, and
doesn't send prompts to an external service. The Ollama model listing reports
Qwen3 4B at about 2.5 GB. In the initial one-episode pilot, one response took
about 50.7 seconds on this PC; timings can vary.

Start with one local episode. The runner disables Qwen3 thinking, caps its
response at 160 tokens, and gives each Ollama request a 90-second timeout. It
normally makes one request per episode, with up to four corrective requests
(five total requests) if a well-formed allocation violates a configured
capacity constraint. If all five responses remain capacity-invalid, the
runner applies a deterministic maximum-cardinality repair that only removes
assignments. It saves the raw invalid allocations, repaired matrix, and
removed cells so the hybrid result is auditable; repaired episodes are marked
in the metrics as Qwen plus constraint repair. It does not retry timed-out
local inference or malformed responses.

```powershell
.\.venv\Scripts\python.exe run_llm.py --provider ollama --episodes 1 --runs 1
```

If the one-episode run returns a valid allocation, check its response time and
metrics before increasing the episode count. The paper-scale workload has 800
episodes and normally makes one local request per episode. Invalid allocations
can require up to five requests, so the upper bound is 4,000 requests:

```powershell
.\.venv\Scripts\python.exe run_llm.py --provider ollama --episodes 80 --runs 10 --fairness-weight 50
```

The runner writes `outputs\llm_episode_metrics.csv` after each successful
episode, so completed episode metrics remain available if a later episode
fails. On full completion it also writes aggregate run results to
`outputs\llm_metrics.csv` and per-request decision records under
`outputs\llm_decisions\seed_<seed>`. The API key is excluded from saved
configuration. Each run uses a deterministic initial user-position seed, but
model responses may still vary.

The original DeepSeek API route remains available only with
`--provider deepseek`, a `DEEPSEEK_API_KEY`, and `--confirm-api-calls`. It sends
requests to a paid external service and is not part of the no-cost workflow.

## Offline validation

The following checks do not call the API:

```powershell
.\.venv\Scripts\python.exe -m unittest test_llm_scheduling.py
```

The tests cover allocation shape and binary values, configured capacity
constraints, prompt limits, Ollama JSON schema and request bounds, corrective
requests, deterministic minimum-removal repair after five invalid responses,
fail-fast behavior on a local timeout, episode checkpoint persistence after a
later failure, protection against writing an API key to result files, and
local endpoint selection without an API key.

## Replication status across folders

- `DRL` completed the ten-seed experiment and its results are recorded in
  `..\DRL\README.md` and `..\DRL\outputs`. The fairness results do not match the
  paper's reported trend, and source-module/channel approximations remain;
  therefore it is not an exact reproduction.
- On 2026-12-04, a bounded Qwen3 4B local pilot completed one episode. The
  response took about 50.7 seconds and passed matrix shape, binary-value, and
  channel-capacity validation. The recorded mean rate was 0.2075 Mbps and Jain
  fairness was 0.9905. Raw output is in `outputs\llm_metrics.csv` and
  `outputs\llm_decisions\seed_42`; this is only one episode, not a statistically
  meaningful replication. The model differs from the paper's
  DeepSeek-V3.2-Exp.
- An earlier five-episode attempt stopped after three episodes. A later
  five-episode retry confirmed the fourth episode's allocation violated the
  per-user channel cap even after one correction; that partial run is retained
  in `outputs\llm_episode_metrics.csv` until the next run replaces it.
- On 2026-12-04, a subsequent five-episode Qwen3 4B run completed successfully.
  All five saved allocations passed shape, binary-value, and capacity checks.
  The aggregate mean rate was 0.5053 Mbps and Jain fairness was 0.9934; average
  episode duration was 19.1 seconds. These five episodes are a local smoke
  test, not a statistically meaningful paper replication.
- A five-episode hybrid smoke test completed with one allocation repaired
  after five invalid Qwen responses. The repair removed one assignment; the
  aggregate mean rate was 0.4458 Mbps and Jain fairness was 0.9921. This
  confirmed the fallback and its audit record before the full run.
- On 2026-12-04, the available runner completed 80 episodes for each of ten
  seeds (42–51). All 800 episode checkpoints and 800 saved allocations were
  verified; every final allocation met shape, binary-value, and capacity
  constraints. The run used 924 Qwen requests. Thirty-one episodes required
  deterministic capacity repair, removing 32 assignments in total. Across-run
  mean rate was **1.707 ± 0.221 Mbps**, Jain fairness was **0.974 ± 0.024**
  (mean ± sample standard deviation across ten runs), and mean episode
  duration was 28.35 seconds. The detailed data are in
  `outputs\llm_metrics.csv` and `outputs\llm_episode_metrics.csv`; raw attempts
  and repairs are recorded in the per-episode decision JSON files.
- The paper describes its DeepSeek/DRLLM average bitrate as about 2 Mbps.
  This run's 1.707 Mbps is not a controlled comparison: it uses Qwen3 4B,
  applies deterministic repairs to 3.9% of episodes, lacks the paper's missing
  modules, and does not model SCMA SIC in this scheduler. Report these as
  results of a Qwen-plus-repair variant, not as confirmation of the paper's
  numerical findings.
