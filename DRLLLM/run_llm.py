import argparse
import csv
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

from LLM_scheduling import WirelessResourceScheduler
from maze_env import Maze


NUM_USERS = 6
NUM_CHANNELS = 4
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the available SCMA scheduler with local Ollama or DeepSeek."
    )
    parser.add_argument(
        "--provider",
        choices=("ollama", "deepseek"),
        default="ollama",
        help="Use local Ollama by default; DeepSeek requires explicit API opt-in.",
    )
    parser.add_argument(
        "--model",
        help="Model name (default: qwen3:4b for Ollama, deepseek-reasoner for DeepSeek).",
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fairness-weight", type=float, default=50)
    parser.add_argument(
        "--confirm-api-calls",
        action="store_true",
        help="Allow simulation data to be sent to DeepSeek.",
    )
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.fairness_weight <= 0:
        parser.error("--fairness-weight must be positive")
    if args.provider == "deepseek":
        if not args.confirm_api_calls:
            parser.error(
                "DeepSeek makes external API calls and may incur charges. "
                "Review the cost and re-run with --confirm-api-calls to opt in."
            )
        if not os.environ.get("DEEPSEEK_API_KEY"):
            parser.error("Set the DEEPSEEK_API_KEY environment variable first")
    return args


def run_experiment(args):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    episode_results = []
    episode_output_path = OUTPUT_DIR / "llm_episode_metrics.csv"
    episode_columns = [
        "run",
        "seed",
        "episode",
        "total_episodes",
        "fairness_weight",
        "mean_rate_mbps",
        "throughput_mbps",
        "jain_fairness",
        "episode_duration_seconds",
        "llm_requests",
        "allocation_repaired",
        "repair_removed_assignments",
        *(f"ue_{index + 1}_rate_mbps" for index in range(NUM_USERS)),
    ]
    with episode_output_path.open("w", newline="", encoding="utf-8") as output_file:
        csv.DictWriter(output_file, fieldnames=episode_columns).writeheader()

    for run_index in range(args.runs):
        seed = args.seed + run_index
        random.seed(seed)
        np.random.seed(seed)
        environment = Maze()
        environment.withdraw()
        try:
            scheduler = WirelessResourceScheduler(
                para=args.fairness_weight,
                num_users=NUM_USERS,
                num_channels=NUM_CHANNELS,
                max_user_channels=2,
                max_channel_users=3,
                provider=args.provider,
                model=args.model,
            )
            scheduler.config["data_dir"] = str(
                OUTPUT_DIR / "llm_decisions" / f"seed_{seed}"
            )
            scheduler.initialize_system(seed=seed)

            position = environment.r_init
            direction = environment.r_direction_init
            average_rates = [0.0001] * NUM_USERS
            user_rates_by_episode = []
            total_llm_requests = 0
            repaired_episodes = 0
            removed_assignments = 0

            for episode in range(args.episodes):
                instantaneous_rates = environment.In_bitrate_cal(position)
                episode_start_time = time.perf_counter()
                performance = scheduler.run_simulation(
                    episode + 1,
                    args.episodes,
                    instantaneous_rates,
                    average_rates,
                    args.fairness_weight,
                    verbose=True,
                )
                average_rates = list(performance["user_rates"])
                user_rates_by_episode.append(average_rates.copy())
                episode_row = {
                    "run": run_index + 1,
                    "seed": seed,
                    "episode": episode + 1,
                    "total_episodes": args.episodes,
                    "fairness_weight": args.fairness_weight,
                    "mean_rate_mbps": float(np.mean(average_rates)),
                    "throughput_mbps": float(performance["actual_throughput"]),
                    "jain_fairness": float(performance["actual_fairness"]),
                    "episode_duration_seconds": (
                        time.perf_counter() - episode_start_time
                    ),
                    "llm_requests": performance["llm_requests"],
                    "allocation_repaired": performance["allocation_repaired"],
                    "repair_removed_assignments": (
                        performance["repair_removed_assignments"]
                    ),
                }
                total_llm_requests += performance["llm_requests"]
                repaired_episodes += int(performance["allocation_repaired"])
                removed_assignments += performance["repair_removed_assignments"]
                episode_row.update(
                    {
                        f"ue_{index + 1}_rate_mbps": float(rate)
                        for index, rate in enumerate(average_rates)
                    }
                )
                episode_results.append(episode_row)
                with episode_output_path.open(
                    "w", newline="", encoding="utf-8"
                ) as output_file:
                    writer = csv.DictWriter(
                        output_file, fieldnames=episode_columns
                    )
                    writer.writeheader()
                    writer.writerows(episode_results)

                position, direction = environment.Dis_update(position, direction)
                print(
                    f"Run {run_index + 1}/{args.runs}, "
                    f"episode {episode + 1}/{args.episodes}: "
                    f"rate={np.mean(average_rates):.4f} Mbps, "
                    f"Jain={performance['actual_fairness']:.4f}",
                    flush=True,
                )

            mean_user_rates = np.mean(user_rates_by_episode, axis=0)
            fairness = float(
                np.square(mean_user_rates.sum())
                / (NUM_USERS * np.square(mean_user_rates).sum())
            )
            row = {
                "run": run_index + 1,
                "seed": seed,
                "episodes": args.episodes,
                "fairness_weight": args.fairness_weight,
                "mean_rate_mbps": float(mean_user_rates.mean()),
                "jain_fairness": fairness,
                "llm_requests": total_llm_requests,
                "episodes_repaired": repaired_episodes,
                "assignments_removed": removed_assignments,
            }
            row.update(
                {
                    f"ue_{index + 1}_mean_rate_mbps": float(rate)
                    for index, rate in enumerate(mean_user_rates)
                }
            )
            results.append(row)
        finally:
            environment.destroy()

    output_path = OUTPUT_DIR / "llm_metrics.csv"
    columns = [
        "run",
        "seed",
        "episodes",
        "fairness_weight",
        "mean_rate_mbps",
        "jain_fairness",
        "llm_requests",
        "episodes_repaired",
        "assignments_removed",
        *(f"ue_{index + 1}_mean_rate_mbps" for index in range(NUM_USERS)),
    ]
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved LLM metrics: {output_path}", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace", line_buffering=True)
    run_experiment(parse_args())
