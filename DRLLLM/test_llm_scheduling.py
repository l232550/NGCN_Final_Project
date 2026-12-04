import csv
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import requests

from LLM_scheduling import WirelessResourceScheduler
from run_llm import parse_args, run_experiment


class FakeResponse:
    status_code = 200
    headers = {}
    valid_content = (
        '{"channel_allocation":'
        '[[1,1,1,0,0,0],[0,0,0,1,1,1],'
        '[1,1,0,0,0,0],[0,0,1,1,0,0]]}'
    )

    def __init__(self, content=None):
        self.content = content or self.valid_content
        self.text = json.dumps({"message": {"content": self.content}})

    def json(self):
        return {"message": {"content": self.content}}

    def raise_for_status(self):
        return None


class AllocationValidationTests(unittest.TestCase):
    def setUp(self):
        self.scheduler = WirelessResourceScheduler(
            num_users=6,
            num_channels=4,
            max_user_channels=2,
            max_channel_users=3,
        )

    def test_accepts_allocation_with_configured_shape_and_limits(self):
        decision = {
            "channel_allocation": [
                [1, 1, 1, 0, 0, 0],
                [0, 0, 0, 1, 1, 1],
                [1, 1, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0],
            ]
        }

        self.assertEqual(self.scheduler.validate_allocation(decision), (True, "验证通过"))

    def test_rejects_non_binary_values_and_wrong_shape(self):
        non_binary = {
            "channel_allocation": np.full((4, 6), 0.5).tolist()
        }
        wrong_shape = {"channel_allocation": [[0] * 6 for _ in range(3)]}

        self.assertFalse(self.scheduler.validate_allocation(non_binary)[0])
        self.assertFalse(self.scheduler.validate_allocation(wrong_shape)[0])

    def test_prompt_uses_configured_allocation_limits(self):
        prompt = self.scheduler.build_llm_prompt(
            [1.0] * 6, [0.0] * 6, [1.0] * 6
        )

        self.assertIn("每列中1的数量最多为 2", prompt)
        self.assertIn("任何用户都不能获得 3 个或更多信道", prompt)
        self.assertIn("每行中1的数量最多为 3", prompt)
        self.assertNotIn("每行最多有4个1", prompt)

    def test_api_key_is_not_written_to_result_file(self):
        self.scheduler.config["api_key"] = "test-secret"
        with tempfile.TemporaryDirectory() as temp_dir:
            self.scheduler.config["data_dir"] = temp_dir
            path = self.scheduler.save_simulation_result(
                [1.0] * 6,
                {"channel_allocation": [[0] * 6 for _ in range(4)]},
                {"actual_throughput": 0.0},
            )

            saved = Path(path).read_text(encoding="utf-8")
            self.assertNotIn("test-secret", saved)
            self.assertNotIn('"api_key"', json.loads(saved)["config"])

    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""})
    @patch("LLM_scheduling.requests.post")
    def test_api_call_requires_environment_key_before_network(self, post):
        self.scheduler.config["provider"] = "deepseek"
        self.scheduler.config["api_key"] = ""
        with self.assertRaisesRegex(RuntimeError, "DEEPSEEK_API_KEY"):
            self.scheduler.call_llm_api("offline test")
        post.assert_not_called()

    @patch("builtins.print")
    @patch("LLM_scheduling.requests.post", return_value=FakeResponse())
    def test_ollama_uses_local_json_endpoint_without_api_key(
        self, post, print_output
    ):
        scheduler = WirelessResourceScheduler(
            num_users=6,
            num_channels=4,
            max_user_channels=2,
            max_channel_users=3,
            provider="ollama",
        )

        decision = scheduler.call_llm_api("offline test")

        self.assertTrue(scheduler.validate_allocation(decision)[0])
        args, kwargs = post.call_args
        self.assertEqual(args[0], "http://127.0.0.1:11434/api/chat")
        self.assertNotIn("Authorization", kwargs["headers"])
        self.assertEqual(kwargs["json"]["model"], "qwen3:4b")
        schema = kwargs["json"]["format"]["properties"]["channel_allocation"]
        self.assertEqual(schema["minItems"], 4)
        self.assertEqual(schema["maxItems"], 4)
        self.assertEqual(schema["items"]["minItems"], 6)
        self.assertEqual(schema["items"]["maxItems"], 6)
        self.assertFalse(kwargs["json"]["think"])
        self.assertEqual(kwargs["json"]["options"]["num_predict"], 160)
        self.assertEqual(kwargs["timeout"], 90)

    def test_ollama_timeout_is_not_retried(self):
        scheduler = WirelessResourceScheduler(
            num_users=6,
            num_channels=4,
            provider="ollama",
        )

        with patch("builtins.print"), patch(
            "LLM_scheduling.requests.post",
            side_effect=requests.exceptions.Timeout("timed out"),
        ) as post, patch("LLM_scheduling.time.sleep") as sleep:
            with self.assertRaises(requests.exceptions.Timeout):
                scheduler.call_llm_api("offline test")

        post.assert_called_once()
        sleep.assert_not_called()

    def test_ollama_requests_one_correction_for_invalid_capacity(self):
        scheduler = WirelessResourceScheduler(
            num_users=6,
            num_channels=4,
            max_user_channels=2,
            max_channel_users=3,
            provider="ollama",
        )
        invalid_content = json.dumps(
            {
                "channel_allocation": [
                    [1, 0, 0, 0, 0, 0],
                    [1, 1, 0, 0, 0, 0],
                    [1, 0, 1, 0, 0, 0],
                    [0, 0, 0, 1, 1, 1],
                ]
            }
        )

        with patch("builtins.print"), patch(
            "LLM_scheduling.requests.post",
            side_effect=[FakeResponse(invalid_content), FakeResponse()],
        ) as post:
            decision = scheduler.call_llm_api("allocation prompt")

        self.assertTrue(scheduler.validate_allocation(decision)[0])
        self.assertEqual(post.call_count, 2)
        correction_messages = post.call_args_list[1].kwargs["json"]["messages"]
        self.assertIn("user column 0 (user 1) has 3 assignments", correction_messages[-1]["content"])
        self.assertIn("maximum 2", correction_messages[-1]["content"])
        self.assertEqual(correction_messages[-2]["content"], invalid_content)
        self.assertEqual(scheduler.last_request_attempts, 2)

    def test_ollama_repairs_capacity_after_five_invalid_responses(self):
        scheduler = WirelessResourceScheduler(
            num_users=6,
            num_channels=4,
            max_user_channels=2,
            max_channel_users=3,
            provider="ollama",
        )
        invalid_content = json.dumps(
            {
                "channel_allocation": [
                    [1, 0, 0, 0, 0, 0],
                    [1, 1, 0, 0, 0, 0],
                    [1, 0, 1, 0, 0, 0],
                    [0, 0, 0, 1, 1, 1],
                ]
            }
        )

        with patch("builtins.print"), patch(
            "LLM_scheduling.requests.post",
            side_effect=[FakeResponse(invalid_content) for _ in range(5)],
        ) as post:
            decision = scheduler.call_llm_api("allocation prompt")

        self.assertEqual(post.call_count, 5)
        self.assertTrue(scheduler.validate_allocation(decision)[0])
        repair = decision["allocation_repair"]
        self.assertEqual(len(repair["raw_attempts"]), 5)
        self.assertEqual(
            repair["repaired_allocation"], decision["channel_allocation"]
        )
        self.assertEqual(len(repair["removed_assignments"]), 1)
        self.assertEqual(scheduler.last_request_attempts, 5)

    def test_capacity_repair_rejects_wrong_shape(self):
        scheduler = WirelessResourceScheduler(
            num_users=6,
            num_channels=4,
            max_user_channels=2,
            max_channel_users=3,
            provider="ollama",
        )

        with self.assertRaisesRegex(ValueError, "correctly shaped binary"):
            scheduler._repair_capacity_violations([[1] * 6 for _ in range(3)])

    def test_capacity_repair_finds_maximum_cardinality_subset(self):
        scheduler = WirelessResourceScheduler(
            num_users=2,
            num_channels=2,
            max_user_channels=1,
            max_channel_users=1,
            provider="ollama",
        )

        repaired, removed = scheduler._repair_capacity_violations(
            [[1, 1], [1, 0]]
        )

        self.assertEqual(repaired, [[0, 1], [1, 0]])
        self.assertEqual(len(removed), 1)
        self.assertEqual(sum(sum(row) for row in repaired), 2)

    def test_experiment_checkpoints_completed_episodes_before_failure(self):
        class FakeMaze:
            r_init = [0] * 6
            r_direction_init = [0] * 6

            def withdraw(self):
                pass

            def In_bitrate_cal(self, position):
                return [1.0] * 6

            def Dis_update(self, position, direction):
                return position, direction

            def destroy(self):
                pass

        performance = {
            "user_rates": [0.2] * 6,
            "actual_throughput": 1.2,
            "actual_fairness": 1.0,
            "llm_requests": 1,
            "allocation_repaired": False,
            "repair_removed_assignments": 0,
        }
        args = SimpleNamespace(
            episodes=2,
            runs=1,
            seed=42,
            fairness_weight=50,
            provider="ollama",
            model=None,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("run_llm.OUTPUT_DIR", Path(temp_dir)), patch(
                "run_llm.Maze", return_value=FakeMaze()
            ), patch("run_llm.WirelessResourceScheduler") as scheduler_class, patch(
                "builtins.print"
            ):
                scheduler = scheduler_class.return_value
                scheduler.config = {}
                scheduler.run_simulation.side_effect = [
                    performance,
                    RuntimeError("episode failed"),
                ]

                with self.assertRaisesRegex(RuntimeError, "episode failed"):
                    run_experiment(args)

            checkpoint = Path(temp_dir) / "llm_episode_metrics.csv"
            with checkpoint.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["episode"], "1")
        self.assertEqual(rows[0]["allocation_repaired"], "False")

    def test_runner_defaults_to_local_ollama_without_api_opt_in(self):
        args = parse_args(["--episodes", "1", "--runs", "1"])

        self.assertEqual(args.provider, "ollama")
        self.assertFalse(args.confirm_api_calls)


if __name__ == "__main__":
    unittest.main()
