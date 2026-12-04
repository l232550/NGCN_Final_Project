import numpy as np
import json
import os
import requests
from datetime import datetime
import time
import re
from ast import literal_eval
import matplotlib.pyplot as plt  # 新增导入

Tc = 10
max_retries = 5
retry_delay = 5
ollama_timeout = 90
ollama_max_tokens = 160


class InvalidAllocationError(ValueError):
    pass


class WirelessResourceScheduler:
    def __init__(
        self,
        para=1.0,
        num_users=18,
        num_channels=8,
        max_user_channels=2,
        max_channel_users=3,
        provider='deepseek',
        model=None,
    ):
        """无线资源调度器

        Args:
            para (float): 公平性权重系数 (默认: 1.0)
            num_users (int): 用户数量 (默认: 8)
            num_channels (int): 信道数量 (默认: 6)
            max_user_channels (int): 单用户最大信道数 (默认: 4)
            max_channel_users (int): 单信道最大用户数 (默认: 2)
        """
        if provider not in ('deepseek', 'ollama'):
            raise ValueError(f"Unsupported LLM provider: {provider}")

        self.config = {
            'num_users': num_users,
            'num_channels': num_channels,
            'para': para,
            'max_user_channels': max_user_channels,
            'max_channel_users': max_channel_users,
            'api_key': os.environ.get('DEEPSEEK_API_KEY', ''),
            'provider': provider,
            'model': model or (
                'qwen3:4b' if provider == 'ollama' else 'deepseek-reasoner'
            ),
            'data_dir': 'training_data',
            'request_interval': 1.0
        }
        self.response_times = []  # 新增：存储每轮响应时间
        self.last_request_attempts = 0
        self._reset_statistics()

    def _reset_statistics(self):
        """重置性能统计"""
        self.statistics = {
            'total_runs': 0,
            'valid': 1,
            'inValid_runs': 0,
            'throughput_history': [],
            'fairness_history': [],
            'gain_history': [],
            'best_gain': 0,
            'best_allocation': None,
            'response_times': []  # 新增：在statistics中也存储一份
        }

    def initialize_system(self, seed=42):
        """初始化系统环境"""
        os.makedirs(self.config['data_dir'], exist_ok=True)
        np.random.seed(seed)
        print(f"系统初始化完成 | 用户: {self.config['num_users']} | 信道: {self.config['num_channels']}")
        print(
            f"公平性权重(para): {self.config['para']} | 用户最大信道: {self.config['max_user_channels']} | 信道最大用户: {self.config['max_channel_users']}")

    def cal_reward(self, action, In_bitrate, bitrate, para):
        bitrate_new = [0.0001] * self.config['num_users']
        reward_1 = [0] * self.config['num_users']
        for i in range(self.config['num_users']):

            if i == action:
                bitrate_new[i] = bitrate[i] + In_bitrate[i] / Tc;
            else:
                bitrate_new[i] = bitrate[i]

            reward_1[i] = bitrate_new[i] - bitrate[i]

        reward_fair_x = sum(bitrate) ** 2 / (len(bitrate) * sum([x ** 2 for x in bitrate]))
        reward_fair_y = sum(bitrate_new) ** 2 / (len(bitrate_new) * sum([x ** 2 for x in bitrate_new]))

        reward_2 = [(reward_fair_y - reward_fair_x) for x in reward_1]

        for i in range(self.config['num_users']):
            if i == action:
                reward_2[i] = reward_fair_y - reward_fair_x;
            else:
                reward_2[i] = 0;

        reward = [x + para * y for x, y in zip(reward_1, reward_2)]
        return reward[action]

    def build_llm_prompt(self, channel_params, bitrate, gains):
        """构建LLM提示词"""
        return f"""请为 {self.config['num_users']} 个用户分配 {self.config['num_channels']} 个信道，尽可能最大化分配增益。

输出矩阵 channel_allocation 的行代表信道，列代表用户。矩阵必须恰好有 {self.config['num_channels']} 行、每行恰好有 {self.config['num_users']} 列。

必须同时满足以下限制：
- 每一列代表一个用户；每列中1的数量最多为 {self.config['max_user_channels']}。任何用户都不能获得 {self.config['max_user_channels'] + 1} 个或更多信道。
- 每一行代表一个信道；每行中1的数量最多为 {self.config['max_channel_users']}。
- 每个矩阵元素必须是整数0或1。

各列对应用户0到用户{self.config['num_users'] - 1}，每个用户的分配增益依次为：{gains}。将用户i分配到一个信道时，该用户的增益计入总增益。

输出之前，请分别检查全部 {self.config['num_users']} 列的总和都不超过 {self.config['max_user_channels']}，并检查全部 {self.config['num_channels']} 行的总和都不超过 {self.config['max_channel_users']}。

只输出符合接口所要求的JSON对象，不要输出解释或推理。"""

    def build_allocation_schema(self):
        return {
            "type": "object",
            "properties": {
                "channel_allocation": {
                    "type": "array",
                    "minItems": self.config["num_channels"],
                    "maxItems": self.config["num_channels"],
                    "items": {
                        "type": "array",
                        "minItems": self.config["num_users"],
                        "maxItems": self.config["num_users"],
                        "items": {"type": "integer", "enum": [0, 1]},
                    },
                }
            },
            "required": ["channel_allocation"],
            "additionalProperties": False,
        }




    def safe_eval_math_expression(self, expr):
        # 移除所有空白字符
        expr = re.sub(r'\s+', '', expr)

        # 检查是否只包含数字、小数点、+、-、*、/
        if not re.fullmatch(r'^[\d.*+\-/]+$', expr):
            raise ValueError("Invalid math expression")

        # 使用正则表达式提取所有数字和运算符
        tokens = re.findall(r'(\d+\.?\d*|[*+\-/])', expr)

        # 先计算乘除法
        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token in ('*', '/'):
                a = float(tokens[i - 1])
                op = token
                b = float(tokens[i + 1])

                if op == '*':
                    res = a * b
                elif op == '/':
                    res = a / b

                # 替换计算后的结果
                tokens[i - 1:i + 2] = [str(res)]
                i -= 1  # 回退一步，因为列表长度变了
            i += 1

        # 再计算加减法
        result = float(tokens[0])
        i = 1
        while i < len(tokens):
            op = tokens[i]
            b = float(tokens[i + 1])

            if op == '+':
                result += b
            elif op == '-':
                result -= b

            i += 2

        return round(result, 4)

    def evaluate_with_numexpr(self, data_str):
        def replace_math(match):
            expr = match.group(1)
            try:
                return str(self.safe_eval_math_expression(expr))
            except:
                return expr

        return re.sub(r'([\d.*+\-\s]+[*+\-\s][\d.*+\-\s]+)', replace_math, data_str)

    def call_llm_api(self, prompt):
        provider = self.config['provider']
        if provider == 'deepseek' and not self.config['api_key']:
            raise RuntimeError(
                "Set the DEEPSEEK_API_KEY environment variable before making API calls"
            )

        if provider == 'ollama':
            url = "http://127.0.0.1:11434/api/chat"
            headers = {"Content-Type": "application/json"}
            request_body = {
                "model": self.config['model'],
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "format": self.build_allocation_schema(),
                "think": False,
                "options": {
                    "temperature": 0,
                    "num_predict": ollama_max_tokens,
                },
            }
        else:
            url = "https://api.deepseek.com/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.config['api_key']}",
                "Content-Type": "application/json"
            }
            request_body = {
                "model": self.config['model'],
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "temperature": 0,
                "max_tokens": 3000,
                "enable_thinking": True,
            }

        request_attempts = 5 if provider == 'ollama' else max_retries
        request_timeout = ollama_timeout if provider == 'ollama' else 300
        start_time = time.time()  # 记录API调用开始时间
        invalid_attempts = []

        for attempt in range(request_attempts):
            try:
                self.last_request_attempts = attempt + 1
                print(
                    f"LLM request: {provider}/{self.config['model']} "
                    f"(attempt {attempt + 1}/{request_attempts})",
                    flush=True,
                )
                response = requests.post(
                    url,
                    headers=headers,
                    json=request_body,
                    timeout=request_timeout
                )

                print(f"LLM HTTP status: {response.status_code}", flush=True)

                # 1. 首先检查是否为空响应
                if not response.text or not response.text.strip():
                    print(f"❌ 空响应 (尝试 {attempt + 1}/{request_attempts})")
                    print(f"状态码: {response.status_code}, 响应长度: {len(response.text)}")

                    if provider == 'ollama' or attempt == request_attempts - 1:
                        raise ValueError("API返回空响应，所有重试均失败")

                    time.sleep(retry_delay)
                    continue  # 跳过本次循环，直接重试

                try:
                    response.raise_for_status()
                except requests.exceptions.HTTPError as http_err:
                    print(f"HTTP 错误发生: {http_err}")
                    print(f"尝试 {attempt + 1} 失败: {http_err}")
                    if provider == 'ollama' or attempt == request_attempts - 1:
                        raise  # 如果所有重试都失败，抛出异常
                    time.sleep(retry_delay)
                    continue

                except requests.exceptions.RequestException as req_err:
                    # 这里可以捕获其他类型的请求异常，如连接错误、超时等
                    print(f"请求异常: {req_err}")
                    print(f"尝试 {attempt + 1} 失败: {req_err}")
                    if provider == 'ollama' or attempt == request_attempts - 1:
                        raise  # 如果所有重试都失败，抛出异常
                    time.sleep(retry_delay)
                    continue

                else:
                    # 如果请求成功，这里会执行
                    print("请求成功!")

                    # 2. 再次验证响应内容不为空
                    if not response.text.strip():
                        print(f"⚠️ 请求成功但响应内容为空 (尝试 {attempt + 1}/{request_attempts})")
                        if provider == 'ollama' or attempt == request_attempts - 1:
                            raise ValueError("请求成功但响应内容为空")
                        time.sleep(retry_delay)
                        continue

                    try:
                        # 3. 解析JSON前验证格式
                        response_data = response.json()

                        if provider == 'ollama':
                            message = response_data.get('message')
                            if not isinstance(message, dict) or 'content' not in message:
                                print(f"⚠️ 响应缺少message/content字段 (尝试 {attempt + 1}/{request_attempts})")
                                if provider == 'ollama' or attempt == request_attempts - 1:
                                    raise ValueError("响应缺少message/content字段")
                                time.sleep(retry_delay)
                                continue
                            content = message['content']
                        else:
                            if 'choices' not in response_data or not response_data['choices']:
                                print(f"⚠️ 响应缺少choices字段 (尝试 {attempt + 1}/{request_attempts})")
                                if provider == 'ollama' or attempt == request_attempts - 1:
                                    raise ValueError("响应缺少choices字段")
                                time.sleep(retry_delay)
                                continue

                            message = response_data['choices'][0].get('message')
                            if not isinstance(message, dict) or 'content' not in message:
                                print(f"⚠️ 响应缺少message/content字段 (尝试 {attempt + 1}/{request_attempts})")
                                if provider == 'ollama' or attempt == request_attempts - 1:
                                    raise ValueError("响应缺少message/content字段")
                                time.sleep(retry_delay)
                                continue
                            content = message['content']

                        # 5. 检查content是否为空
                        if not content or not content.strip():
                            print(f"⚠️ content字段为空 (尝试 {attempt + 1}/{request_attempts})")
                            if provider == 'ollama' or attempt == request_attempts - 1:
                                raise ValueError("content字段为空")
                            time.sleep(retry_delay)
                            continue

                        # 预处理内容 - 计算所有数学表达式
                        content1 = self.evaluate_with_numexpr(content)

                        # 6. 检查预处理后的内容
                        if not content1 or not content1.strip():
                            print(f"⚠️ 预处理后内容为空 (尝试 {attempt + 1}/{request_attempts})")
                            if provider == 'ollama' or attempt == request_attempts - 1:
                                raise ValueError("预处理后内容为空")
                            time.sleep(retry_delay)
                            continue

                        # 提取JSON内容
                        start_idx = content1.find('{')
                        end_idx = content1.rfind('}') + 1

                        # 7. 检查是否找到有效的JSON
                        if start_idx == -1 or end_idx == 0 or start_idx >= end_idx:
                            print(f"⚠️ 未找到有效的JSON内容 (尝试 {attempt + 1}/{request_attempts})")
                            if provider == 'ollama' or attempt == request_attempts - 1:
                                raise ValueError("未找到有效的JSON内容")
                            time.sleep(retry_delay)
                            continue

                        # 8. 验证JSON格式
                        try:
                            decision = json.loads(content1[start_idx:end_idx])
                        except json.JSONDecodeError as e:
                            print(f"⚠️ JSON解析失败 (尝试 {attempt + 1}/{request_attempts}): {e}")
                            if provider == 'ollama' or attempt == request_attempts - 1:
                                raise ValueError(f"JSON解析失败: {e}")
                            time.sleep(retry_delay)
                            continue

                        is_valid, valid_msg = self.validate_allocation(decision)
                        if not is_valid:
                            self.statistics['inValid_runs'] += 1
                            self.statistics['valid'] = 0
                            print(f"⚠️ 无效分配: {valid_msg}")
                            raw_allocation = (
                                decision.get('channel_allocation')
                                if isinstance(decision, dict)
                                else None
                            )
                            invalid_attempts.append(
                                {
                                    "attempt": attempt + 1,
                                    "validation_error": valid_msg,
                                    "allocation": raw_allocation,
                                }
                            )
                            if (
                                provider == 'ollama'
                                and attempt < request_attempts - 1
                            ):
                                correction_details = []
                                allocation_matrix = raw_allocation
                                if (
                                    isinstance(allocation_matrix, list)
                                    and len(allocation_matrix) == self.config['num_channels']
                                    and all(
                                        isinstance(row, list)
                                        and len(row) == self.config['num_users']
                                        for row in allocation_matrix
                                    )
                                    and all(
                                        isinstance(value, (int, float))
                                        and value in (0, 1)
                                        for row in allocation_matrix
                                        for value in row
                                    )
                                ):
                                    user_counts = [
                                        sum(row[user] for row in allocation_matrix)
                                        for user in range(self.config['num_users'])
                                    ]
                                    channel_counts = [
                                        sum(row) for row in allocation_matrix
                                    ]
                                    correction_details.extend(
                                        f"user column {user} (user {user + 1}) has "
                                        f"{user_counts[user]} assignments "
                                        f"(maximum {self.config['max_user_channels']})"
                                        for user in range(self.config['num_users'])
                                        if user_counts[user]
                                        > self.config['max_user_channels']
                                    )
                                    correction_details.extend(
                                        f"channel row {channel} has "
                                        f"{channel_counts[channel]} assignments "
                                        f"(maximum {self.config['max_channel_users']})"
                                        for channel in range(self.config['num_channels'])
                                        if channel_counts[channel]
                                        > self.config['max_channel_users']
                                    )
                                correction_detail = (
                                    " Specifically: "
                                    + "; ".join(correction_details)
                                    + "."
                                    if correction_details
                                    else ""
                                )
                                request_body["messages"].extend(
                                    [
                                        {"role": "assistant", "content": content},
                                        {
                                            "role": "user",
                                            "content": (
                                                f"Validation failed: {valid_msg}."
                                                f"{correction_detail} Do not repeat the rejected "
                                                "matrix. Change the minimum number of entries "
                                                "needed to satisfy every listed limit, keep the "
                                                "required matrix shape and binary values, and "
                                                "output the complete corrected channel_allocation "
                                                "JSON object only."
                                            ),
                                        },
                                    ]
                                )
                                print(
                                    "Allocation invalid; requesting a correction.",
                                    flush=True,
                                )
                                continue
                            if attempt == request_attempts - 1:
                                if provider == 'ollama':
                                    try:
                                        repaired_matrix, removed_assignments = (
                                            self._repair_capacity_violations(
                                                raw_allocation
                                            )
                                        )
                                    except ValueError as repair_error:
                                        raise InvalidAllocationError(
                                            "Could not repair invalid allocation "
                                            f"after {request_attempts} requests: "
                                            f"{repair_error}"
                                        ) from repair_error

                                    decision = dict(decision)
                                    decision["channel_allocation"] = repaired_matrix
                                    decision["allocation_repair"] = {
                                        "applied": True,
                                        "method": (
                                            "maximum-cardinality feasible subset; "
                                            "only remove model assignments"
                                        ),
                                        "raw_attempts": invalid_attempts,
                                        "repaired_allocation": repaired_matrix,
                                        "removed_assignments": removed_assignments,
                                    }
                                    is_valid, repair_validation = (
                                        self.validate_allocation(decision)
                                    )
                                    if not is_valid:
                                        raise RuntimeError(
                                            "Capacity repair produced an invalid "
                                            f"allocation: {repair_validation}"
                                        )
                                    print(
                                        "Applied minimal deterministic capacity "
                                        f"repair; removed {len(removed_assignments)} "
                                        "assignments.",
                                        flush=True,
                                    )
                                    valid_msg = repair_validation
                                else:
                                    raise ValueError(f"无效分配: {valid_msg}")
                            else:
                                time.sleep(retry_delay)
                                continue

                        if is_valid:
                            self.statistics['valid'] = 1
                            end_time = time.time()  # 记录API调用结束时间
                            response_time = end_time - start_time
                            print(
                                f"LLM allocation accepted in {response_time:.2f}s.",
                                flush=True,
                            )
                            self.response_times.append(response_time)  # 保存响应时间
                            self.statistics['response_times'].append(response_time)  # 保存到统计中
                            return decision

                    except InvalidAllocationError:
                        raise
                    except (KeyError, IndexError, TypeError, ValueError) as parse_err:
                        print(f"⚠️ 响应解析错误 (尝试 {attempt + 1}/{request_attempts}): {parse_err}")
                        if provider == 'ollama' or attempt == request_attempts - 1:
                            raise ValueError(f"响应解析错误: {parse_err}")
                        time.sleep(retry_delay)
                        continue

            except requests.exceptions.RequestException as e:
                print(f"尝试 {attempt + 1} 失败: {e}")
                if provider == 'ollama' or attempt == request_attempts - 1:
                    raise  # 如果所有重试都失败，抛出异常
                time.sleep(retry_delay)

    def validate_allocation(self, allocation):
        """验证分配方案有效性"""
        if not allocation or 'channel_allocation' not in allocation:
            return False, "无效响应格式"

        try:
            alloc_matrix = np.array(allocation['channel_allocation'])

            # 检查维度
            if alloc_matrix.shape != (self.config['num_channels'], self.config['num_users']):
                return False, f"矩阵维度应为({self.config['num_channels']}×{self.config['num_users']})"
            if not np.all(np.isin(alloc_matrix, (0, 1))):
                return False, "分配矩阵元素只能是0或1"

            # 检查用户约束
            user_channels = np.sum(alloc_matrix, axis=0)
            if np.any(user_channels > self.config['max_user_channels']):
                bad_users = np.where(user_channels > self.config['max_user_channels'])[0]
                return False, f"用户{bad_users}超出最大信道数"

            # 检查信道约束
            channel_users = np.sum(alloc_matrix, axis=1)
            if np.any(channel_users > self.config['max_channel_users']):
                bad_channels = np.where(channel_users > self.config['max_channel_users'])[0]
                return False, f"信道{bad_channels}超出最大用户数"

            return True, "验证通过"
        except (TypeError, ValueError) as e:
            return False, f"验证错误: {str(e)}"

    def _repair_capacity_violations(self, allocation_matrix):
        """Keep a maximum-cardinality feasible subset of model assignments."""
        if (
            not isinstance(allocation_matrix, list)
            or len(allocation_matrix) != self.config['num_channels']
            or any(
                not isinstance(row, list)
                or len(row) != self.config['num_users']
                for row in allocation_matrix
            )
            or any(
                not isinstance(value, (int, float)) or value not in (0, 1)
                for row in allocation_matrix
                for value in row
            )
        ):
            raise ValueError(
                "Only correctly shaped binary allocations can be repaired"
            )

        matrix = [
            [int(value) for value in row]
            for row in allocation_matrix
        ]
        num_channels = self.config['num_channels']
        num_users = self.config['num_users']
        source = 0
        channel_start = 1
        user_start = channel_start + num_channels
        sink = user_start + num_users
        residual = [[0] * (sink + 1) for _ in range(sink + 1)]

        for channel in range(num_channels):
            residual[source][channel_start + channel] = (
                self.config['max_channel_users']
            )
            for user in range(num_users):
                if matrix[channel][user]:
                    residual[channel_start + channel][user_start + user] = 1

        for user in range(num_users):
            residual[user_start + user][sink] = self.config['max_user_channels']

        while True:
            parent = [-1] * (sink + 1)
            parent[source] = source
            queue = [source]
            queue_index = 0
            while queue_index < len(queue) and parent[sink] == -1:
                node = queue[queue_index]
                queue_index += 1
                for neighbor, capacity in enumerate(residual[node]):
                    if capacity > 0 and parent[neighbor] == -1:
                        parent[neighbor] = node
                        queue.append(neighbor)
                        if neighbor == sink:
                            break

            if parent[sink] == -1:
                break

            node = sink
            while node != source:
                previous = parent[node]
                residual[previous][node] -= 1
                residual[node][previous] += 1
                node = previous

        repaired_matrix = [
            [
                int(residual[user_start + user][channel_start + channel] > 0)
                if matrix[channel][user]
                else 0
                for user in range(num_users)
            ]
            for channel in range(num_channels)
        ]
        removed_assignments = [
            {
                "channel_index_0_based": channel,
                "user_index_0_based": user,
            }
            for channel in range(num_channels)
            for user in range(num_users)
            if matrix[channel][user] and not repaired_matrix[channel][user]
        ]
        return repaired_matrix, removed_assignments

    def calculate_performance(self, channel_params, allocation, bitrate, para):
        """计算实际性能指标"""
        gains = np.array(channel_params)
        alloc = np.array(allocation['channel_allocation'])

        # 计算用户速率
        user_rates = np.zeros(self.config['num_users'])
        for ch_idx in range(alloc.shape[0]):
            assigned_users = np.where(alloc[ch_idx] == 1)[0]
            if assigned_users.size > 0:
                user_rates[assigned_users] += gains[assigned_users]
        for ch_idx in range(self.config['num_users']):
            bitrate[ch_idx] = bitrate[ch_idx] * 0.9 + 0.1 * user_rates[ch_idx]

        throughput = sum(bitrate)
        fairness = sum(bitrate) ** 2 / (len(bitrate) * sum([x ** 2 for x in bitrate]))

        return {
            'actual_throughput': throughput,
            'actual_fairness': fairness,
            'system_gain': throughput + para * fairness,
            'user_rates': bitrate,
            'allocation_matrix': alloc.tolist()
        }

    def save_simulation_result(self, channel_params, decision, performance):
        """保存仿真结果"""
        config = {
            key: value
            for key, value in self.config.items()
            if key != 'api_key'
        }
        result = {
            'config': config,
            'channel_parameters': channel_params,
            'llm_decision': decision,
            'performance_metrics': performance,
            'timestamp': datetime.now().isoformat()
        }

        filename = f"{self.config['data_dir']}/sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, 'w') as f:
            json.dump(result, f, indent=2)
        return filename

    def run_simulation(self, iteration, num_iterations, In_bitRate, bitrate, para, verbose=True):
        """运行仿真循环"""
        iteration_start_time = time.time()  # 记录迭代开始时间

        self.statistics['valid'] = 1

        if verbose:
            print(f"\n=== 迭代 {iteration}/{num_iterations} ===")

        # 获取LLM决策
        gains = [0] * self.config['num_users']

        for i in range(self.config['num_users']):
            gains[i] = self.cal_reward(i, In_bitRate, bitrate, para)

        prompt = self.build_llm_prompt(In_bitRate, bitrate, gains)
        decision = self.call_llm_api(prompt)
        self.statistics['total_runs'] += 1

        if not decision:
            if verbose: print("⚠️ 获取决策失败")

        performance = self.calculate_performance(In_bitRate, decision, bitrate, para)
        repair_metadata = decision.get('allocation_repair', {})
        performance['llm_requests'] = self.last_request_attempts
        performance['allocation_repaired'] = bool(repair_metadata)
        performance['repair_removed_assignments'] = len(
            repair_metadata.get('removed_assignments', [])
        )

        self._update_statistics(performance, decision)

        # 保存结果
        saved_file = self.save_simulation_result(In_bitRate, decision, performance)

        iteration_end_time = time.time()  # 记录迭代结束时间
        iteration_time = iteration_end_time - iteration_start_time

        if verbose:
            print(f"✅ 结果已保存至 {saved_file}")
            print(f"系统增益: {performance['system_gain']:.2f} "
                  f"(吞吐量: {performance['actual_throughput']:.2f}, "
                  f"公平性: {performance['actual_fairness']:.2f})")
            print(f"用户速率: {performance['user_rates']}")
            print(f"⏱️ 本次迭代总耗时: {iteration_time:.2f}秒")

        time.sleep(self.config['request_interval'])

        self._print_summary(verbose)

        return performance

    def _update_statistics(self, performance, decision):
        """更新统计信息"""
        self.statistics['throughput_history'].append(performance['actual_throughput'])
        self.statistics['fairness_history'].append(performance['actual_fairness'])
        current_gain = performance['system_gain']
        self.statistics['gain_history'].append(current_gain)

        if current_gain > self.statistics['best_gain']:
            self.statistics['best_gain'] = current_gain
            self.statistics['best_allocation'] = {
                'decision': decision,
                'performance': performance
            }

    def _print_summary(self, verbose):
        """打印统计摘要"""
        if not verbose:
            return

        print("\n=== 仿真统计 ===")
        print(f"总运行: {self.statistics['total_runs']} | 有效: {self.statistics['valid']}")

        if self.statistics['valid'] > 0:
            print("\n平均性能:")
            print(
                f"• 系统增益: {np.mean(self.statistics['gain_history']):.2f} ± {np.std(self.statistics['gain_history']):.2f}"
            )
            print(
                f"• 吞吐量: {np.mean(self.statistics['throughput_history']):.2f} ± {np.std(self.statistics['throughput_history']):.2f}"
            )
            print(
                f"• 公平性: {np.mean(self.statistics['fairness_history']):.2f} ± {np.std(self.statistics['fairness_history']):.2f}"
            )
            print(f"\n最佳增益: {self.statistics['best_gain']:.2f}")



