import numpy as np
import json
import os
import requests
from datetime import datetime
import time
import os

import re
import numexpr
from ast import literal_eval
Tc = 10
max_retries = 5
retry_delay = 5


class WirelessResourceSchedulerold:
    def __init__(self, para=1.0, num_users=8, num_channels=6, max_user_channels=2, max_channel_users=3):
        """无线资源调度器

        Args:
            para (float): 公平性权重系数 (默认: 1.0)
            num_users (int): 用户数量 (默认: 8)
            num_channels (int): 信道数量 (默认: 6)
            max_user_channels (int): 单用户最大信道数 (默认: 4)
            max_channel_users (int): 单信道最大用户数 (默认: 2)
        """
        self.config = {
            'num_users': num_users,
            'num_channels': num_channels,
            'para': para,
            'max_user_channels': max_user_channels,
            'max_channel_users': max_channel_users,
            'api_key': 'XXXX',
            # 'api_key': 'XXXX',
            'data_dir': 'training_data',
            'request_interval': 1.0
        }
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
            'best_allocation': None
        }

    def initialize_system(self):
        """初始化系统环境"""
        os.makedirs(self.config['data_dir'], exist_ok=True)
        np.random.seed(42)
        print(f"系统初始化完成 | 用户: {self.config['num_users']} | 信道: {self.config['num_channels']}")
        print(
            f"公平性权重(para): {self.config['para']} | 用户最大信道: {self.config['max_user_channels']} | 信道最大用户: {self.config['max_channel_users']}")

    # def generate_wireless_environment(self, In_bitRate):
    #     """生成无线信道环境"""
    #     channel_gains = In_bitRate
    #
    #     return {
    #         'channel_gains': channel_gains,
    #         'num_users': self.config['num_users'],
    #         'num_channels': self.config['num_channels'],
    #         'timestamp': datetime.now().isoformat()
    #     }


    def cal_reward(self, action, In_bitrate, bitrate,para):
        bitrate_new = [0.0001] * self.config['num_users']
        reward_1 = [0] * self.config['num_users']
        for i in range(self.config['num_users']):

            if i == action:
                bitrate_new[i] = bitrate[i] + In_bitrate[i] / Tc;
            else:
                bitrate_new[i] = bitrate[i]
                # bitrate_new[i] = bitrate[i]

            reward_1[i] = bitrate_new[i] - bitrate[i]

        # reward_1 = In_bitrate
        reward_fair_x = sum(bitrate) ** 2 / (len(bitrate) * sum([x ** 2 for x in bitrate]))
        reward_fair_y = sum(bitrate_new) ** 2 / (len(bitrate_new) * sum([x ** 2 for x in bitrate_new]))

        reward_2 = [(reward_fair_y - reward_fair_x) for x in reward_1]

        for i in range(self.config['num_users']):
            if i == action:
                reward_2[i] = reward_fair_y - reward_fair_x;
            else:
                reward_2[i] = 0;
                # bitrate_new[i] = bitrate[i]

        reward = [ x + para * y for x, y in zip(reward_1, reward_2)]
        # reward = bitrate
        return reward[action]




    def build_llm_prompt(self, channel_params, bitrate,gains,para):
        """构建LLM提示词"""
        constraints = [
            f"1. 每个用户最多分配 {self.config['max_user_channels']} 个信道",
            f"2. 每个信道最多分配给 {self.config['max_channel_users']} 个用户(共享容量)",
            f"3. 每个用户分配增益 = 预估用户吞吐量 + {para} × 公平性(Jain指数)",
            f"4. 在分配规则1和2的限制下，通过分配信道资源使得所有用户分分配增益总和尽可能大"
        ]

        return f"""作为无线资源调度专家，请为 {self.config['num_users']} 个用户分配{self.config['num_channels']} 个信道。

        分配规则:
        {chr(10).join(constraints)}

        请输出严格JSON格式，包含字段:
            channel_allocation: 二维矩阵(信道×用户), channel_allocation(i,j) = 1表示信道i分配给用户j, 否则未分配
            estimated_throughput: 用户瞬时分配速率，estimated_throughput[j]表示依据信道分配情况，用户j的瞬时分配速率，其值为所有分配给用户j的信道的分配增益矩阵(用户) ins_rate总和
            EMA_throughput: 用户指数移动吞吐量, EMA_throughput[j]表示用户j的用户指数移动吞吐量，其值为根据当前平均速率矩阵avg_rate[j]和用户瞬时分配速率estimated_throughput[j]加权和的结果数值，平滑因子为0.9
            estimated_jains_fairness: 预估公平性(0-1),该值根据预估各用户指数移动吞吐量计算
            sum_throughput: 总吞吐量

        其中:

        信道分配增益矩阵(用户)ins_rate为:\n{np.array(channel_params).round(4)}，\n信道分配增益矩阵中第n个值表示各信道分配给用户n后，该用户获得的瞬时传输速率增益值。

        当前平均速率矩阵(用户)avg_rate为:\n{np.array(bitrate).round(4)},\n当前平均速率矩阵中第n个值表示用户n当前的平均速率值。

        示例输出:
        {{
            "channel_allocation": [[1,0],[0,1]],
            "estimated_throughput": [5.2, 5.3]（该返回数组中每个值为结果数值，不是计算公式）,
            "EMA_throughput": [6.2, 6.3]（该返回数组中每个值为结果数值，不是计算公式）,
            "estimated_jains_fairness": 0.9（该处返回值为结果数值，不是计算公式）,
            "sum_throughput": 5.6（该处返回值为结果数值，不是计算公式）
        }}
         只要返回 JSON格式的channel_allocation 结果就够了，不要其它任何推理内容"
    """



 

    def safe_eval_math_expression(self,expr):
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

    def evaluate_with_numexpr(self,data_str):
        def replace_math(match):
            expr = match.group(1)
            try:
                return str(self.safe_eval_math_expression(expr))
            except:
                return expr

        return re.sub(r'([\d.*+\-\s]+[*+\-\s][\d.*+\-\s]+)', replace_math, data_str)

    def call_llm_api(self, prompt):
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    "https://api.deepseek.com/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.config['api_key']}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": "deepseek-reasoner",
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "temperature": 0.7,
                        "max_tokens": 20000,
                        "top_p": 0.9,  # 限制采样范围
                        "n": 1,  # 单响应
                        "stop": None,  # 无停止词
                        "frequency_penalty": 0,  # 无重复惩罚
                        "presence_penalty": 0,  # 无主题惩罚

                    },
                    timeout=100
                )

                print(f"HTTP状态码: {response.status_code}")

                # 2. 检查响应头
                print(f"响应头: {response.headers}")

                # 3. 检查原始响应文本
                raw_text = response.text
                print(f"原始响应长度: {len(raw_text)}")
                print(f"原始响应内容: {repr(raw_text)}")  # repr显示转义字符


                # 1. 首先检查是否为空响应
                if not response.text or not response.text.strip():
                    print(f"❌ 空响应 (尝试 {attempt + 1}/{max_retries})")
                    print(f"状态码: {response.status_code}, 响应长度: {len(response.text)}")

                    if attempt == max_retries - 1:
                        raise ValueError("API返回空响应，所有重试均失败")

                    time.sleep(retry_delay)
                    continue  # 跳过本次循环，直接重试

                try:
                    response.raise_for_status()
                except requests.exceptions.HTTPError as http_err:
                    print(f"HTTP 错误发生: {http_err}")
                    print(f"尝试 {attempt + 1} 失败: {http_err}")
                    if attempt == max_retries - 1:
                        raise  # 如果所有重试都失败，抛出异常
                    time.sleep(retry_delay)
                    continue

                except requests.exceptions.RequestException as req_err:
                    # 这里可以捕获其他类型的请求异常，如连接错误、超时等
                    print(f"请求异常: {req_err}")
                    print(f"尝试 {attempt + 1} 失败: {req_err}")
                    if attempt == max_retries - 1:
                        raise  # 如果所有重试都失败，抛出异常
                    time.sleep(retry_delay)
                    continue

                else:
                    # 如果请求成功，这里会执行
                    print("请求成功!")

                    # 2. 再次验证响应内容不为空
                    if not response.text.strip():
                        print(f"⚠️ 请求成功但响应内容为空 (尝试 {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            raise ValueError("请求成功但响应内容为空")
                        time.sleep(retry_delay)
                        continue

                    try:
                        # 3. 解析JSON前验证格式
                        response_data = response.json()

                        # 4. 检查必要的字段是否存在
                        if 'choices' not in response_data or not response_data['choices']:
                            print(f"⚠️ 响应缺少choices字段 (尝试 {attempt + 1}/{max_retries})")
                            print(f"响应数据: {response_data}")
                            if attempt == max_retries - 1:
                                raise ValueError("响应缺少choices字段")
                            time.sleep(retry_delay)
                            continue

                        if 'message' not in response_data['choices'][0] or 'content' not in response_data['choices'][0][
                            'message']:
                            print(f"⚠️ 响应缺少message/content字段 (尝试 {attempt + 1}/{max_retries})")
                            print(f"响应数据: {response_data}")
                            if attempt == max_retries - 1:
                                raise ValueError("响应缺少message/content字段")
                            time.sleep(retry_delay)
                            continue

                        content = response_data['choices'][0]['message']['content']

                        # 5. 检查content是否为空
                        if not content or not content.strip():
                            print(f"⚠️ content字段为空 (尝试 {attempt + 1}/{max_retries})")
                            if attempt == max_retries - 1:
                                raise ValueError("content字段为空")
                            time.sleep(retry_delay)
                            continue

                        print("原始响应内容:")
                        print(content)

                        # 预处理内容 - 计算所有数学表达式
                        content1 = self.evaluate_with_numexpr(content)

                        # 6. 检查预处理后的内容
                        if not content1 or not content1.strip():
                            print(f"⚠️ 预处理后内容为空 (尝试 {attempt + 1}/{max_retries})")
                            if attempt == max_retries - 1:
                                raise ValueError("预处理后内容为空")
                            time.sleep(retry_delay)
                            continue

                        # 提取JSON内容
                        start_idx = content1.find('{')
                        end_idx = content1.rfind('}') + 1

                        # 7. 检查是否找到有效的JSON
                        if start_idx == -1 or end_idx == 0 or start_idx >= end_idx:
                            print(f"⚠️ 未找到有效的JSON内容 (尝试 {attempt + 1}/{max_retries})")
                            print(f"预处理内容: {content1}")
                            if attempt == max_retries - 1:
                                raise ValueError("未找到有效的JSON内容")
                            time.sleep(retry_delay)
                            continue

                        print("原始响应内容1:")
                        print(content1[start_idx:end_idx])

                        # 8. 验证JSON格式
                        try:
                            decision = json.loads(content1[start_idx:end_idx])
                        except json.JSONDecodeError as e:
                            print(f"⚠️ JSON解析失败 (尝试 {attempt + 1}/{max_retries}): {e}")
                            print(f"尝试解析的内容: {content1[start_idx:end_idx]}")
                            if attempt == max_retries - 1:
                                raise ValueError(f"JSON解析失败: {e}")
                            time.sleep(retry_delay)
                            continue

                        is_valid, valid_msg = self.validate_allocation(decision)
                        if not is_valid:
                            self.statistics['inValid_runs'] += 1
                            self.statistics['valid'] = 0
                            print(f"⚠️ 无效分配: {valid_msg}")
                            print(f"尝试 {attempt + 1} 失败")
                            if attempt == max_retries - 1:
                                raise ValueError(f"无效分配: {valid_msg}")
                            time.sleep(retry_delay)
                            continue

                        if is_valid:
                            return decision

                    except (KeyError, IndexError, TypeError, ValueError) as parse_err:
                        print(f"⚠️ 响应解析错误 (尝试 {attempt + 1}/{max_retries}): {parse_err}")
                        print(f"原始响应: {response.text[:500]}...")  # 只打印前500字符
                        if attempt == max_retries - 1:
                            raise ValueError(f"响应解析错误: {parse_err}")
                        time.sleep(retry_delay)
                        continue

            except requests.exceptions.RequestException as e:
                print(f"尝试 {attempt + 1} 失败: {e}")
                if attempt == max_retries - 1:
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
        except Exception as e:
            return False, f"验证错误: {str(e)}"

    def calculate_performance(self, channel_params, allocation,bitrate,para):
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
            bitrate[ch_idx] = bitrate[ch_idx]*0.9+0.1*user_rates[ch_idx]

        # # 计算指标
        # throughput = np.sum(user_rates)
        # sum_squared = np.sum(user_rates ** 2)
        # fairness = (throughput ** 2) / (self.config['num_users'] * sum_squared) if sum_squared > 0 else 0

        # 计算指标
        throughput = sum(bitrate)
        # sum_squared = np.sum(bitrate ** 2)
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
        result = {
            'config': self.config.copy(),
            'channel_parameters': channel_params,
            'llm_decision': decision,
            'performance_metrics': performance,
            'timestamp': datetime.now().isoformat()
        }

        filename = f"{self.config['data_dir']}/sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, 'w') as f:
            json.dump(result, f, indent=2)
        return filename



    def run_simulation(self, iteration, num_iterations, In_bitRate, bitrate, para,verbose=True):
        """运行仿真循环"""
        # self._reset_statistics()
        # self.initialize_system()

        self.statistics['valid'] = 1

        if verbose:
            print(f"\n=== 迭代 {iteration}/{num_iterations} ===")

        # 生成环境
        #env = self.generate_wireless_environment()

        # 获取LLM决策
        gains = [0] * self.config['num_users']

        for i in range(self.config['num_users']):
            gains[i] = self.cal_reward(i,In_bitRate, bitrate,para)

        prompt = self.build_llm_prompt(In_bitRate,bitrate,gains, para)
        print(prompt)
        decision = self.call_llm_api(prompt)
        self.statistics['total_runs'] += 1

        if not decision:
            if verbose: print("⚠️ 获取决策失败")

        # 验证决策
        # is_valid, valid_msg = self.validate_allocation(decision)
        # if not is_valid:
        #     self.statistics['inValid_runs'] += 1
        #     self.statistics['valid'] = 0
        #     if verbose: print(f"⚠️ 无效分配: {valid_msg}")

        # 计算性能
        performance = self.calculate_performance(In_bitRate, decision,bitrate,para)


        # 更新统计
        self._update_statistics(performance, decision)

        # 保存结果
        saved_file = self.save_simulation_result(In_bitRate, decision, performance)
        if verbose:
            print(f"✅ 结果已保存至 {saved_file}")
            print(f"系统增益: {performance['system_gain']:.2f} "
                  f"(吞吐量: {performance['actual_throughput']:.2f}, "
                  f"公平性: {performance['actual_fairness']:.2f})")
            print(f"用户速率: {performance['user_rates']}")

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
                f"• 系统增益: {np.mean(self.statistics['gain_history']):.2f} ± {np.std(self.statistics['gain_history']):.2f}")
            print(
                f"• 吞吐量: {np.mean(self.statistics['throughput_history']):.2f} ± {np.std(self.statistics['throughput_history']):.2f}")
            print(
                f"• 公平性: {np.mean(self.statistics['fairness_history']):.2f} ± {np.std(self.statistics['fairness_history']):.2f}")
            print(f"\n最佳增益: {self.statistics['best_gain']:.2f}")
