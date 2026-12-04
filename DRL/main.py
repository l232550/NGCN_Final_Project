import argparse
import csv
import random
from maze_env import Maze
from RL_brain import MADQN, jain_index
from RL_brain_SCMA import MADQN_SCMA
from RL_brain_all_allo import DQN
from PF_algorithm import PF_alg
from keras.utils import to_categorical
import videoRD
import matplotlib.pyplot as plt
import numpy as np
from MASR import MASR_SCMA
from pathlib import Path
import tensorflow as tf

Eposide = 2500
NumUE = 6
SEED = 42
RUN_INDEX = 1
reward_PF = []
reward_MASR_4_2 = []

reward_RL = []
reward_MARL = []
reward_MARL_scma_4_2 = []
reward_MARL_scma_2_1 = []
reward_MARL_scma_1_0 = []

result_fair_MARL = []
result_fair_MARL_scma_4_2 = []
result_fair_MARL_scma_2_1 = []
result_fair_MASR_4_2 = []
result_fair_PF = []

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def save_plot(filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_DIR / filename, format="pdf")
    plt.close()


CalEposide = 1500
timeRB = 0.001;
Tc = 10;

dv = 2;
df = 3;
# max_row = 4
# max_col = 2
# def plot_cost_PF(reward):
#
#     plt.figure()
#     plt.plot(np.arange(len(reward)), reward, "b-", label="PF_reward")
#     plt.title("Reward for PF")
#     plt.ylabel('Reward (Average Bitrate)')
#     plt.xlabel('training steps')
#     plt.legend()
#
#     plt.show()
#
# def plot_cost_RL(reward):
#
#
#     plt.figure()
#     plt.plot(np.arange(len(reward)), reward, "r--", label="RL_reward")
#     plt.title("Reward for RL")
#     plt.ylabel('Reward (Average Bitrate)')
#     plt.xlabel('training steps')
#     plt.legend()
#     plt.show()
para = [1, 10, 100]


def report_progress(algorithm, episode):
    interval = max(1, min(100, Eposide // 20))
    if (episode + 1) % interval == 0 or episode + 1 == Eposide:
        print(f"{algorithm}: episode {episode + 1}/{Eposide}", flush=True)


def add_result(results, parameter, algorithm, user_rates, fairness):
    row = {
        "run": RUN_INDEX,
        "seed": SEED,
        "episodes": Eposide,
        "evaluation_episodes": Eposide - CalEposide,
        "fairness_weight": parameter,
        "algorithm": algorithm,
        "mean_rate_mbps": float(np.mean(user_rates)),
        "jain_fairness": float(fairness),
    }
    row.update({
        f"ue_{index + 1}_mean_rate_mbps": float(rate)
        for index, rate in enumerate(user_rates)
    })
    results.append(row)


def save_results(results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "paper_metrics.csv"
    columns = [
        "run",
        "seed",
        "episodes",
        "evaluation_episodes",
        "fairness_weight",
        "algorithm",
        "mean_rate_mbps",
        "jain_fairness",
        *(f"ue_{index + 1}_mean_rate_mbps" for index in range(NumUE)),
    ]
    with path.open("w", newline="", encoding="utf-8") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved metrics: {path}", flush=True)


def summarize_results(results):
    metric_names = [
        "mean_rate_mbps",
        "jain_fairness",
        *(f"ue_{index + 1}_mean_rate_mbps" for index in range(NumUE)),
    ]
    grouped = {}
    for row in results:
        key = (row["fairness_weight"], row["algorithm"])
        grouped.setdefault(key, []).append(row)

    summaries = []
    for (parameter, algorithm), rows in sorted(grouped.items()):
        summary = {
            "fairness_weight": parameter,
            "algorithm": algorithm,
            "runs": len(rows),
        }
        for metric in metric_names:
            values = np.asarray([row[metric] for row in rows], dtype=float)
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(
                np.std(values, ddof=1) if len(values) > 1 else 0.0
            )
        summaries.append(summary)
    return summaries


def save_summary_results(summaries):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "paper_metrics_summary.csv"
    metric_names = [
        "mean_rate_mbps",
        "jain_fairness",
        *(f"ue_{index + 1}_mean_rate_mbps" for index in range(NumUE)),
    ]
    columns = [
        "fairness_weight",
        "algorithm",
        "runs",
        *(
            name
            for metric in metric_names
            for name in (f"{metric}_mean", f"{metric}_std")
        ),
    ]
    with path.open("w", newline="", encoding="utf-8") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Saved summary metrics: {path}", flush=True)


def plot_summary(summaries):
    algorithms = sorted({row["algorithm"] for row in summaries})
    for metric, title, ylabel, filename in (
        (
            "mean_rate_mbps",
            "Mean throughput by fairness weight",
            "Mean rate (Mbps)",
            "summary_mean_rate.pdf",
        ),
        (
            "jain_fairness",
            "Jain fairness by fairness weight",
            "Jain fairness",
            "summary_jain_fairness.pdf",
        ),
    ):
        plt.figure()
        for algorithm in algorithms:
            rows = sorted(
                (row for row in summaries if row["algorithm"] == algorithm),
                key=lambda row: row["fairness_weight"],
            )
            plt.errorbar(
                [row["fairness_weight"] for row in rows],
                [row[f"{metric}_mean"] for row in rows],
                yerr=[row[f"{metric}_std"] for row in rows],
                marker="o",
                capsize=3,
                label=algorithm,
            )
        plt.title(title)
        plt.xlabel("Fairness weight")
        plt.ylabel(ylabel)
        plt.legend()
        save_plot(filename)


def  plot_cost_1(para):
    plt.figure()
    plt.plot(np.arange(len(reward_PF)), reward_PF, "b-", label="PF")
    plt.plot(np.arange(len(reward_MARL)), reward_MARL, "m--", label="MARL")

    # plt.ylim(23, 30)
    plt.title(" PF and MARL " + " (γ=" + str(para) + ")")
    plt.ylabel('Average Bitrate (Mbps)', fontsize=16)
    plt.xlabel('Training Steps', fontsize=16)



    plt.legend(fontsize=10)

    # pic_name = "PF and MARL " + str(para) + ".eps"
    #
    # plt.savefig(pic_name, format='eps', dpi=300, bbox_inches='tight')

    save_plot("PF_and_MARL_" + str(para) + ".pdf")

    # plt.show()


def plot_cost_2(para):
    plt.figure()
    plt.plot(np.arange(len(reward_PF)), reward_PF, "b-", label="PF")
    plt.plot(np.arange(len(reward_MARL)), reward_MARL, "m--", label="MARL")
    plt.plot(np.arange(len(reward_MASR_4_2)), reward_MASR_4_2, "k--", label="MASR_SCMA")
    plt.plot(np.arange(len(reward_MARL_scma_4_2)), reward_MARL_scma_4_2, "r--", label="MARL_SCMA_3_2")
    plt.plot(np.arange(len(reward_MARL_scma_2_1)), reward_MARL_scma_2_1, "c--", label="MARL_SCMA_2_1")



    # plt.ylim(23, 30)
    plt.title("Average Bitrate" + " (γ=" + str(para) + ")")
    plt.ylabel('Average Bitrate (Mbps)', fontsize=16)
    plt.xlabel('Training Steps', fontsize=16)
    plt.legend(fontsize=10)

    # pic_name = "MARL and MARL_SCMA " + str(para) + ".eps"
    #
    # plt.savefig(pic_name, format='eps', dpi=300, bbox_inches='tight')


    save_plot("MARL_and_MARL_SCMA_" + str(para) + ".pdf")

    # plt.show()

def plot_cost_3(CDF_PF,CDF_MARL , CDF_MARL_scma_4_2,CDF_MARL_scma_2_1,  CDF_MASR_4_2, para):
    plt.figure()

    sorted_CDF_PF = np.sort(CDF_PF)  # 对数据排序
    cdf_PF_value = np.arange(1, len(sorted_CDF_PF) + 1) / len(sorted_CDF_PF)  # 计算累积概率


    sorted_CDF_MARL = np.sort(CDF_MARL)  # 对数据排序
    cdf_MARL_value = np.arange(1, len(sorted_CDF_MARL) + 1) / len(sorted_CDF_MARL)  # 计算累积概率


    sorted_CDF_MARL_scma_4_2 = np.sort(CDF_MARL_scma_4_2)  # 对数据排序
    cdf_MARL_scma_4_2_value = np.arange(1, len(sorted_CDF_MARL_scma_4_2) + 1) / len(sorted_CDF_MARL_scma_4_2)  # 计算累积概率


    sorted_CDF_MARL_scma_2_1 = np.sort(CDF_MARL_scma_2_1)  # 对数据排序
    cdf_MARL_scma_2_1_value = np.arange(1, len(sorted_CDF_MARL_scma_2_1) + 1) / len(sorted_CDF_MARL_scma_2_1)


    sorted_CDF_MASR_scma_4_2 = np.sort(CDF_MASR_4_2)  # 对数据排序
    cdf_MASR_scma_4_2_value = np.arange(1, len(sorted_CDF_MASR_scma_4_2) + 1) / len(sorted_CDF_MASR_scma_4_2)  # 计算累积概率



    plt.plot(sorted_CDF_PF, cdf_PF_value, "b-", marker='s', label="PF")
    plt.plot(sorted_CDF_MARL, cdf_MARL_value, "m--", marker='^',label="MARL")

    plt.plot(sorted_CDF_MASR_scma_4_2, cdf_MASR_scma_4_2_value, "k--", marker='o',label="MASR_SCMA")


    plt.plot(sorted_CDF_MARL_scma_4_2, cdf_MARL_scma_4_2_value, "r--",  marker='D',label="MARL_SCMA_3_2")
    plt.plot(sorted_CDF_MARL_scma_2_1, cdf_MARL_scma_2_1_value, "c--", marker='*', label="MARL_SCMA_2_1")



    # plt.ylim(23, 30)
    plt.title("CDF" + " (γ=" + str(para) + ")")
    plt.xlabel('Average Bitrate (Mbps)', fontsize=16)
    plt.ylabel('CDF', fontsize=16)
    plt.legend(fontsize=10)

    save_plot("CDF_" + str(para) + ".pdf")

    # plt.show()

# def plot_cost_6(CDF_PF, CDF_MARL, CDF_MARL_scma_4_2, CDF_MARL_scma_2_1,  para):
#     plt.figure()
#
#     sorted_CDF_PF = np.sort(CDF_PF)  # 对数据排序
#     cdf_PF_value = np.arange(1, len(sorted_CDF_PF) + 1) / len(sorted_CDF_PF)  # 计算累积概率
#
#     sorted_CDF_MARL = np.sort(CDF_MARL)  # 对数据排序
#     cdf_MARL_value = np.arange(1, len(sorted_CDF_MARL) + 1) / len(sorted_CDF_MARL)  # 计算累积概率
#
#     sorted_CDF_MARL_scma_4_2 = np.sort(CDF_MARL_scma_4_2)  # 对数据排序
#     cdf_MARL_scma_4_2_value = np.arange(1, len(sorted_CDF_MARL_scma_4_2) + 1) / len(
#         sorted_CDF_MARL_scma_4_2)  # 计算累积概率
#
#     sorted_CDF_MARL_scma_2_1 = np.sort(CDF_MARL_scma_2_1)  # 对数据排序
#     cdf_MARL_scma_2_1_value = np.arange(1, len(sorted_CDF_MARL_scma_2_1) + 1) / len(sorted_CDF_MARL_scma_2_1)
#
#
#     plt.plot(sorted_CDF_PF, cdf_PF_value, "b-", marker='s', label="PF")
#     plt.plot(sorted_CDF_MARL, cdf_MARL_value, "m--", marker='^', label="MARL")
#
#
#     plt.plot(sorted_CDF_MARL_scma_4_2, cdf_MARL_scma_4_2_value, "r--", marker='D', label="MARL_SCMA_4_2")
#     plt.plot(sorted_CDF_MARL_scma_2_1, cdf_MARL_scma_2_1_value, "c--", marker='*', label="MARL_SCMA_2_1")
#
#         # plt.ylim(23, 30)
#     plt.title("CDF" + " (γ=" + str(para) + ")")
#     plt.xlabel('Average Bitrate (Mbps)', fontsize=16)
#     plt.ylabel('CDF', fontsize=16)
#     plt.legend(fontsize=12)
#
#     # pic_name = "CDF " + str(para) + ".eps"
#     #
#     # plt.savefig(pic_name, format='eps', dpi=300, bbox_inches='tight')
#
#     pic_name = "CDF_" + str(para) + ".pdf"
#
#     plt.savefig(pic_name, format='pdf')
#
#     plt.show()


# def plot_cost_3(CDF_PF,CDF_MARL , CDF_MARL_scma_4_2,para):
#     plt.figure()
#
#     sorted_CDF_PF = np.sort(CDF_PF)  # 对数据排序
#     cdf_PF_value = np.arange(1, len(sorted_CDF_PF) + 1) / len(sorted_CDF_PF)  # 计算累积概率
#
#
#     sorted_CDF_MARL = np.sort(CDF_MARL)  # 对数据排序
#     cdf_MARL_value = np.arange(1, len(sorted_CDF_MARL) + 1) / len(sorted_CDF_MARL)  # 计算累积概率
#
#
#     sorted_CDF_MARL_scma_4_2 = np.sort(CDF_MARL_scma_4_2)  # 对数据排序
#     cdf_MARL_scma_4_2_value = np.arange(1, len(sorted_CDF_MARL_scma_4_2) + 1) / len(sorted_CDF_MARL_scma_4_2)  # 计算累积概率
#
#
#     # sorted_CDF_MARL_scma_2_1 = np.sort(CDF_MARL_scma_2_1)  # 对数据排序
#     # cdf_MARL_scma_2_1_value = np.arange(1, len(sorted_CDF_MARL_scma_2_1) + 1) / len(sorted_CDF_MARL_scma_2_1)
#
#
#     plt.plot(sorted_CDF_PF, cdf_PF_value, "b-", marker='s', label="PF")
#     plt.plot(sorted_CDF_MARL, cdf_MARL_value, "m--", marker='^',label="MARL")
#     plt.plot(sorted_CDF_MARL_scma_4_2, cdf_MARL_scma_4_2_value, "r--",  marker='D',label="MARL_SCMA")
#     # plt.plot(sorted_CDF_MARL_scma_2_1, cdf_MARL_scma_2_1_value, "c--", marker='*', label="MARL_SCMA_2_1")
#
#     # plt.ylim(23, 30)
#     plt.title("CDF")
#     plt.xlabel('Average Bitrate (Mbps)', fontsize=16)
#     plt.ylabel('CDF', fontsize=16)
#     plt.legend(fontsize=12)
#
#
#
#     # pic_name = "CDF " + str(para) + ".eps"
#     #
#     # plt.savefig(pic_name, format='eps', dpi=300, bbox_inches='tight')
#
#     pic_name = "CDF_" + str(para) + ".pdf"
#
#     plt.savefig(pic_name, format='pdf')
#
#     plt.show()


# def plot_cost_4(result_fair_MARL,CDF_MARL_scma_4_2):
#     plt.figure()
#
#     X = [1, 10,20,50, 80,100]
#     x_positions = range(len(X ))
#
#
#     plt.plot(x_positions,result_fair_MARL, "m--", marker='^', label="MARL")
#
#     plt.plot(x_positions, CDF_MARL_scma_4_2, "r--", marker='D', label="MARL_SCMA")
#     # plt.plot(x_positions, CDF_MARL_scma_2_1, "c--", marker='*', label="MARL_SCMA_2_1")
#     plt.xticks(x_positions, X)
#     # plt.ylim(23, 30)
#     plt.title("Jain’s Fairness")
#     plt.xlabel('Parameter Value', fontsize=16)
#     plt.ylabel('Jain’s Fairness Value', fontsize=16)
#     plt.legend(fontsize=12)
#
#     # plt.savefig("Jain’s fairness 1.eps", format='eps', dpi=300, bbox_inches='tight')
#     plt.savefig("Jains_fairness_1.pdf", format='pdf')
#     plt.show()

def plot_cost_4(result_fair_MARL,CDF_MARL_scma_4_2,CDF_MARL_scma_2_1,CDF_PF,CDF_MASR_4_2):
    plt.figure()

    X = para
    x_positions = range(len(X ))


    plt.plot(x_positions,result_fair_MARL, "m--", marker='^', label="MARL")

    plt.plot(x_positions, CDF_MARL_scma_4_2, "r--", marker='D', label="MARL_SCMA_3_2")
    plt.plot(x_positions, CDF_MARL_scma_2_1, "c--", marker='*', label="MARL_SCMA_2_1")

    plt.plot(x_positions, CDF_PF, "r-", marker='', label="MARL_PF")
    plt.plot(x_positions, CDF_MASR_4_2, "c-", marker='', label="MARL_MASR_4_2")

    plt.xticks(x_positions, X)
    # plt.ylim(23, 30)
    plt.title("Jain’s Fairness")
    plt.xlabel('Parameter Value', fontsize=16)
    plt.ylabel('Jain’s Fairness Value', fontsize=16)
    plt.legend(fontsize=10)

    # plt.savefig("Jain’s fairness 1.eps", format='eps', dpi=300, bbox_inches='tight')
    save_plot("Jains_fairness_1.pdf")
    # plt.show()


# def plot_cost_5(result_fair_MARL,CDF_MARL_scma_4_2):
#     plt.figure()
#
#     X = [1, 10,20,50, 80,100]
#     x_positions = range(len(X ))
#
#
#     plt.plot(x_positions, CDF_MARL_scma_4_2, "r--", marker='D', label="MARL_SCMA")
#     # plt.plot(x_positions, CDF_MARL_scma_2_1, "c--", marker='*', label="MARL_SCMA_2_1")
#     plt.xticks(x_positions, X)
#     # plt.ylim(23, 30)
#     plt.title("Jain’s Fairness")
#     plt.xlabel('Parameter Value', fontsize=16)
#     plt.ylabel('Jain’s Fairness Value', fontsize=16)
#     plt.legend(fontsize=12)
#
#     # plt.savefig("Jain’s fairness 2.eps", format='eps', dpi=300, bbox_inches='tight')
#     plt.savefig("Jains_fairness_2.pdf", format='pdf')
#     plt.show()

def plot_cost_5(result_fair_MARL,CDF_MARL_scma_4_2,CDF_MARL_scma_2_1):
    plt.figure()

    X = para
    x_positions = range(len(X ))


    plt.plot(x_positions, CDF_MARL_scma_4_2, "r--", marker='D', label="MARL_SCMA_3_2")
    plt.plot(x_positions, CDF_MARL_scma_2_1, "c--", marker='*', label="MARL_SCMA_2_1")
    plt.xticks(x_positions, X)
    # plt.ylim(23, 30)
    plt.title("Jain’s Fairness")
    plt.xlabel('Parameter Value', fontsize=16)
    plt.ylabel('Jain’s Fairness Value', fontsize=16)
    plt.legend(fontsize=10)

    # plt.savefig("Jain’s fairness 2.eps", format='eps', dpi=300, bbox_inches='tight')
    save_plot("Jains_fairness_2.pdf")
    # plt.show()


# def plot_cost_3(CDF_PF,CDF_MARL ):
#     plt.figure()
#
#     sorted_CDF_PF = np.sort(CDF_PF)  # 对数据排序
#     cdf_PF_value = np.arange(1, len(sorted_CDF_PF) + 1) / len(sorted_CDF_PF)  # 计算累积概率
#
#
#     sorted_CDF_MARL = np.sort(CDF_MARL)  # 对数据排序
#     cdf_MARL_value = np.arange(1, len(sorted_CDF_MARL) + 1) / len(sorted_CDF_MARL)  # 计算累积概率
#
#
#
#
#     plt.plot(sorted_CDF_PF, cdf_PF_value, "b-", label="PF")
#     plt.plot(sorted_CDF_MARL, cdf_MARL_value, "m--", label="PF_MARL")
#
#
#     # plt.ylim(23, 30)
#     plt.title("CDF")
#     plt.xlabel('Average Bitrate (Mbps)')
#     plt.ylabel('CDF')
#     plt.legend()
#     plt.show()


def rl_run():
    #step = 0
    RL_lable = "Reward for PF"

    env.reset_channel(SEED)
    r = env.r_init
    r_direction = env.r_direction_init
    bitrate = RL.bitrate_init
    bitrate_RD = [0] * env.NumUE
    for eposide in range(Eposide):

        In_bitRate = env.In_bitrate_cal(r)
            # 根据当前状态选择行为
        action = RL.choose_action(In_bitRate,bitrate)
        action_userIndex = to_categorical(action, env.NumUE)
        bitrate_epo = bitrate.copy()
            # 环境根据行为跳转状态和给出奖励
        r_, r_direction_ = env.Dis_update(r, r_direction)

        In_bitRate_ = env.In_bitrate_cal(r_)
        reward,bitrate_ = RL.step(action, In_bitRate_, bitrate)
            # 记忆库存储（s,a,r,s_)
        RL.store_transition(In_bitRate,bitrate,action_userIndex,reward,In_bitRate_,bitrate_)

        for k in range(env.NumUE):
            if k != action:
                action_userIndex = to_categorical(k, env.NumUE)
                reward, bitrate_epo_ = RL.step_test(k, In_bitRate_, bitrate_epo)
                RL.store_transition(In_bitRate, bitrate_epo, action_userIndex, reward, In_bitRate_, bitrate_epo_)




        if (eposide > 200) and (eposide % 5 == 0):
                # 记忆库大于200时才开始学习，每5步学习一次
            RL.learn()

        r = r_.copy()
        r_direction = r_direction_.copy()
        bitrate = bitrate_.copy()
        for u in range(len(bitrate)):
            bitrate_RD[u] = videoRD.video_RD_value(bitrate[u], u)


        bitrate_value = sum(bitrate_RD) / len(bitrate_RD)
        reward_RL.append(bitrate_value)


def marl_run(para):
    env.reset_channel(SEED)
    r = env.r_init
    r_direction = env.r_direction_init
    bitrate = [0.0001] * env.NumUE
    In_bitRate = env.In_bitrate_cal(r)
    actions = [0] * env.NumRB
    bitrate_RD = [0] * env.NumUE
    CDF_MARL = [0] * NumUE
    JFI_MARL = 0

    reward_MARL.clear()
    for eposide in range(Eposide):


            # 环境根据行为跳转状态和给出奖励
        r_, r_direction_ = env.Dis_update(r, r_direction)
        In_bitRate_ = env.In_bitrate_cal(r_)
        bitrate_epo = bitrate.copy()

        actions_result = [[0 for _ in range(env.NumUE)] for _ in range(env.NumRB)]
        for i, MARL in enumerate(MARLs):
            actions_result[i] = MARL.choose_action_result(In_bitRate, bitrate_epo)
            actions[i] = int(np.argmax(actions_result[i]))

        actions_result_value = MARL.greedy_cal(actions_result, 1, 8)
        allocation = np.asarray(actions_result_value, dtype=int)
        allocated_rates = env.allocated_bitrate_cal(r_, allocation)
        served_rates = allocated_rates.sum(axis=0)
        next_bitrate = (1 - 1 / Tc) * np.asarray(bitrate_epo) + served_rates / Tc
        fairness_index = jain_index(next_bitrate)

        for i, MARL in enumerate(MARLs):
            action_user_index = to_categorical(actions[i], env.NumUE)
            reward, bitrate_epo_ = MARL.step(
                actions[i],
                allocated_rates,
                bitrate_epo,
                para,
                rb_index=i,
                fairness_index=fairness_index,
                next_average_rates=next_bitrate,
            )
            MARL.store_transition(
                In_bitRate,
                bitrate_epo,
                action_user_index,
                reward,
                In_bitRate_,
                bitrate_epo_,
            )
            if eposide > 200 and eposide % 5 == 0:
                MARL.learn(para)

        r = r_.copy()
        r_direction = r_direction_.copy()
        bitrate = next_bitrate.tolist()
        In_bitRate = env.In_bitrate_cal(r)

        # if eposide >= CalEposide:
        #     JFI_MARL += sum(bitrate) ** 2 / (len(bitrate) * sum([x ** 2 for x in bitrate]))


        for u in range(len(bitrate)):
            bitrate_RD[u] = videoRD.video_RD_value(bitrate[u], u)
            if eposide >= CalEposide:
                CDF_MARL[u] += bitrate[u]
        # print("SCMA \n")
        # print(bitrate)
            # bitrate_value = sum(bitrate_RD) / len(bitrate_RD)
        bitrate_value = sum(bitrate) / len(bitrate)
        reward_MARL.append(bitrate_value)
        report_progress("MARL", eposide)


    for u in range(NumUE):
        CDF_MARL[u] = CDF_MARL[u]/(Eposide-CalEposide)

    JFI_MARL = sum(CDF_MARL) ** 2 / (len(CDF_MARL) * sum([x ** 2 for x in CDF_MARL]))

    return CDF_MARL, JFI_MARL


def scma_run_2_1(max_row, max_col,para):
    #step = 0
    RL_lable = "Reward for MADQN_SCMA"

    env.reset_channel(SEED)
    r = env.r_init
    r_direction = env.r_direction_init
    bitrate = [0.0001] * env.NumUE
    In_bitRate = env.In_bitrate_cal(r)
    bitrate_RD = [0] * env.NumUE
    CDF_MARL_scma = [0] * NumUE
    JFI_MARL = 0
    actions_scma_result = [[0 for _ in range(env.NumUE)] for _ in range(env.NumRB)]
    reward_MARL_scma_2_1.clear()

    for eposide in range(Eposide):
            # 环境根据行为跳转状态和给出奖励
        r_, r_direction_ = env.Dis_update(r, r_direction)
        In_bitRate_ = env.In_bitrate_cal(r_)
        bitrate_epo = bitrate.copy()
        actions_scma = [[0 for _ in range(env.NumUE)] for _ in range(env.NumRB)]


        for i, MARL_scma in enumerate(MARLs_scma):

            actions_scma[i] = MARL_scma.choose_action_scma(In_bitRate, bitrate_epo)
        # print(actions_scma)
        actions_scma_result = MARL_scma.greedy_cal(actions_scma, max_row, max_col)
        allocation = np.asarray(actions_scma_result, dtype=int)
        allocated_rates = env.allocated_bitrate_cal(r_, allocation)
        served_rates = allocated_rates.sum(axis=0)
        next_bitrate = (1 - 1 / Tc) * np.asarray(bitrate_epo) + served_rates / Tc
        fairness_index = jain_index(next_bitrate)

        for i, MARL_scma in enumerate(MARLs_scma):
            allocated_users = np.flatnonzero(allocation[i])
            if allocated_users.size == 0:
                continue
            action = allocation[i].copy()
            reward, bitrate_epo_ = MARL_scma.step(
                action,
                allocated_rates,
                bitrate_epo,
                para,
                rb_index=i,
                fairness_index=fairness_index,
                next_average_rates=next_bitrate,
            )
            MARL_scma.store_transition(
                In_bitRate,
                bitrate_epo,
                action,
                reward,
                In_bitRate_,
                bitrate_epo_,
            )
            if eposide > 200 and eposide % 5 == 0:
                MARL_scma.learn(para)

        r = r_.copy()
        r_direction = r_direction_.copy()
        bitrate = next_bitrate.tolist()
        In_bitRate = env.In_bitrate_cal(r)

        # if eposide >= CalEposide:
        #     JFI_MARL += sum(bitrate) ** 2 / (len(bitrate) * sum([x ** 2 for x in bitrate]))

        for u in range(len(bitrate)):
            bitrate_RD[u] = videoRD.video_RD_value(bitrate[u], u)
            if eposide >= CalEposide:
                CDF_MARL_scma[u] += bitrate[u]
        # bitrate_value = sum(bitrate_RD) / len(bitrate_RD)
        bitrate_value = sum(bitrate) / len(bitrate)

        reward_MARL_scma_2_1.append(bitrate_value)
        report_progress("MARL_SCMA_2_1", eposide)


    for u in range(NumUE):
        CDF_MARL_scma[u] = CDF_MARL_scma[u]/(Eposide-CalEposide)
    JFI_MARL = sum(CDF_MARL_scma) ** 2 / (len(CDF_MARL_scma) * sum([x ** 2 for x in CDF_MARL_scma]))
    return CDF_MARL_scma,JFI_MARL




def scma_run_4_2(max_row, max_col,para):
    #step = 0
    RL_lable = "Reward for MADQN_SCMA"

    env.reset_channel(SEED)
    r = env.r_init
    r_direction = env.r_direction_init
    bitrate = [0.0001] * env.NumUE
    In_bitRate = env.In_bitrate_cal(r)
    bitrate_RD = [0] * env.NumUE
    CDF_MARL_scma = [0] * NumUE
    JFI_MARL = 0
    actions_scma_result = [[0 for _ in range(env.NumUE)] for _ in range(env.NumRB)]
    reward_MARL_scma_4_2.clear()

    for eposide in range(Eposide):
            # 环境根据行为跳转状态和给出奖励
        r_, r_direction_ = env.Dis_update(r, r_direction)
        In_bitRate_ = env.In_bitrate_cal(r_)
        bitrate_epo = bitrate.copy()
        actions_scma = [[0 for _ in range(env.NumUE)] for _ in range(env.NumRB)]


        for i, MARL_scma in enumerate(MARLs_scma):

            actions_scma[i] = MARL_scma.choose_action_scma(In_bitRate, bitrate_epo)
        # print(actions_scma)
        actions_scma_result = MARL_scma.greedy_cal(actions_scma, max_row, max_col)
        allocation = np.asarray(actions_scma_result, dtype=int)
        allocated_rates = env.allocated_bitrate_cal(r_, allocation)
        served_rates = allocated_rates.sum(axis=0)
        next_bitrate = (1 - 1 / Tc) * np.asarray(bitrate_epo) + served_rates / Tc
        fairness_index = jain_index(next_bitrate)

        for i, MARL_scma in enumerate(MARLs_scma):
            allocated_users = np.flatnonzero(allocation[i])
            if allocated_users.size == 0:
                continue
            action = allocation[i].copy()
            reward, bitrate_epo_ = MARL_scma.step(
                action,
                allocated_rates,
                bitrate_epo,
                para,
                rb_index=i,
                fairness_index=fairness_index,
                next_average_rates=next_bitrate,
            )
            MARL_scma.store_transition(
                In_bitRate,
                bitrate_epo,
                action,
                reward,
                In_bitRate_,
                bitrate_epo_,
            )
            if eposide > 200 and eposide % 5 == 0:
                MARL_scma.learn(para)

        r = r_.copy()
        r_direction = r_direction_.copy()
        bitrate = next_bitrate.tolist()
        In_bitRate = env.In_bitrate_cal(r)

        # if eposide >= CalEposide:
        #     JFI_MARL += sum(bitrate) ** 2 / (len(bitrate) * sum([x ** 2 for x in bitrate]))

        for u in range(len(bitrate)):
            bitrate_RD[u] = videoRD.video_RD_value(bitrate[u], u)
            if eposide >= CalEposide:
                CDF_MARL_scma[u] += bitrate[u]

        # bitrate_value = sum(bitrate_RD) / len(bitrate_RD)
        bitrate_value = sum(bitrate) / len(bitrate)

        reward_MARL_scma_4_2.append(bitrate_value)
        report_progress("MARL_SCMA_3_2", eposide)

    for u in range(NumUE):
        CDF_MARL_scma[u] = CDF_MARL_scma[u]/(Eposide-CalEposide)
    JFI_MARL = sum(CDF_MARL_scma) ** 2 / (len(CDF_MARL_scma) * sum([x ** 2 for x in CDF_MARL_scma]))
    return CDF_MARL_scma,JFI_MARL

def pf_run():
    # step = 0
    env.reset_channel(SEED)
    r = env.r_init
    r_direction = env.r_direction_init
    CDF_PF = [0] * NumUE
    reward_PF.clear()
    PF.Arate = np.zeros(NumUE)
    for eposide in range(Eposide):
        # 初始化状态

        Rates_PF = env.In_bitrate_cal(r)
        PF.PF_update(Rates_PF)
        r_, r_direction_ = env.Dis_update(r, r_direction)
        Rate_PF = PF.Arate

        r = r_.copy()
        r_direction = r_direction_.copy()

        average_PF = sum(Rate_PF) / len(Rate_PF)
        reward_PF.append(average_PF)
        for u in range(NumUE):
            if eposide >= CalEposide:
                CDF_PF[u] += Rate_PF[u]
        report_progress("PF", eposide)

    for u in range(NumUE):
        CDF_PF[u] = CDF_PF[u]/(Eposide-CalEposide)
    JFI_PF = sum(CDF_PF) ** 2 / (len(CDF_PF) * sum([x ** 2 for x in CDF_PF]))
    return CDF_PF, JFI_PF


def MASR_run_4_2(max_row, max_col):
    # step = 0
    env.reset_channel(SEED)
    r = env.r_init
    r_direction = env.r_direction_init
    CDF_MASR_4_2 = [0] * NumUE
    reward_MASR_4_2.clear()
    MASR.Arate = np.zeros(NumUE)
    for eposide in range(Eposide):
        # 初始化状态

        Rates_MASR = env.In_bitrate_cal(r)
        allocation = MASR.MASR_update(Rates_MASR, max_row, max_col)
        allocated_rates = env.allocated_bitrate_cal(r, allocation)
        served_rates = allocated_rates.sum(axis=0)
        MASR.Arate = (1 - 1 / Tc) * MASR.Arate + served_rates / Tc
        r_, r_direction_ = env.Dis_update(r, r_direction)
        Rate_MASR = MASR.Arate

        r = r_.copy()
        r_direction = r_direction_.copy()

        average_MASR = sum(Rate_MASR) / len(Rate_MASR)
        reward_MASR_4_2.append(average_MASR)
        for u in range(NumUE):
            if eposide >= CalEposide:
                CDF_MASR_4_2[u] += Rate_MASR[u]
        report_progress("MASR_SCMA", eposide)

    for u in range(NumUE):
        CDF_MASR_4_2[u] = CDF_MASR_4_2[u]/(Eposide-CalEposide)
    JFI_MASR_4_2 = sum(CDF_MASR_4_2) ** 2 / (len(CDF_MASR_4_2) * sum([x ** 2 for x in CDF_MASR_4_2]))
    return CDF_MASR_4_2,JFI_MASR_4_2





# def pf_run():
#     # step = 0
#
#
#
#     r = env.r_init
#     r_direction = env.r_direction_init
#
#
#     for eposide in range(Eposide):
#         # 初始化状态
#         bitrate_RD = [0] * env.NumUE
#         Loss_PF = env.Loss_cal(r)
#         PF.PF_update(Loss_PF)
#         r_, r_direction_ = env.Dis_update(r, r_direction)
#         Rate_PF = PF.Arate
#
#         r = r_.copy()
#         r_direction = r_direction_.copy()
#
#         for u in range(len(Rate_PF)):
#             bitrate_RD[u] = videoRD.video_RD_value(Rate_PF[u],u)
#
#         average_PF = sum(bitrate_RD) / len(bitrate_RD)
#         reward_PF.append(average_PF)



def run():
    for history in (
        reward_PF,
        reward_MASR_4_2,
        reward_RL,
        reward_MARL,
        reward_MARL_scma_4_2,
        reward_MARL_scma_2_1,
        reward_MARL_scma_1_0,
        result_fair_MARL,
        result_fair_MARL_scma_4_2,
        result_fair_MARL_scma_2_1,
        result_fair_MASR_4_2,
        result_fair_PF,
    ):
        history.clear()

    results = []
    for i in range(len(para)):
        print(
            f"\n=== Fairness weight {para[i]} ({i + 1}/{len(para)}) ===",
            flush=True,
        )
        CDF_MARL, fair_MARL= marl_run(para[i])
        add_result(results, para[i], "MARL", CDF_MARL, fair_MARL)
        result_fair_MARL.append(fair_MARL)
        for j,MARL in enumerate(MARLs):
            MARL.model_clear()
        # rl_run()
        CDF_MARL_scma_4_2, fair_MARL_scma_4_2 = scma_run_4_2(3, 2,para[i])
        add_result(
            results, para[i], "MARL_SCMA_3_2",
            CDF_MARL_scma_4_2, fair_MARL_scma_4_2,
        )
        result_fair_MARL_scma_4_2.append(fair_MARL_scma_4_2)

        for j,MARL in enumerate(MARLs_scma):
            MARL.model_clear()


        CDF_MARL_scma_2_1, fair_MARL_scma_2_1 = scma_run_2_1(2, 1,para[i])
        add_result(
            results, para[i], "MARL_SCMA_2_1",
            CDF_MARL_scma_2_1, fair_MARL_scma_2_1,
        )
        result_fair_MARL_scma_2_1.append(fair_MARL_scma_2_1)

        for j,MARL in enumerate(MARLs_scma):
            MARL.model_clear()

        # CDF_MARL_scma_1_0 = scma_run(1, 0)
        CDF_PF , fair_PF = pf_run()
        add_result(results, para[i], "PF", CDF_PF, fair_PF)
        result_fair_PF.append(fair_PF)

        CDF_MASR_4_2, fair_MASR_4_2 = MASR_run_4_2(df, dv)
        add_result(
            results, para[i], "MASR_SCMA_3_2",
            CDF_MASR_4_2, fair_MASR_4_2,
        )
        result_fair_MASR_4_2.append(fair_MASR_4_2)


        # env.destroy()

    return results

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the DRL SCMA simulation.")
    parser.add_argument("--episodes", type=int, default=2500)
    parser.add_argument("--evaluation-episodes", type=int, default=1000)
    parser.add_argument("--parameters", type=float, nargs="+", default=[1, 10, 100])
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.episodes < 2:
        parser.error("--episodes must be at least 2")
    if not 1 <= args.evaluation_episodes <= args.episodes:
        parser.error("--evaluation-episodes must be between 1 and episodes")
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if any(value <= 0 for value in args.parameters):
        parser.error("--parameters must contain positive values")
    return args


if __name__ == '__main__':
    args = parse_args()
    Eposide = args.episodes
    CalEposide = Eposide - args.evaluation_episodes
    para = args.parameters
    print(
        f"Starting {args.runs} runs; {Eposide} episodes per algorithm; "
        f"evaluating the final {Eposide - CalEposide} episodes",
        flush=True,
    )
    all_results = []
    for run_index in range(args.runs):
        RUN_INDEX = run_index + 1
        SEED = args.seed + run_index
        print(f"\n=== Independent run {RUN_INDEX}/{args.runs}; seed={SEED} ===", flush=True)
        tf.keras.backend.clear_session()
        random.seed(SEED)
        np.random.seed(SEED)
        tf.random.set_seed(SEED)
        env = Maze()
        RL = DQN(env.n_features, env.n_actions)
        num_agents = env.NumRB
        MARLs = [
            MADQN(env.n_features, env.n_actions, num_agents)
            for _ in range(num_agents)
        ]
        MARLs_scma = [
            MADQN_SCMA(env.n_features, env.n_actions, num_agents)
            for _ in range(num_agents)
        ]
        PF = PF_alg()
        MASR = MASR_SCMA()
        all_results.extend(run())

    summaries = summarize_results(all_results)
    save_results(all_results)
    save_summary_results(summaries)
    plot_summary(summaries)
