from maze_env import Maze
from RL_brain import MADQN
from RL_brain_SCMA import MADQN_SCMA
from RL_brain_all_allo import DQN
from PF_algorithm import PF_alg
from MASR import MASR_SCMA
from keras.utils import to_categorical
import videoRD
import matplotlib.pyplot as plt
import numpy as np
import logging
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
import asyncio
import aiohttp
import time

from LLM_scheduling import WirelessResourceScheduler

from LLM_scheduling_QW import WirelessResourceSchedulerQW
from LLM_scheduling_old import WirelessResourceSchedulerold

Eposide =  80
run_loop = 10
NumUE = 6
NumRB = 4
reward_PF = []
reward_RL = []
reward_MARL = []
reward_LLM = []
reward_LLM_QW = []
reward_LLM_old = []

reward_MARL_scma_4_2 = []
reward_MARL_scma_2_1 = []
reward_MARL_scma_1_0 = []

reward_MASR_4_2 = []

result_fair_LLM = []
result_fair_LLM_QW = []
result_fair_LLM_old = []

result_fair_MARL = []
result_fair_MARL_scma_4_2 = []
result_fair_MARL_scma_2_1 = []
result_fair_MASR_4_2 = []

CalEposide = 0
timeRB = 0.001;
Tc = 10;
# max_row = 4
# max_col = 2
df = 3;
dv = 2;
# Label_X = [1, 10,  50, 100]
# Label_X = [1, 10, 50, 100]
Label_X = [50]


def plot_cost_6(para):
    plt.figure()
    plt.plot(np.arange(len(reward_PF)), reward_PF, "b-", label="PF")
    plt.plot(np.arange(len(reward_MASR_4_2)), reward_MASR_4_2, "k-", label="MASR_scma")

    plt.plot(np.arange(len(reward_MARL_scma_4_2)), reward_MARL_scma_4_2, "r-", label="MARL_scma")

    plt.plot(np.arange(len(reward_LLM)), reward_LLM, "m--", label="DeepSeek")
    # plt.plot(np.arange(len(reward_LLM_QW)), reward_LLM_QW, "c--", label="QWen")

    # plt.ylim(23, 30)
    plt.title("Average Bitrate" + " (γ=" + str(para) + ")")
    plt.ylabel('Average Bitrate (Mbps)', fontsize=16)
    plt.xlabel('Training Steps', fontsize=16)

    plt.legend(fontsize=12)

    pic_name = "/home/zmc/4/PF_SCMA_and_DeepSeek_" + str(para) + ".pdf"

    plt.savefig(pic_name, format='pdf')

    # plt.show()


def plot_cost_10(para):
    plt.figure()

    plt.plot(np.arange(len(reward_LLM)), reward_LLM, "m--", label="DeepSeek_prompt_1")
    plt.plot(np.arange(len(reward_LLM_old)), reward_LLM_old, "c--", label="DeepSeek_prompt_2")

    # plt.ylim(23, 30)
    plt.title(" Average Bitrate " + " (γ=" + str(para) + ")")
    plt.ylabel('Average Bitrate (Mbps)', fontsize=16)
    plt.xlabel('Training Steps', fontsize=16)

    plt.legend(fontsize=12)

    pic_name = "/home/zmc/DeepSeek_" + str(para) + ".pdf"

    plt.savefig(pic_name, format='pdf')

    # plt.show()


def plot_cost_7(CDF_PF, CDF_SCMA_4_2, CDF_LLM, CDF_MASR_4_2, para):
    plt.figure()

    sorted_CDF_PF = np.sort(CDF_PF)  # 对数据排序
    cdf_PF_value = np.arange(1, len(sorted_CDF_PF) + 1) / len(sorted_CDF_PF)  # 计算累积概率

    sorted_CDF_MASR_scma_4_2 = np.sort(CDF_MASR_4_2)  # 对数据排序
    cdf_MASR_scma_4_2_value = np.arange(1, len(sorted_CDF_MASR_scma_4_2) + 1) / len(sorted_CDF_MASR_scma_4_2)  # 计算累积概率

    sorted_CDF_SCMA_4_2 = np.sort(CDF_SCMA_4_2)  # 对数据排序
    cdf_SCMA_4_2_value = np.arange(1, len(sorted_CDF_SCMA_4_2) + 1) / len(sorted_CDF_SCMA_4_2)  # 计算累积概率

    sorted_CDF_LLM = np.sort(CDF_LLM)  # 对数据排序
    CDF_LLM_value = np.arange(1, len(sorted_CDF_LLM) + 1) / len(sorted_CDF_LLM)  # 计算累积概率

    # sorted_CDF_LLM_QW = np.sort(CDF_LLM_QW)  # 对数据排序
    # CDF_LLM_QW_value = np.arange(1, len(sorted_CDF_LLM_QW) + 1) / len(sorted_CDF_LLM_QW)  # 计算累积概率

    plt.plot(sorted_CDF_PF, cdf_PF_value, "b-", marker='s', label="PF")
    plt.plot(sorted_CDF_MASR_scma_4_2, cdf_MASR_scma_4_2_value, "k--", marker='o', label="MASR_SCMA")
    plt.plot(sorted_CDF_SCMA_4_2, cdf_SCMA_4_2_value, "r--", marker='D', label="MARL_SCMA")

    plt.plot(sorted_CDF_LLM, CDF_LLM_value, "m--", marker='^', label="DeepSeek")
    # plt.plot(sorted_CDF_LLM_QW, CDF_LLM_QW_value, "c--", marker='^',label="QWen")

    # plt.ylim(23, 30)
    plt.title("CDF" + " (γ=" + str(para) + ")")
    plt.xlabel('Average Bitrate (Mbps)', fontsize=16)
    plt.ylabel('CDF', fontsize=16)
    plt.legend(fontsize=12)

    pic_name = "/home/zmc/4/CDF_" + str(para) + ".pdf"
    plt.savefig(pic_name, format='pdf')
    # plt.show()


def plot_cost_9(CDF_LLM, CDF_LLM_old, para):
    plt.figure()

    # sorted_CDF_PF = np.sort(CDF_PF)  # 对数据排序
    # cdf_PF_value = np.arange(1, len(sorted_CDF_PF) + 1) / len(sorted_CDF_PF)  # 计算累积概率
    #
    #
    # sorted_CDF_SCMA_4_2 = np.sort(CDF_SCMA_4_2)  # 对数据排序
    # cdf_SCMA_4_2_value = np.arange(1, len(sorted_CDF_SCMA_4_2) + 1) / len(sorted_CDF_SCMA_4_2)  # 计算累积概率

    sorted_CDF_LLM = np.sort(CDF_LLM)  # 对数据排序
    CDF_LLM_value = np.arange(1, len(sorted_CDF_LLM) + 1) / len(sorted_CDF_LLM)  # 计算累积概率

    sorted_CDF_LLM_old = np.sort(CDF_LLM_old)  # 对数据排序
    CDF_LLM_old_value = np.arange(1, len(sorted_CDF_LLM_old) + 1) / len(sorted_CDF_LLM_old)  # 计算累积概率

    # plt.plot(sorted_CDF_PF, cdf_PF_value, "b-", marker = 's', label="PF")
    # plt.plot(sorted_CDF_SCMA_4_2, cdf_SCMA_4_2_value, "r--", marker = 'D', label = "MARL_SCMA")

    plt.plot(sorted_CDF_LLM, CDF_LLM_value, "m--", marker='^', label="DeepSeek_prompt_1")
    plt.plot(sorted_CDF_LLM_old, CDF_LLM_old_value, "c--", marker='^', label="DeepSeek_prompt_2")

    # plt.ylim(23, 30)
    plt.title("CDF" + " (γ=" + str(para) + ")")
    plt.xlabel('Average Bitrate (Mbps)', fontsize=16)
    plt.ylabel('CDF', fontsize=16)
    plt.legend(fontsize=12)

    pic_name = "/home/zmc/CDF_DeepSeek_" + str(para) + ".pdf"
    plt.savefig(pic_name, format='pdf')
    # plt.show()


def plot_cost_8(result_fair_MARL_scma_4_2, result_fair_LLM):
    plt.figure()

    X = Label_X
    # X = [100]
    x_positions = range(len(X))

    plt.plot(x_positions, result_fair_MARL_scma_4_2, "r--", marker='D', label="MARL_SCMA")
    plt.plot(x_positions, result_fair_LLM, "m--", marker='^', label="DeepSeek_r1")
    # plt.plot(x_positions, result_fair_LLM_QW, "c--", marker='^',label="QWen")

    plt.xticks(x_positions, X)
    # plt.ylim(23, 30)
    plt.title("Jain’s Fairness")
    plt.xlabel('Parameter Value', fontsize=16)
    plt.ylabel('Jain’s Fairness Value', fontsize=16)
    plt.legend(fontsize=12)

    # plt.savefig("Jain’s fairness 2.eps", format='eps', dpi=300, bbox_inches='tight')
    plt.savefig("/home/zmc/4/Jains_fairness_LLM.pdf", format='pdf')

    # plt.figure()
    #
    # # X = Label_X
    # x_positions = range(len(X ))
    #
    # plt.plot(x_positions, error_times_LLM, "m--", marker='^',label="DeepSeek_r1")
    # plt.plot(x_positions, error_times_LLM_QW, "c--", marker='^', label="QWen")
    #
    # plt.xticks(x_positions, X)
    # # plt.ylim(23, 30)
    # plt.title("Error Allocation Times")
    # plt.xlabel('Parameter Value', fontsize=16)
    # plt.ylabel('Error Allocation Times', fontsize=16)
    # plt.legend(fontsize=12)
    #
    # # plt.savefig("Jain’s fairness 2.eps", format='eps', dpi=300, bbox_inches='tight')
    # plt.savefig("Error_Allocation_Time_LLM.pdf", format='pdf')

    # plt.show()


def plot_cost_11(result_fair_LLM, result_fair_LLM_old, error_times_LLM, error_times_LLM_old):
    plt.figure()

    X = Label_X
    # X = [100]
    x_positions = range(len(X))

    # plt.plot(x_positions, result_fair_MARL_scma_4_2, "r--", marker = 'D', label = "MARL_SCMA")
    plt.plot(x_positions, result_fair_LLM, "m--", marker='^', label="DeepSeek_r1_prompt_1")
    plt.plot(x_positions, result_fair_LLM_old, "c--", marker='^', label="DeepSeek_r1_prompt_2")

    plt.xticks(x_positions, X)
    # plt.ylim(23, 30)
    plt.title("Jain’s Fairness")
    plt.xlabel('Parameter Value', fontsize=16)
    plt.ylabel('Jain’s Fairness Value', fontsize=16)
    plt.legend(fontsize=12)

    # plt.savefig("Jain’s fairness 2.eps", format='eps', dpi=300, bbox_inches='tight')
    plt.savefig("/home/zmc/Jains_fairness_LLM.pdf", format='pdf')

    plt.figure()

    # X = Label_X
    x_positions = range(len(X))

    plt.plot(x_positions, error_times_LLM, "m--", marker='^', label="DeepSeek_r1_prompt_1")
    plt.plot(x_positions, error_times_LLM_old, "c--", marker='^', label="DeepSeek_r1_prompt_2")

    plt.xticks(x_positions, X)
    # plt.ylim(23, 30)
    plt.title("Error Allocation Times")
    plt.xlabel('Parameter Value', fontsize=16)
    plt.ylabel('Error Allocation Times', fontsize=16)
    plt.legend(fontsize=12)

    # plt.savefig("Jain’s fairness 2.eps", format='eps', dpi=300, bbox_inches='tight')
    plt.savefig("/home/zmc/Error_Allocation_Time_LLM.pdf", format='pdf')

    # plt.show()


def rl_run():
    # step = 0
    RL_lable = "Reward for PF"

    r = env.r_init
    r_direction = env.r_direction_init
    bitrate = RL.bitrate_init
    bitrate_RD = [0] * env.NumUE
    for eposide in range(Eposide):

        In_bitRate = env.In_bitrate_cal(r)
        # 根据当前状态选择行为
        action = RL.choose_action(In_bitRate, bitrate)
        action_userIndex = to_categorical(action, env.NumUE)
        bitrate_epo = bitrate.copy()
        # 环境根据行为跳转状态和给出奖励
        r_, r_direction_ = env.Dis_update(r, r_direction)

        In_bitRate_ = env.In_bitrate_cal(r_)
        reward, bitrate_ = RL.step(action, In_bitRate_, bitrate)
        # 记忆库存储（s,a,r,s_)
        RL.store_transition(In_bitRate, bitrate, action_userIndex, reward, In_bitRate_, bitrate_)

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
    # step = 0
    RL_lable = "Reward for MADQN"
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                        filename='app.log',  # 日志输出到文件
                        filemode='a')  # 追加模式
    logger = logging.getLogger(__name__)

    r = env.r_init
    r_direction = env.r_direction_init
    bitrate = [0.0001] * env.NumUE
    In_bitRate = env.In_bitrate_cal(r)
    actions = [0] * env.NumRB
    allocated_Bit = [0] * env.NumUE
    average_bitRate = [0] * env.NumUE
    bitrate_RD = [0] * env.NumUE
    CDF_MARL = [0] * NumUE
    JFI_MARL = 0

    reward_MARL.clear()
    for eposide in range(Eposide):

        # 环境根据行为跳转状态和给出奖励
        r_, r_direction_ = env.Dis_update(r, r_direction)
        In_bitRate_ = env.In_bitrate_cal(r_)
        bitrate_epo = bitrate.copy()
        allocated_Bit = [0] * env.NumUE
        average_bitRate = [0] * env.NumUE

        actions_result = [[0 for _ in range(env.NumUE)] for _ in range(env.NumRB)]
        for i, MARL in enumerate(MARLs):

            actions[i] = MARL.choose_action(In_bitRate, bitrate_epo)

            actions_result[i] = MARL.choose_action_result(In_bitRate, bitrate_epo)

            action_userIndex = to_categorical(actions[i], env.NumUE)

            reward, bitrate_epo_ = MARL.step(actions[i], In_bitRate_, bitrate_epo, para)
            # 记忆库存储（s,a,r,s_)

            logger.debug(
                str(eposide) + ":" + " RB Seq: " + str(i) + " action value " + str(actions[i]) + " reward value " + str(
                    reward))
            MARL.store_transition(In_bitRate, bitrate_epo, action_userIndex, reward, In_bitRate_, bitrate_epo_)

            # for k in range(env.NumUE):
            #     if k != actions[i]:
            #         action_userIndex = to_categorical(k, env.NumUE)
            #         reward, bitrate_epo_ = MARL.step_test(k, In_bitRate_, bitrate_epo,para)
            #         MARL.store_transition(In_bitRate, bitrate_epo, action_userIndex, reward, In_bitRate_, bitrate_epo_)

            # actions[i] = MARL.choose_action(In_bitRate, bitrate)
            # action_userIndex = to_categorical(actions[i], env.NumUE)
            #
            # reward,In_bitRate_,bitrate_ = MARL.step(actions[i], Loss_, bitrate)
            # # 记忆库存储（s,a,r,s_)
            # MARL.store_transition(In_bitRate,bitrate,action_userIndex,reward,In_bitRate_,bitrate_)

            if (eposide > 200) and (eposide % 5 == 0):
                # 记忆库大于200时才开始学习，每5步学习一次
                MARL.learn(para)

            # allocated_Bit[actions[i]] = allocated_Bit[actions[i]] + In_bitRate[actions[i]] * timeRB;

        actions_result_value = MARL.greedy_cal(actions_result, 1, 8)

        for i in range(env.NumRB):
            for j in range(env.NumUE):
                if actions_result_value[i][j] != 0:
                    allocated_Bit[j] = allocated_Bit[j] + In_bitRate[j] * timeRB

        r = r_.copy()
        r_direction = r_direction_.copy()
        for m in range(env.NumUE):
            average_bitRate[m] = allocated_Bit[m] / timeRB;
            bitrate[m] = (1 - 1 / Tc) * bitrate[m] + average_bitRate[m] / Tc;
        In_bitRate = env.In_bitrate_cal(r)

        # if eposide >= CalEposide:
        #     JFI_MARL += sum(bitrate) ** 2 / (len(bitrate) * sum([x ** 2 for x in bitrate]))

        for u in range(len(bitrate)):
            bitrate_RD[u] = videoRD.video_RD_value(bitrate[u], u)
            if eposide >= CalEposide:
                CDF_MARL[u] += bitrate[u]

            # bitrate_value = sum(bitrate_RD) / len(bitrate_RD)
        bitrate_value = sum(bitrate) / len(bitrate)
        reward_MARL.append(bitrate_value)

    for u in range(NumUE):
        CDF_MARL[u] = CDF_MARL[u] / (Eposide - CalEposide)

    JFI_MARL = sum(CDF_MARL) ** 2 / (len(CDF_MARL) * sum([x ** 2 for x in CDF_MARL]))

    return CDF_MARL, JFI_MARL


def scma_run_2_1(max_row, max_col, para):
    # step = 0
    RL_lable = "Reward for MADQN_SCMA"

    r = env.r_init
    r_direction = env.r_direction_init
    bitrate = [0.0001] * env.NumUE
    In_bitRate = env.In_bitrate_cal(r)
    actions = [0] * env.NumRB
    allocated_Bit = [0] * env.NumUE
    average_bitRate = [0] * env.NumUE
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
        allocated_Bit = [0] * env.NumUE
        average_bitRate = [0] * env.NumUE
        actions_scma = [[0 for _ in range(env.NumUE)] for _ in range(env.NumRB)]

        for i, MARL_scma in enumerate(MARLs_scma):

            actions[i] = MARL_scma.choose_action(In_bitRate, bitrate_epo)

            actions_scma[i] = MARL_scma.choose_action_scma(In_bitRate, bitrate_epo)

            action_userIndex = to_categorical(actions[i], env.NumUE)

            reward, bitrate_epo_ = MARL_scma.step(actions[i], In_bitRate_, bitrate_epo, para)
            # 记忆库存储（s,a,r,s_)
            MARL_scma.store_transition(In_bitRate, bitrate_epo, action_userIndex, reward, In_bitRate_, bitrate_epo_)

            # for k in range(env.NumUE):
            #     if k != actions[i]:
            #         action_userIndex = to_categorical(k, env.NumUE)
            #         reward, bitrate_epo_ = MARL_scma.step_test(k, In_bitRate_, bitrate_epo,para)
            #         MARL_scma.store_transition(In_bitRate, bitrate_epo, action_userIndex, reward, In_bitRate_, bitrate_epo_)

            # actions[i] = MARL.choose_action(In_bitRate, bitrate)
            # action_userIndex = to_categorical(actions[i], env.NumUE)
            #
            # reward,In_bitRate_,bitrate_ = MARL.step(actions[i], Loss_, bitrate)
            # # 记忆库存储（s,a,r,s_)
            # MARL.store_transition(In_bitRate,bitrate,action_userIndex,reward,In_bitRate_,bitrate_)

            if (eposide > 200) and (eposide % 5 == 0):
                # 记忆库大于200时才开始学习，每5步学习一次
                MARL_scma.learn(para)

            # allocated_Bit[actions[i]] = allocated_Bit[actions[i]] + In_bitRate[actions[i]] * timeRB;
        # print(actions_scma)
        actions_scma_result = MARL_scma.greedy_cal(actions_scma, max_row, max_col)

        for i in range(env.NumRB):
            for j in range(env.NumUE):
                if actions_scma_result[i][j] != 0:
                    allocated_Bit[j] = allocated_Bit[j] + In_bitRate[j] * timeRB

        r = r_.copy()
        r_direction = r_direction_.copy()
        for m in range(env.NumUE):
            average_bitRate[m] = allocated_Bit[m] / timeRB;
            bitrate[m] = (1 - 1 / Tc) * bitrate[m] + average_bitRate[m] / Tc;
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

    for u in range(NumUE):
        CDF_MARL_scma[u] = CDF_MARL_scma[u] / (Eposide - CalEposide)
    JFI_MARL = sum(CDF_MARL_scma) ** 2 / (len(CDF_MARL_scma) * sum([x ** 2 for x in CDF_MARL_scma]))
    return CDF_MARL_scma, JFI_MARL


def scma_run_4_2(max_row, max_col, para):
    # step = 0
    RL_lable = "Reward for MADQN_SCMA"

    r = env.r_init
    r_direction = env.r_direction_init
    bitrate = [0.0001] * env.NumUE
    In_bitRate = env.In_bitrate_cal(r)
    actions = [0] * env.NumRB
    allocated_Bit = [0] * env.NumUE
    average_bitRate = [0] * env.NumUE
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
        allocated_Bit = [0] * env.NumUE
        average_bitRate = [0] * env.NumUE
        actions_scma = [[0 for _ in range(env.NumUE)] for _ in range(env.NumRB)]

        for i, MARL_scma in enumerate(MARLs_scma):

            actions[i] = MARL_scma.choose_action(In_bitRate, bitrate_epo)

            actions_scma[i] = MARL_scma.choose_action_scma(In_bitRate, bitrate_epo)

            action_userIndex = to_categorical(actions[i], env.NumUE)

            reward, bitrate_epo_ = MARL_scma.step(actions[i], In_bitRate_, bitrate_epo, para)
            # 记忆库存储（s,a,r,s_)
            MARL_scma.store_transition(In_bitRate, bitrate_epo, action_userIndex, reward, In_bitRate_, bitrate_epo_)

            # for k in range(env.NumUE):
            #     if k != actions[i]:
            #         action_userIndex = to_categorical(k, env.NumUE)
            #         reward, bitrate_epo_ = MARL_scma.step_test(k, In_bitRate_, bitrate_epo,para)
            #         MARL_scma.store_transition(In_bitRate, bitrate_epo, action_userIndex, reward, In_bitRate_, bitrate_epo_)

            # actions[i] = MARL.choose_action(In_bitRate, bitrate)
            # action_userIndex = to_categorical(actions[i], env.NumUE)
            #
            # reward,In_bitRate_,bitrate_ = MARL.step(actions[i], Loss_, bitrate)
            # # 记忆库存储（s,a,r,s_)
            # MARL.store_transition(In_bitRate,bitrate,action_userIndex,reward,In_bitRate_,bitrate_)

            if (eposide > 200) and (eposide % 5 == 0):
                # 记忆库大于200时才开始学习，每5步学习一次
                MARL_scma.learn(para)

            # allocated_Bit[actions[i]] = allocated_Bit[actions[i]] + In_bitRate[actions[i]] * timeRB;
        print(actions_scma)
        actions_scma_result = MARL_scma.greedy_cal(actions_scma, max_row, max_col)

        for i in range(env.NumRB):
            for j in range(env.NumUE):
                if actions_scma_result[i][j] != 0:
                    allocated_Bit[j] = allocated_Bit[j] + In_bitRate[j] * timeRB

        r = r_.copy()
        r_direction = r_direction_.copy()
        for m in range(env.NumUE):
            average_bitRate[m] = allocated_Bit[m] / timeRB;
            bitrate[m] = (1 - 1 / Tc) * bitrate[m] + average_bitRate[m] / Tc;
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

    for u in range(NumUE):
        CDF_MARL_scma[u] = CDF_MARL_scma[u] / (Eposide - CalEposide)
    JFI_MARL = sum(CDF_MARL_scma) ** 2 / (len(CDF_MARL_scma) * sum([x ** 2 for x in CDF_MARL_scma]))
    return CDF_MARL_scma, JFI_MARL


def pf_run():
    # step = 0
    r = env.r_init
    r_direction = env.r_direction_init
    CDF_PF = [0] * NumUE
    reward_PF.clear()
    PF.Arate = np.zeros(NumUE)
    for eposide in range(Eposide):
        # 初始化状态

        Loss_PF = env.Loss_cal(r)
        PF.PF_update(Loss_PF)
        r_, r_direction_ = env.Dis_update(r, r_direction)
        Rate_PF = PF.Arate

        r = r_.copy()
        r_direction = r_direction_.copy()

        average_PF = sum(Rate_PF) / len(Rate_PF)
        reward_PF.append(average_PF)
        for u in range(NumUE):
            if eposide >= CalEposide:
                CDF_PF[u] += Rate_PF[u]

    for u in range(NumUE):
        CDF_PF[u] = CDF_PF[u] / (Eposide - CalEposide)

    return CDF_PF


def MASR_run_4_2(max_row, max_col):
    # step = 0
    r = env.r_init
    r_direction = env.r_direction_init
    CDF_MASR_4_2 = [0] * NumUE
    reward_MASR_4_2.clear()
    MASR.Arate = np.zeros(NumUE)
    for eposide in range(Eposide):
        # 初始化状态

        Loss_MASR = env.Loss_cal(r)
        MASR.MASR_update(Loss_MASR, max_row, max_col)
        r_, r_direction_ = env.Dis_update(r, r_direction)
        Rate_MASR = MASR.Arate

        r = r_.copy()
        r_direction = r_direction_.copy()

        average_MASR = sum(Rate_MASR) / len(Rate_MASR)
        reward_MASR_4_2.append(average_MASR)
        for u in range(NumUE):
            if eposide >= CalEposide:
                CDF_MASR_4_2[u] += Rate_MASR[u]

    for u in range(NumUE):
        CDF_MASR_4_2[u] = CDF_MASR_4_2[u] / (Eposide - CalEposide)

    return CDF_MASR_4_2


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


def LLM_run(para):
    """流式并发版本的LLM运行函数"""
    r = env.r_init
    r_direction = env.r_direction_init
    CDF_LLM = [0] * NumUE
    reward_LLM.clear()
    bitrate = [0.0001] * env.NumUE

    scheduler.initialize_system()
    scheduler._reset_statistics()
    scheduler.response_times = []  # 重置响应时间记录

    for eposide in range(Eposide):
        print(f"\n=== 流式并发迭代 {eposide + 1}/{Eposide} ===")

        # 初始化状态
        In_bitRate = env.In_bitrate_cal(r)

        # 使用流式并发仿真
        performance = scheduler.run_simulation(eposide, Eposide, In_bitRate, bitrate, para, verbose=True)

        if performance:
            r_, r_direction_ = env.Dis_update(r, r_direction)
            r = r_.copy()
            r_direction = r_direction_.copy()

            Rate_LLM = performance['user_rates']
            average_LLM = sum(Rate_LLM) / len(Rate_LLM)
            reward_LLM.append(average_LLM)

            for u in range(NumUE):
                if eposide >= CalEposide:
                    CDF_LLM[u] += Rate_LLM[u]

            bitrate = Rate_LLM.copy()

        # 打印流式并发统计
        scheduler._print_summary(verbose=True)

    # 计算最终指标
    if Eposide > CalEposide:
        for u in range(NumUE):
            CDF_LLM[u] = CDF_LLM[u] / (Eposide - CalEposide)

    JFI_LLM = sum(CDF_LLM) ** 2 / (len(CDF_LLM) * sum([x ** 2 for x in CDF_LLM]))

    # 绘制响应时间图表并打印统计
    if scheduler.response_times:
        print("\n" + "=" * 70)
        print("开始分析API响应时间...")
        print("=" * 70)

        # 绘制图表
        avg_time = scheduler.plot_response_times()

        # 打印详细统计
        scheduler.print_detailed_time_stats()

        print(f"\n✅ 最终平均API响应时间: {avg_time:.2f}秒")
    else:
        print("⚠️ 未收集到API响应时间数据")

    return CDF_LLM, JFI_LLM

# def LLM_run_stream_concurrent(para, streaming_config=None):
#     """流式并发版本的LLM运行函数
#
#     Args:
#         para: 公平性权重参数
#         streaming_config: 流式并发配置（可选）
#     """
#     global env, NumUE, scheduler, Eposide, CalEposide, reward_LLM
#
#     print(f"\n{'=' * 60}")
#     print(f"开始流式并发LLM调度 (参数: {para})")
#     print('=' * 60)
#
#     # 合并配置
#     final_streaming_config = {
#         # 并发控制参数
#         'max_concurrent': 3,
#
#         # 固定等待时间参数（毫秒）
#         'between_iterations_wait_ms': 200,  # 迭代间固定等待时间
#         'task_check_interval_ms': 10,  # 任务检查间隔
#         'queue_check_interval_ms': 50,  # 队列检查间隔
#
#         # 超时参数（秒）
#         'max_wait_time_per_iteration': 200,  # 每个迭代最大等待时间
#         'previous_iteration_wait_time': 200,  # 等待前一个迭代的最长时间
#         'result_queue_timeout': 5.0,  # 结果队列超时时间
#         'stream_timeout': 200,  # 流式请求超时时间
#         'task_completion_timeout': 200,  # 任务完成超时时间
#
#         # 行为控制参数
#         'wait_for_previous_iteration': True,  # 是否等待前一个迭代完成
#         'enable_early_trigger': True,  # 是否启用早期触发
#         'early_trigger_threshold_ms': 500,  # 早期触发阈值
#
#         # 间隔参数（毫秒）
#         'min_iteration_interval_ms': 50,  # 最小迭代间隔
#         'max_iteration_interval_ms': 500,  # 最大迭代间隔
#         'default_iteration_interval_ms': 100,  # 默认迭代间隔
#     }
#
#     # 更新用户自定义配置
#     if streaming_config:
#         final_streaming_config.update(streaming_config)
#
#     # 使用流式并发调度器
#
#     scheduler.initialize_system()
#
#     # 启动流式并发处理
#     start_time = time.time()
#     success = scheduler.start_stream_concurrent(env, Eposide, para)
#
#     if not success:
#         print("流式并发启动失败")
#         return None, None
#
#     # 等待处理完成
#     max_wait_time = Eposide * final_streaming_config['max_wait_time_per_iteration']
#     wait_start = time.time()
#
#     while (len(scheduler.completed_results) < Eposide and
#            time.time() - wait_start < max_wait_time):
#         # 使用固定等待时间检查
#         check_interval = final_streaming_config['queue_check_interval_ms'] / 1000.0
#         time.sleep(min(check_interval, 1.0))
#
#         # 打印进度
#         completed = len(scheduler.completed_results)
#         if completed % 5 == 0 or completed == Eposide:
#             elapsed = time.time() - wait_start
#             current_wait_ms = final_streaming_config['between_iterations_wait_ms']
#             print(f"进度: {completed}/{Eposide} (已运行{elapsed:.1f}s, 迭代等待: {current_wait_ms}ms)")
#
#     # 检查是否完成
#     completed = len(scheduler.completed_results)
#     if completed < Eposide:
#         print(f"警告: 仅完成 {completed}/{Eposide} 次迭代")
#
#     # 停止流式处理
#     scheduler.stop_streaming()
#
#     # 获取最终结果
#     CDF_LLM, JFI_LLM = scheduler.get_final_results(CalEposide, Eposide)
#
#     # 收集奖励历史
#     reward_LLM.clear()
#     for iteration, data in scheduler.completed_results.items():
#         if data.get('valid', False) and data.get('performance'):
#             Rate_LLM = data['performance']['user_rates']
#             average_LLM = sum(Rate_LLM) / len(Rate_LLM)
#             reward_LLM.append(average_LLM)
#
#     # 打印统计
#     scheduler._print_summary(verbose=True)
#
#     # 更新全局统计
#     if hasattr(scheduler, 'statistics'):
#         scheduler.statistics['inValid_runs'] = Eposide - sum(
#             1 for r in scheduler.completed_results.values()
#             if r.get('valid', False)
#         )
#
#     print(f"\n流式并发LLM调度完成 (参数: {para})")
#     print(f"JFI指数: {JFI_LLM:.4f}")
#     print('=' * 60)
#
#     return CDF_LLM, JFI_LLM





def LLM_run_QW(para):
    # step = 0
    r = env.r_init
    r_direction = env.r_direction_init
    CDF_LLM_QW = [0] * NumUE
    reward_LLM_QW.clear()
    bitrate = [0.0001] * env.NumUE

    schedulerQW.initialize_system()
    schedulerQW._reset_statistics()

    for eposide in range(Eposide):
        # 初始化状态
        In_bitRate = env.In_bitrate_cal(r)

        # bitrate_epo = bitrate.copy()
        # allocated_Bit = [0] * env.NumUE
        # average_bitRate = [0] * env.NumUE
        # actions_llm = [[0 for _ in range(env.NumUE)] for _ in range(env.NumRB)]

        performance = schedulerQW.run_simulation(eposide, Eposide, In_bitRate, bitrate, para)

        r_, r_direction_ = env.Dis_update(r, r_direction)

        r = r_.copy()
        r_direction = r_direction_.copy()
        Rate_LLM_QW = performance['user_rates']
        average_LLM_QW = sum(Rate_LLM_QW) / len(Rate_LLM_QW)
        reward_LLM_QW.append(average_LLM_QW)
        for u in range(NumUE):
            if eposide >= CalEposide:
                CDF_LLM_QW[u] += Rate_LLM_QW[u]
        bitrate = Rate_LLM_QW.copy()
    for u in range(NumUE):
        CDF_LLM_QW[u] = CDF_LLM_QW[u] / (Eposide - CalEposide)
    JFI_LLM_QW = sum(CDF_LLM_QW) ** 2 / (len(CDF_LLM_QW) * sum([x ** 2 for x in CDF_LLM_QW]))
    return CDF_LLM_QW, JFI_LLM_QW


def LLM_run_old(para):
    # step = 0
    r = env.r_init
    r_direction = env.r_direction_init
    CDF_LLM_old = [0] * NumUE
    reward_LLM_old.clear()
    bitrate = [0.0001] * env.NumUE

    schedulerold.initialize_system()
    schedulerold._reset_statistics()

    for eposide in range(Eposide):
        # 初始化状态
        In_bitRate = env.In_bitrate_cal(r)

        # bitrate_epo = bitrate.copy()
        # allocated_Bit = [0] * env.NumUE
        # average_bitRate = [0] * env.NumUE
        # actions_llm = [[0 for _ in range(env.NumUE)] for _ in range(env.NumRB)]

        performance = schedulerold.run_simulation(eposide, Eposide, In_bitRate, bitrate, para)

        r_, r_direction_ = env.Dis_update(r, r_direction)

        r = r_.copy()
        r_direction = r_direction_.copy()
        Rate_LLM_old = performance['user_rates']
        average_LLM_old = sum(Rate_LLM_old) / len(Rate_LLM_old)
        reward_LLM_old.append(average_LLM_old)
        for u in range(NumUE):
            if eposide >= CalEposide:
                CDF_LLM_old[u] += Rate_LLM_old[u]
        bitrate = Rate_LLM_old.copy()
    for u in range(NumUE):
        CDF_LLM_old[u] = CDF_LLM_old[u] / (Eposide - CalEposide)
    JFI_LLM_old = sum(CDF_LLM_old) ** 2 / (len(CDF_LLM_old) * sum([x ** 2 for x in CDF_LLM_old]))
    return CDF_LLM_old, JFI_LLM_old

def run():
    para = Label_X
    # para = [100]
    LLM_error_times = [0 for x in para]
    LLM_QW_error_times = [0 for x in para]
    LLM_old_error_times = [0 for x in para]

    for i in range(len(para)):
        print(f"\n{'=' * 50}")
        print(f"测试参数 para={para[i]}")
        print(f"{'=' * 50}")

        # CDF_MARL, fair_MARL= marl_run(para[i])
        # result_fair_MARL.append(fair_MARL)
        # for j,MARL in enumerate(MARLs):
        #     MARL.model_clear()
        # # rl_run()

        CDF_MARL_scma_4_2, fair_MARL_scma_4_2 = scma_run_4_2(df, dv, para[i])
        result_fair_MARL_scma_4_2.append(fair_MARL_scma_4_2)

        for j, MARL in enumerate(MARLs_scma):
            MARL.model_clear()
        #
        #
        # CDF_MARL_scma_2_1, fair_MARL_scma_2_1 = scma_run_2_1(2, 1,para[i])
        # result_fair_MARL_scma_2_1.append(fair_MARL_scma_2_1)
        #
        # for j,MARL in enumerate(MARLs_scma):
        #     MARL.model_clear()

        CDF_LLM_old,JFI_LLM_old = LLM_run_old(para[i])
        result_fair_LLM_old.append(JFI_LLM_old)
        LLM_old_error_times[i] = schedulerold.statistics['inValid_runs']


        print(f"\n开始流式并发LLM处理...")

        CDF_LLM, JFI_LLM = LLM_run(para[i])

        if CDF_LLM and JFI_LLM:
            result_fair_LLM.append(JFI_LLM)
            print(f"流式并发LLM完成 | JFI: {JFI_LLM:.4f}")
        else:
            print("流式并发LLM失败")
        LLM_error_times[i] = scheduler.statistics['inValid_runs']

        # CDF_LLM_QW,JFI_LLM_QW = LLM_run_QW(para[i])
        # result_fair_LLM_QW.append(JFI_LLM_QW)
        # LLM_QW_error_times[i] = schedulerQW.statistics['inValid_runs']

        # # CDF_MARL_scma_1_0 = scma_run(1, 0)
        print(f"\n开始PF算法处理...")
        CDF_PF = pf_run()
        print(f"\n开始MASR算法处理...")
        CDF_MASR_4_2 = MASR_run_4_2(df, dv)

        # plot_cost_7(CDF_PF, CDF_MARL_scma_4_2, CDF_LLM,CDF_LLM_QW, para[i])
        # plot_cost_7(CDF_PF, CDF_MARL_scma_4_2, CDF_LLM,CDF_MASR_4_2,para[i])
        #
        plot_cost_9( CDF_LLM,CDF_LLM_old, para[i])
        #
        # plot_cost_6(para[i])
        #
        plot_cost_10(para[i])

        # env.destroy()

    # plot_cost_8(result_fair_MARL_scma_4_2,result_fair_LLM)
    plot_cost_11(result_fair_LLM,result_fair_LLM_old,LLM_error_times, LLM_old_error_times)






if __name__ == '__main__':
    env = Maze()
    RL = DQN(env.n_features, env.n_actions)
    num_agents = env.NumRB
    MARLs = [MADQN(env.n_features, env.n_actions, num_agents) for _ in range(num_agents)]
    MARLs_scma = [MADQN_SCMA(env.n_features, env.n_actions, num_agents) for _ in range(num_agents)]

    scheduler = WirelessResourceScheduler(
        para=1,  # 公平性权重
        num_users=NumUE,  # 用户数
        num_channels=NumRB,  # 信道数
        max_user_channels=2,  # 用户最大信道数
        max_channel_users=3  # 信道最大用户数
    )

    schedulerQW = WirelessResourceSchedulerQW(
        para=1,  # 公平性权重
        num_users=NumUE,  # 用户数
        num_channels=NumRB,  # 信道数
        max_user_channels=2,  # 用户最大信道数
        max_channel_users=3  # 信道最大用户数
    )
    schedulerold = WirelessResourceSchedulerold(
        para=1,  # 公平性权重
        num_users=NumUE,  # 用户数
        num_channels=NumRB,  # 信道数
        max_user_channels=2,  # 用户最大信道数
        max_channel_users=3  # 信道最大用户数
    )

    PF = PF_alg()
    MASR = MASR_SCMA()
    env.after(run_loop, run)

    env.mainloop()

