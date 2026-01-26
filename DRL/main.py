from maze_env import Maze
from RL_brain import MADQN
from RL_brain_SCMA import MADQN_SCMA
from RL_brain_all_allo import DQN
from PF_algorithm import PF_alg
from keras.utils import to_categorical
import videoRD
import matplotlib.pyplot as plt
import numpy as np
import logging
from MASR import MASR_SCMA

Eposide = 2500
run_loop = 10
NumUE = 6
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
# para = [1,10,20,50,80,100]
# para = [1,10,100]
para = [50.01,50.02,50.03,50.04,50.05]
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

    pic_name = "/home/zmc/PF_and_MARL_" + str(para) + ".pdf"

    plt.savefig(pic_name, format='pdf')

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


    pic_name = "/home/zmc/MARL_and_MARL_SCMA_" + str(para) + ".pdf"

    plt.savefig(pic_name, format='pdf')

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

    pic_name = "/home/zmc/CDF_" + str(para) + ".pdf"

    plt.savefig(pic_name, format='pdf')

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
    plt.savefig("/home/zmc/Jains_fairness_1.pdf", format='pdf')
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
    plt.savefig("/home/zmc/Jains_fairness_2.pdf", format='pdf')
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
    #step = 0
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

            reward,bitrate_epo_ = MARL.step(actions[i], In_bitRate_, bitrate_epo,para)
            # 记忆库存储（s,a,r,s_)

            logger.debug(str(eposide) + ":"+" RB Seq: " + str(i) + " action value " + str(actions[i]) + " reward value " + str(reward))
            MARL.store_transition(In_bitRate,bitrate_epo,action_userIndex,reward,In_bitRate_,bitrate_epo_)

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
        # print("SCMA \n")
        # print(bitrate)
            # bitrate_value = sum(bitrate_RD) / len(bitrate_RD)
        bitrate_value = sum(bitrate) / len(bitrate)
        reward_MARL.append(bitrate_value)


    for u in range(NumUE):
        CDF_MARL[u] = CDF_MARL[u]/(Eposide-CalEposide)

    JFI_MARL = sum(CDF_MARL) ** 2 / (len(CDF_MARL) * sum([x ** 2 for x in CDF_MARL]))

    return CDF_MARL, JFI_MARL


def scma_run_2_1(max_row, max_col,para):
    #step = 0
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

            reward,bitrate_epo_ = MARL_scma.step(actions[i], In_bitRate_, bitrate_epo,para)
            # 记忆库存储（s,a,r,s_)
            MARL_scma.store_transition(In_bitRate,bitrate_epo,action_userIndex,reward,In_bitRate_,bitrate_epo_)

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
        print(bitrate)
        # bitrate_value = sum(bitrate_RD) / len(bitrate_RD)
        bitrate_value = sum(bitrate) / len(bitrate)

        reward_MARL_scma_2_1.append(bitrate_value)


    for u in range(NumUE):
        CDF_MARL_scma[u] = CDF_MARL_scma[u]/(Eposide-CalEposide)
    JFI_MARL = sum(CDF_MARL_scma) ** 2 / (len(CDF_MARL_scma) * sum([x ** 2 for x in CDF_MARL_scma]))
    return CDF_MARL_scma,JFI_MARL




def scma_run_4_2(max_row, max_col,para):
    #step = 0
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

            reward,bitrate_epo_ = MARL_scma.step(actions[i], In_bitRate_, bitrate_epo,para)
            # 记忆库存储（s,a,r,s_)
            MARL_scma.store_transition(In_bitRate,bitrate_epo,action_userIndex,reward,In_bitRate_,bitrate_epo_)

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

        reward_MARL_scma_4_2.append(bitrate_value)

    print(bitrate)
    for u in range(NumUE):
        CDF_MARL_scma[u] = CDF_MARL_scma[u]/(Eposide-CalEposide)
    JFI_MARL = sum(CDF_MARL_scma) ** 2 / (len(CDF_MARL_scma) * sum([x ** 2 for x in CDF_MARL_scma]))
    return CDF_MARL_scma,JFI_MARL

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
        CDF_PF[u] = CDF_PF[u]/(Eposide-CalEposide)
    JFI_PF = sum(CDF_PF) ** 2 / (len(CDF_PF) * sum([x ** 2 for x in CDF_PF]))
    return CDF_PF, JFI_PF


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
        MASR.MASR_update(Loss_MASR,max_row, max_col)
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



    for i in range(len(para)):


        CDF_MARL, fair_MARL= marl_run(para[i])
        result_fair_MARL.append(fair_MARL)
        for j,MARL in enumerate(MARLs):
            MARL.model_clear()
        # rl_run()
        CDF_MARL_scma_4_2, fair_MARL_scma_4_2 = scma_run_4_2(3, 2,para[i])
        result_fair_MARL_scma_4_2.append(fair_MARL_scma_4_2)

        for j,MARL in enumerate(MARLs_scma):
            MARL.model_clear()


        CDF_MARL_scma_2_1, fair_MARL_scma_2_1 = scma_run_2_1(2, 1,para[i])
        result_fair_MARL_scma_2_1.append(fair_MARL_scma_2_1)

        for j,MARL in enumerate(MARLs_scma):
            MARL.model_clear()

        # CDF_MARL_scma_1_0 = scma_run(1, 0)
        CDF_PF , fair_PF = pf_run()
        result_fair_PF.append(fair_PF)

        CDF_MASR_4_2, fair_MASR_4_2 = MASR_run_4_2(df, dv)
        result_fair_MASR_4_2.append(fair_MASR_4_2)


        plot_cost_1(para[i])
        plot_cost_2(para[i])
        # plot_cost_3(CDF_PF, CDF_MARL)
        # plot_cost_7(CDF_PF, CDF_MASR_4_2)
        plot_cost_3(CDF_PF,CDF_MARL , CDF_MARL_scma_4_2,CDF_MARL_scma_2_1,CDF_MASR_4_2, para[i])
        # plot_cost_6(CDF_PF,CDF_MARL , CDF_MARL_scma_4_2,CDF_MARL_scma_2_1, para[i])
        # plot_cost_3(CDF_PF, CDF_MARL, CDF_MARL_scma_4_2,  para[i])

        # env.destroy()

    plot_cost_4(result_fair_MARL,result_fair_MARL_scma_4_2,result_fair_MARL_scma_2_1, result_fair_PF, result_fair_MASR_4_2)
    plot_cost_5(result_fair_MARL,result_fair_MARL_scma_4_2,result_fair_MARL_scma_2_1)

    # plot_cost_4(result_fair_MARL,result_fair_MARL_scma_4_2)
    # plot_cost_5(result_fair_MARL,result_fair_MARL_scma_4_2)

if __name__ == '__main__':

    env = Maze()
    RL = DQN(env.n_features, env.n_actions)
    num_agents = env.NumRB
    MARLs = [MADQN(env.n_features, env.n_actions, num_agents) for _ in range(num_agents)]
    MARLs_scma = [MADQN_SCMA(env.n_features, env.n_actions, num_agents) for _ in range(num_agents)]

    PF = PF_alg()
    MASR = MASR_SCMA()
    env.after(run_loop, run)

    env.mainloop()
