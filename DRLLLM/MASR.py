

import math

import numpy as np

import videoRD
NumUE = 6
numRB = 4
B=180000;
Power = 38;
timeRB = 0.001;
Tc = 10;
df = 3;
dv = 2;


class MASR_SCMA:
    def __init__(self):
        # self.n_features = n_features
        # self.n_actions = n_actions
        # # 算法超参数设置
        # self.lr = 0.01
        # self.gamma = 0.9
        # self.replace_target_iter = 300
        # self.memory_size = 5000
        # self.batch_size = 60
        # self.epsilon_max = 0.99
        # self.epsilon_increment = 0.05  # 不断减小随机选择的概率
        # self.epsilon = 0 if self.epsilon_increment is not None else self.epsilon_max
        #
        # self.learn_step_counter = 0
        # # 记忆[s,a,r,s_]：根据提议s长度为2，a长度为1，r长度为1，故总长度为2*2+1+1
        # self.memory = np.zeros((self.memory_size, n_features*2+2))
        #
        # # 初始化两个网络模型
        # self.model_eval = self.create_eval(n_actions, n_features)
        # self.model_target = self.create_target(n_actions, n_features)
        # self.model_eval.compile(optimizer=RMSprop(lr=self.lr), loss='mse')
        # # 记录mse(TD_error)
        # self.cost_his = []

        #self.arlfa = 0.9;
        self.Tc = 10
        self.N_ue = NumUE
        self.N_RB = numRB
        self.Arate = np.zeros(NumUE)
        self.K_set = list(range(numRB))  # RB集合
        self.S_set = list(range(NumUE))  # 用户集合
        self.max_row = 7
        self.max_col = 2
    # def PF_update(self,loss):
    #
    #     allocated_RB = [0]*NumUE
    #     allocated_Bit = [0]*NumUE
    #     total_bit_for_PF =[0]*NumUE
    #     average_bitRate = [0]*NumUE
    #     bitrateRB = [0] * NumUE
    #     bitrate_PF = [0]*NumUE
    #     average_bitrate_ref = self.Arate
    #
    #     allocateddRB = 0
    #     SNR = [0]*NumUE
    #     for k in range(self.N_RB):
    #         maxLog = 0;
    #         index = 1;
    #         for m in range(self.N_ue):
    #             noise = 10.0 ** (-174.0 / 10.0) * B
    #             SNR[m] = 10.0 ** ((Power - loss[m]) / 10.0) / (noise * numRB)
    #             bitrateRB[m] = B * math.log((1 + SNR[m]),2) / 1000000
    #             average_bitrate_ref[m] = average_bitrate_ref[m] if average_bitrate_ref[m] > 0 else 0.01
    #             tmpValue = bitrateRB[m] / average_bitrate_ref[m]
    #             # tmpValue = bitrateRB[m]
    #             if (maxLog < tmpValue):
    #                 maxLog = tmpValue
    #                 index = m
    #                 continue
    #
    #
    #         allocated_RB[index] = allocated_RB[index] + 1;
    #         allocated_Bit[index] = allocated_Bit[index] + bitrateRB[index] * timeRB;
    #         total_bit_for_PF[index] = total_bit_for_PF[index] + bitrateRB[index] * timeRB;
    #         allocateddRB = allocateddRB + 1;
    #         # Arate(index) = arlfa * Arate(index) + (1 - arlfa) * bitrateRB;
    #         average_bitrate_ref[index] = (1 - 1 / Tc) * average_bitrate_ref[index] + bitrateRB[index]/ Tc;
    #
    #
    #     for i in range(self.N_ue):
    #         average_bitRate[i] = allocated_Bit[i] / timeRB;
    #         self.Arate[i] = (1 - 1 / Tc) * self.Arate[i] + average_bitRate[i] / Tc;
    #
    #     self.Arate = self.Arate


    def MASR_update(self,loss, max_row, max_col):

        NumUE = self.N_ue
        allocated_RB = [0] * NumUE
        allocated_Bit = [0] * NumUE
        total_bit_for_PF = [0] * NumUE
        average_bitRate = [0] * NumUE
        bitrateRB = [0] * NumUE
        bitrate_PF = [0] * NumUE
        average_bitrate_ref = self.Arate
        bitrate_ref = [0.01] * NumUE
        SNR = [0] * NumUE

        # 步骤1: 初始化
        K_set = self.K_set.copy()
        S_set = self.S_set.copy()

        # 初始化最优因子图矩阵 (全0矩阵)
        F_star = np.zeros((self.N_RB, self.N_ue), dtype=int)

        for m in range(self.N_ue):
            noise = 10.0 ** (-174.0 / 10.0) * B
            SNR[m] = 10.0 ** ((Power - loss[m]) / 10.0) / (noise * numRB)
            bitrate_ref[m] = B * math.log((1 + SNR[m]), 2) / 1000000

        # 复制速率矩阵用于算法
        bitrate_hat = bitrate_ref.copy()

        print("初始化完成")

        # 步骤2: 主循环
        for iteration in range(self.N_ue):
            if not S_set:
                break

            # 步骤3-6: 计算每个用户的N个最佳RB的速率和
            r = np.zeros(len(S_set))

            for i, user_idx in enumerate(S_set):
                # 获取该用户在所有RB上的速率
                user_rates = bitrate_hat[user_idx]

                # 选择N个最佳RB的速率和
                r[i] = max_row * user_rates

            # 步骤7: 选择具有最大和的用户
            m_idx = np.argmax(r)
            m = S_set[m_idx]  # 选择的用户索引

            print(f"迭代 {iteration + 1}: 选择用户 {m}, 速率和 = {r[m_idx]:.4f}")

            # 步骤8-17: 为该用户分配N个RB
            allocated_count = 0
            k = 0

            # 修复索引越界错误
            while allocated_count < max_col and k < self.N_RB:  # 添加 k < self.N_RB 条件
                if F_star[k, m] == 1:
                    k += 1
                    continue  # 跳过已经分配的RB

                # 检查该RB是否还可以分配更多用户
                if np.sum(F_star[k, :]) < max_row:
                    F_star[k, m] = 1
                    allocated_count += 1
                    print(f"  分配RB {k} 给用户 {m}")
                # 无论是否分配成功，都移动到下一个RB
                k += 1

            # 如果无法分配足够的RB，报错
            if allocated_count < max_col:
                print(f"警告: 用户 {m} 只分配了 {allocated_count} 个RB，需要 {max_col} 个")

            # 步骤19: 从用户集合中移除该用户
            S_set.remove(m)

            # 步骤20: 更新速率矩阵（由于干扰简化，这里不需要更新干扰）
            # 对于剩余用户，保持原来的速率计算

        # 计算总分配比特数
        for i in range(self.N_RB):
            for j in range(self.N_ue):
                if F_star[i][j] != 0:
                    allocated_Bit[j] = allocated_Bit[j] + bitrate_hat[j] * timeRB

        # 更新平均比特率
        for m in range(self.N_ue):
            average_bitRate[m] = allocated_Bit[m] / timeRB
            average_bitrate_ref[m] = (1 - 1 / Tc) * average_bitrate_ref[m] + average_bitRate[m] / Tc

        self.Arate = average_bitrate_ref


