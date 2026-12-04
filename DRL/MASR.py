

import math

import numpy as np

import videoRD
NumUE = 6
numRB = 4;
B=180000;
Power = 30;
timeRB = 0.001;
Tc = 10;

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
        self.max_row = 3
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


    def MASR_update(self, rates, max_row, max_col):
        rates = np.asarray(rates, dtype=float)
        expected_shape = (self.N_RB, self.N_ue)
        if rates.shape != expected_shape:
            raise ValueError(f"Expected RB-by-user rates with shape {expected_shape}")
        if max_row < 1 or max_col < 1:
            raise ValueError("SCMA allocation limits must be positive")

        allocation = np.zeros(expected_shape, dtype=int)
        remaining_users = set(range(self.N_ue))

        while remaining_users:
            available_rbs = np.flatnonzero(
                allocation.sum(axis=1) < max_row
            )
            if available_rbs.size == 0:
                break

            user_scores = {}
            for user_index in remaining_users:
                best_rbs = sorted(
                    available_rbs,
                    key=lambda rb_index: rates[rb_index, user_index],
                    reverse=True,
                )[:max_col]
                user_scores[user_index] = sum(
                    rates[rb_index, user_index] for rb_index in best_rbs
                )

            selected_user = max(user_scores, key=user_scores.get)
            best_rbs = sorted(
                available_rbs,
                key=lambda rb_index: rates[rb_index, selected_user],
                reverse=True,
            )[:max_col]
            allocation[best_rbs, selected_user] = 1
            remaining_users.remove(selected_user)

        return allocation


