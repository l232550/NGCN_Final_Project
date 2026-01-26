from keras import layers, Model, Input
from tensorflow.keras.optimizers import RMSprop, Adam
import numpy as np
import matplotlib.pyplot as plt
import math
import tensorflow as tf
import torch
import videoRD
import heapq
from collections import defaultdict

numUE = 6
numRB = 4;
B=180000;
Power = 38;
timeRB = 0.001;
Tc = 10;
output_shape = numUE

class MADQN_SCMA:
    def __init__(self, n_features, n_actions, n_agents):
        self.n_features = n_features
        self.n_actions = n_actions
        self.n_agents = n_agents
        # 算法超参数设置
        self.lr = 0.01
        self.gamma = 0.9
        self.replace_target_iter = 300
        self.memory_size = 8000
        self.batch_size = 256
        self.epsilon_max = 0.99
        self.epsilon_increment = 0.001  # 不断减小随机选择的概率
        self.epsilon = 0 if self.epsilon_increment is not None else self.epsilon_max

        self.learn_step_counter = 0
        # 记忆[s,a,r,s_]：根据提议s长度为2，a长度为1，r长度为1，故总长度为2*2+1+1
        self.memory = np.zeros((self.memory_size, n_features*2+2*numUE))

        # 初始化两个网络模型
        self.model_eval = self.create_eval(n_actions, n_features)
        self.model_target = self.create_target(n_actions, n_features)
        self.model_eval.compile(optimizer=RMSprop(learning_rate=self.lr), loss='mse')
        # self.model_eval.compile(optimizer=adam(lr=self.lr), loss='mae')
        # 记录mse(TD_error)
        self.cost_his = []
        self.isPre = False
        self.Arate =  [0] *numUE
        self.bitrate_init = [0.0001] *numUE
        self.out_shape = numRB

    def create_eval(self, n_actions, n_features):
        # print((n_features,))

        # input_tensor = Input(shape=(n_features,))
        # x = layers.Dense(512, activation='relu')(input_tensor)
        # x = layers.Dense(512, activation='relu')(x)

        input_tensor = Input(shape=(n_features,))
        x = layers.Dense(1024, activation='relu')(input_tensor)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)

        output_tensor = layers.Dense(output_shape, activation='linear', name='predictions')(x)

        model = Model(input_tensor, output_tensor)
        model.summary()
        return model

    def create_target(self, n_actions, n_features):
        # input_tensor = Input(shape=(n_features,))
        # x = layers.Dense(512, activation='relu', trainable=False)(input_tensor)
        # x = layers.Dense(512, activation='relu', trainable=False)(x)

        input_tensor = Input(shape=(n_features,))
        x = layers.Dense(1024, activation='relu')(input_tensor)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)

        output_tensor = layers.Dense(output_shape, activation='linear', name='predictions')(x)

        model = Model(input_tensor, output_tensor)
        model.summary()
        return model

    def model_clear(self):
        for layer in self.model_eval.layers:
            if hasattr(layer, 'kernel_initializer'):
                layer.kernel.assign(layer.kernel_initializer(layer.kernel.shape))
            if hasattr(layer, 'bias_initializer'):
                layer.bias.assign(layer.bias_initializer(layer.bias.shape))

        for layer in self.model_target.layers:
            if hasattr(layer, 'kernel_initializer'):
                layer.kernel.assign(layer.kernel_initializer(layer.kernel.shape))
            if hasattr(layer, 'bias_initializer'):
                layer.bias.assign(layer.bias_initializer(layer.bias.shape))



    def store_transition(self, l,b, a, r, l_,b_):
        # 存储第一条初始化
        if not hasattr(self, 'memory_counter'):
            self.memory_counter = 0

        transition = np.hstack((l,b, a, r, l_,b_))  # 水平叠加,例如:np.hstack(([1,2],[3,4],[5,6])) => array(1 2 3 4 5 6)
        index = self.memory_counter % self.memory_size  # 后续经历覆盖老经历
        self.memory[index, :] = transition
        self.memory_counter += 1




    def choose_action(self, In_bitRate,bitrate):
        observation = np.hstack((In_bitRate,bitrate))


        # 使用numpy.transpose()函数进行转置
        # observation_T = observation.T
        # observation_torch = tf.convert_to_tensor(observation, dtype=tf.float32)
        observation_torch = torch.from_numpy(observation)
        # observation_torch_T = observation_torch.view(1,40)
        observation_torch_T = observation_torch.view(1, 2*numUE)
        # print(observation_torch)
        # print(self.model_eval.input)
        if np.random.uniform() < self.epsilon:
            action_value = self.model_eval.predict(observation_torch_T)
            action = np.argmax(action_value)  # 0，1，2，3表示动作
        else:
            action = np.random.randint(0, self.n_actions)

        return action



    def choose_action_scma(self, In_bitRate,bitrate):
        observation = np.hstack((In_bitRate,bitrate))


        # 使用numpy.transpose()函数进行转置
        # observation_T = observation.T
        # observation_torch = tf.convert_to_tensor(observation, dtype=tf.float32)
        observation_torch = torch.from_numpy(observation)
        # observation_torch_T = observation_torch.view(1,40)
        observation_torch_T = observation_torch.view(1, 2*numUE)

        if np.random.uniform() < self.epsilon:
            action_value = self.model_eval.predict(observation_torch_T)
        else:
            X = np.random.uniform(0, max(In_bitRate), size=2*numUE)
            observation_torch_X = torch.from_numpy(X)
            observation_torch_XT = observation_torch_X.view(1, 2*numUE)
            action_value = self.model_eval.predict(observation_torch_XT)

        return action_value.flatten().tolist()


    def _replace_target_params(self):
        for eval_layer, target_layer in zip(self.model_eval.layers, self.model_target.layers):
            target_layer.set_weights(eval_layer.get_weights())

   

    def greedy_cal(self, channel_gains, L, W, max_users_per_subcarrier=3, max_subcarriers_per_user=2):
        """
            迭代版L-W贪婪算法（确保尽可能满足所有约束条件）

            参数:
            channel_gains: 子载波×用户的二维列表
            L: 主要候选数 + 次要候选数
            W: 次要候选数（主要候选数 = L - W）
            max_users_per_subcarrier: 每个子载波最多分配给i个用户 (d_j)
            max_subcarriers_per_user: 每个用户最多分配到j个子载波 (d_v)
            max_iterations: 最大迭代次数（防止无限循环）

            返回:
            allocation_matrix: 分配矩阵（1表示分配）
            """
        N = len(channel_gains)  # 子载波数
        K = len(channel_gains[0]) if N > 0 else 0  # 用户数
        max_iterations = 100

        allocation = [[0 for _ in range(K)] for _ in range(N)]
        user_counts = [0] * K
        subcarrier_counts = [0] * N
        changed = True
        iteration = 0

        while changed and iteration < max_iterations:
            iteration += 1
            changed = False

            for n in range(N):  # 遍历所有子载波
                # 如果子载波已满，跳过
                if subcarrier_counts[n] >= max_users_per_subcarrier:
                    continue

                # 阶段1：选择前L-W个最佳用户（主要候选）
                primary_candidates = []
                for k in range(K):
                    if (user_counts[k] < max_subcarriers_per_user and
                            allocation[n][k] == 0):  # 未分配且用户未满
                        primary_candidates.append((channel_gains[n][k], k))
                # 按增益降序排序
                primary_candidates.sort(reverse=True, key=lambda x: x[0])

                # 分配主要候选
                for gain, k in primary_candidates[:max(0, L - W)]:
                    if subcarrier_counts[n] < max_users_per_subcarrier:
                        allocation[n][k] = 1
                        user_counts[k] += 1
                        subcarrier_counts[n] += 1
                        changed = True

                # 阶段2：选择接下来的W个候选（次要候选）
                secondary_candidates = []
                for k in range(K):
                    if (user_counts[k] < max_subcarriers_per_user and
                            allocation[n][k] == 0):  # 未分配且用户未满
                        secondary_candidates.append((channel_gains[n][k], k))
                # 按增益降序排序
                secondary_candidates.sort(reverse=True, key=lambda x: x[0])

                # 处理次要候选
                for gain, k in secondary_candidates[:W]:
                    if subcarrier_counts[n] >= max_users_per_subcarrier:
                        # 找出当前子载波上最低增益的已分配用户
                        allocated_users = [u for u in range(K) if allocation[n][u] == 1]
                        if allocated_users:
                            min_gain_user = min(allocated_users, key=lambda u: channel_gains[n][u])
                            if channel_gains[n][k] > channel_gains[n][min_gain_user]:
                                # 执行替换
                                allocation[n][min_gain_user] = 0
                                user_counts[min_gain_user] -= 1
                                allocation[n][k] = 1
                                user_counts[k] += 1
                                changed = True
                    else:
                        # 直接分配
                        if subcarrier_counts[n] < max_users_per_subcarrier:
                            allocation[n][k] = 1
                            user_counts[k] += 1
                            subcarrier_counts[n] += 1
                            changed = True

        # print("SCMA \n")
        # print(allocation)
        return allocation

    def greedy_cal_org(self, actions_scma, i, j):

        m, n = len(actions_scma), len(actions_scma[0])
        selected_matrix = [[0] * n for _ in range(m)]
        column_counts = [0] * n  # 记录每列已经选择的次数
        total_selected = [0] * m  # 记录每行已经选择的次数



        # 将所有元素放入最大堆（值为负数，因为 Python 的 heapq 是最小堆）
        max_heap = []
        for row in range(m):
            for col in range(n):
                # print(actions_scma[row][col].shape)
                # print(actions_scma[row][col])
                heapq.heappush(max_heap, (-actions_scma[row][col], row, col))
                # print(max_heap)
        # 从堆中依次选择最大值
        while max_heap:
            value, row, col = heapq.heappop(max_heap)
            value = -value  # 恢复原始值

            # 检查是否满足列约束和行约束
            if column_counts[col] < j and total_selected[row] < i:
                selected_matrix[row][col] = value
                column_counts[col] += 1
                total_selected[row] += 1

        return selected_matrix




    def cal_reward(self, action, In_bitrate, bitrate, para):

        reward = [0] * numUE
        bitrate_new = [0] * numUE
        reward_1 = [0] * numUE
        for i in range(numUE):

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

        for i in range(numUE):
            if i == action:
                reward_2[i] = reward_fair_y - reward_fair_x;
            else:
                reward_2[i] = 0;
                # bitrate_new[i] = bitrate[i]

        reward = [ x + para *y for x, y in zip(reward_1, reward_2)]
        # reward = bitrate
        return reward

    


    def learn(self,para):
        if self.memory_counter > self.memory_size:
            sample_index = np.random.choice(self.memory_size, size=self.batch_size)
        else:
            sample_index = np.random.choice(self.memory_counter, size=self.batch_size)
        eval_act_index = [0]*self.batch_size
        batch_memory = self.memory[sample_index, :]
        # shuffle
        q_next = batch_memory[:, -self.n_features:]
        # q_next_value = self.cal_reward_tensor(q_next, self.model_target.predict(q_next),para)
        q_next_value = self.model_target.predict(q_next)

        q_eval = batch_memory[:, :self.n_features]
        # q_eval_value = self.cal_reward_tensor(q_eval, self.model_eval.predict(q_eval),para)
        q_eval_value = self.model_eval.predict(q_eval)

        q_target_value = q_eval_value.copy()  # array不需要deepcopy

        batch_index = np.arange(self.batch_size, dtype=np.int32)
        eval_act = batch_memory[:, self.n_features:self.n_features+numUE].astype(int)

        # eval_act_index[batch_index] = np.argmax(eval_act[:batch_index])
        for m in range(self.batch_size):
            eval_act_index[m] = np.argmax(eval_act[m])

        reward = batch_memory[:, self.n_features+numUE:self.n_features + 2*numUE]
        # 为了方便矩阵相减，q_target - q_eval， 它们的最大q值要放在同一个矩阵位置
        for m in range(self.batch_size):
            max_value = np.max(q_next_value[m])
            q_target_value[m] =reward[m] +  self.gamma * max_value

        # q_target_value =reward +  self.gamma * np.max(q_next_value, axis=1)

        if self.learn_step_counter % self.replace_target_iter == 0:
            # 每隔若干步学习一次
            self._replace_target_params()

        cost = self.model_eval.train_on_batch(batch_memory[:, :self.n_features], q_target_value)
        self.cost_his.append(cost)

        self.epsilon = self.epsilon + self.epsilon_increment if self.epsilon < self.epsilon_max else self.epsilon_max
        self.learn_step_counter += 1


    def step(self, action, In_bitrate, bitrate, para):

        #     reward = [0] * numUE
        #     bitrate_new = [0] * numUE

        bitrate_new = bitrate.copy()

        reward = self.cal_reward(action, In_bitrate, bitrate_new, para)

        return reward, bitrate

    def step_test(self, action, In_bitrate, bitrate,para):

        bitrate_new = bitrate.copy()

        reward = self.cal_reward(action, In_bitrate, bitrate_new, para)

        return reward, bitrate


    def plot_cost(self):

        # plt.plot(np.arange(len(self.cost_his)), self.cost_his)
        cost_that = self.cost_his[100:]
        plt.plot(np.arange(len(cost_that)), cost_that)
        plt.ylabel('mse')
        plt.xlabel('training steps')
        plt.show()
