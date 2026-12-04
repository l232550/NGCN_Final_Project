from keras import layers, Model, Input
from tensorflow.keras.optimizers import RMSprop, Adam
import numpy as np
import matplotlib.pyplot as plt
import math
import videoRD
import heapq


numUE = 6
numRB = 4;
B=180000;
Power = 30;
timeRB = 0.001;
Tc = 10;
output_shape = numUE


def build_q_targets(q_values, next_q_values, action_indices, rewards, gamma):
    targets = q_values.copy()
    actions = np.asarray(action_indices)
    if actions.ndim == 1:
        batch_indices = np.arange(len(actions))
        targets[batch_indices, actions] = (
            rewards[batch_indices, actions]
            + gamma * np.max(next_q_values, axis=1)
        )
    elif actions.shape == q_values.shape:
        if not np.all(np.isin(actions, (0, 1))):
            raise ValueError("Action masks must contain only 0 or 1")
        action_mask = actions.astype(bool)
        updated_targets = (
            rewards + gamma * np.max(next_q_values, axis=1, keepdims=True)
        )
        targets[action_mask] = updated_targets[action_mask]
    else:
        raise ValueError("Actions must be indices or a Q-value-shaped binary mask")
    return targets


def build_observation(channel_rates, average_rates):
    channel_rates = np.asarray(channel_rates, dtype=np.float32).reshape(-1)
    average_rates = np.asarray(average_rates, dtype=np.float32).reshape(-1)
    return np.concatenate((channel_rates, average_rates))


def rate_for_action(channel_rates, user_index, rb_index=None):
    channel_rates = np.asarray(channel_rates, dtype=float)
    if channel_rates.ndim == 1:
        return float(channel_rates[user_index])
    if channel_rates.ndim == 2:
        if rb_index is None:
            return float(channel_rates[:, user_index].sum())
        return float(channel_rates[rb_index, user_index])
    raise ValueError("Channel rates must be a user vector or RB-by-user matrix")


def action_mask(action, user_count):
    action = np.asarray(action)
    if action.ndim == 0:
        user_index = int(action)
        if user_index < 0 or user_index >= user_count:
            raise ValueError("Action user index is out of range")
        mask = np.zeros(user_count, dtype=bool)
        mask[user_index] = True
        return mask
    if action.shape != (user_count,) or not np.all(np.isin(action, (0, 1))):
        raise ValueError("Action must be a user index or a binary user mask")
    return action.astype(bool)


def jain_index(rates):
    rates = np.asarray(rates, dtype=float)
    denominator = len(rates) * np.square(rates).sum()
    if denominator == 0:
        return 0.0
    return float(rates.sum() ** 2 / denominator)


class MADQN:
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
        return model

    # def store_transition(self, s, a, r, s_):
    #     # 存储第一条初始化
    #     if not hasattr(self, 'memory_counter'):
    #         self.memory_counter = 0
    #
    #     transition = np.hstack((s, [a, r], s_))  # 水平叠加,例如:np.hstack(([1,2],[3,4],[5,6])) => array(1 2 3 4 5 6)
    #     index = self.memory_counter % self.memory_size  # 后续经历覆盖老经历
    #     self.memory[index, :] = transition
    #     self.memory_counter += 1
    def model_clear(self):
        for layer in self.model_eval.layers:
            if hasattr(layer, 'kernel_initializer'):
                layer.kernel.assign(layer.kernel_initializer(layer.kernel.shape))
            if hasattr(layer, 'bias_initializer'):
                layer.bias.assign(layer.bias_initializer(layer.bias.shape))

        self.memory.fill(0)
        self.memory_counter = 0
        self.learn_step_counter = 0
        self.epsilon = 0 if self.epsilon_increment is not None else self.epsilon_max
        self.cost_his.clear()
        self.model_eval.compile(optimizer=RMSprop(learning_rate=self.lr), loss='mse')

        for layer in self.model_target.layers:
            if hasattr(layer, 'kernel_initializer'):
                layer.kernel.assign(layer.kernel_initializer(layer.kernel.shape))
            if hasattr(layer, 'bias_initializer'):
                layer.bias.assign(layer.bias_initializer(layer.bias.shape))

    def store_transition(self, l,b, a, r, l_,b_):
        # 存储第一条初始化
        if not hasattr(self, 'memory_counter'):
            self.memory_counter = 0

        transition = np.hstack(
            (build_observation(l, b), a, r, build_observation(l_, b_))
        )
        index = self.memory_counter % self.memory_size  # 后续经历覆盖老经历
        self.memory[index, :] = transition
        self.memory_counter += 1


    # def choose_action(self, observation):
    #     observation = observation[np.newaxis, :]
    #     if np.random.uniform() < self.epsilon:
    #         action_value = self.model_eval.predict(observation)
    #         action = np.argmax(action_value)  # 0，1，2，3表示动作
    #     else:
    #         action = np.random.randint(0, self.n_actions)
    #     return action

    def choose_action(self, In_bitRate,bitrate):
        observation = build_observation(In_bitRate, bitrate)[np.newaxis, :]
        # print(self.model_eval.input)
        if np.random.uniform() < self.epsilon:
            action_value = self.model_eval(observation, training=False).numpy()
            action = np.argmax(action_value)  # 0，1，2，3表示动作
        else:
            action = np.random.randint(0, self.n_actions)

        return action


    def choose_action_result(self, In_bitRate,bitrate):
        observation = build_observation(In_bitRate, bitrate)[np.newaxis, :]

        if np.random.uniform() < self.epsilon:
            action_value = self.model_eval(observation, training=False).numpy()
        else:
            X = np.random.uniform(0, np.max(In_bitRate), size=self.n_features)
            observation_X = np.asarray(X, dtype=np.float32)[np.newaxis, :]
            action_value = self.model_eval(observation_X, training=False).numpy()

        return action_value.flatten().tolist()


    def _replace_target_params(self):
        for eval_layer, target_layer in zip(self.model_eval.layers, self.model_target.layers):
            target_layer.set_weights(eval_layer.get_weights())



    # def cal_reward(self, action, In_bitrate, bitrate):
    #
    #     reward = [0] * numUE
    #     bitrate_new = [0] * numUE
    #     for i in range(numUE):
    #
    #
    #         if i == action:
    #             bitrate_new[i] = (1 - 1 / Tc) * bitrate[i] + In_bitrate[i]/Tc;
    #         else:
    #             # bitrate_new[i] = (1 - 1 / Tc) * bitrate[i]
    #             bitrate_new[i] =  bitrate[i]
    #
    #         reward[i] = videoRD.video_RD_value(bitrate_new[i],i) - videoRD.video_RD_value(bitrate[i],i)
    #
    #         # reward[i]=videoRD.video_RD_value(bitrate_new[i],i)
    #
    #     return reward

    def greedy_cal(self, actions_scma, i, j):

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
                selected_matrix[row][col] = 1
                column_counts[col] += 1
                total_selected[row] += 1
        # print(selected_matrix)
        return selected_matrix


    def cal_reward(
        self, action, In_bitrate, bitrate, para, rb_index=None,
        fairness_index=None,
    ):
        selected_users = action_mask(action, len(bitrate))
        rates = np.asarray(In_bitrate, dtype=float)
        if rates.ndim == 1:
            instantaneous_rates = rates
        elif rates.ndim == 2:
            instantaneous_rates = (
                rates.sum(axis=0) if rb_index is None else rates[rb_index]
            )
        else:
            raise ValueError("Channel rates must be a user vector or RB-by-user matrix")
        if instantaneous_rates.shape != selected_users.shape:
            raise ValueError("Action mask and channel-rate user dimensions must match")

        if fairness_index is None:
            next_average = (1 - 1 / Tc) * np.asarray(bitrate, dtype=float)
            next_average[selected_users] += instantaneous_rates[selected_users] / Tc
            fairness_index = jain_index(next_average)

        reward = np.zeros(len(selected_users))
        reward[selected_users] = (
            instantaneous_rates[selected_users] + para * fairness_index
        )
        return reward.tolist()

    # def cal_reward_tensor(self, q_bitrate, q_value,para):
    #     n_features = numUE
    #     reward = np.zeros((self.batch_size,numUE))
    #     action = [0]*self.batch_size
    #     In_biterate = q_bitrate[:, :n_features]
    #
    #     bitrate = q_bitrate[:, n_features:n_features*2]
    #
    #     for m in range(self.batch_size):
    #         action[m] = np.argmax(q_value[m])  # 0，1，2，3表示动作
    #         reward[m] = self.cal_reward(action[m], In_biterate[m], bitrate[m],para)
    #
    #     return reward

    def learn(self,para):
        if self.memory_counter > self.memory_size:
            sample_index = np.random.choice(self.memory_size, size=self.batch_size)
        else:
            sample_index = np.random.choice(self.memory_counter, size=self.batch_size)
        batch_memory = self.memory[sample_index, :]
        # shuffle
        q_next = batch_memory[:, -self.n_features:]
        # q_next_value = self.cal_reward_tensor(q_next, self.model_target.predict(q_next),para)
        q_next_value = self.model_target(q_next, training=False).numpy()

        q_eval = batch_memory[:, :self.n_features]
        # q_eval_value = self.cal_reward_tensor(q_eval, self.model_eval.predict(q_eval),para)
        q_eval_value = self.model_eval(q_eval, training=False).numpy()

        q_target_value = q_eval_value.copy()  # array不需要deepcopy

        eval_act = batch_memory[:, self.n_features:self.n_features+numUE].astype(int)
        reward = batch_memory[:, self.n_features+numUE:self.n_features + 2*numUE]
        q_target_value = build_q_targets(
            q_eval_value, q_next_value, eval_act, reward, self.gamma
        )

        # q_target_value =reward +  self.gamma * np.max(q_next_value, axis=1)

        if self.learn_step_counter % self.replace_target_iter == 0:
            # 每隔若干步学习一次
            self._replace_target_params()

        cost = self.model_eval.train_on_batch(batch_memory[:, :self.n_features], q_target_value)
        self.cost_his.append(cost)

        self.epsilon = self.epsilon + self.epsilon_increment if self.epsilon < self.epsilon_max else self.epsilon_max
        self.learn_step_counter += 1



    def step(
        self, action, In_bitrate, bitrate, para, rb_index=None,
        fairness_index=None, next_average_rates=None,
    ):

        #     reward = [0] * numUE
        #     bitrate_new = [0] * numUE

        bitrate_new = bitrate.copy()

        reward = self.cal_reward(
            action, In_bitrate, bitrate_new, para, rb_index, fairness_index
        )

        next_bitrate = (
            np.asarray(next_average_rates, dtype=float).copy()
            if next_average_rates is not None
            else bitrate
        )
        return reward, next_bitrate


    def step_test(
        self, action, In_bitrate, bitrate, para, rb_index=None,
        fairness_index=None, next_average_rates=None,
    ):


        bitrate_new = bitrate.copy()

        reward = self.cal_reward(
            action, In_bitrate, bitrate_new, para, rb_index, fairness_index
        )

        next_bitrate = (
            np.asarray(next_average_rates, dtype=float).copy()
            if next_average_rates is not None
            else bitrate
        )
        return reward, next_bitrate


    def plot_cost(self):

        # plt.plot(np.arange(len(self.cost_his)), self.cost_his)
        cost_that = self.cost_his[100:]
        plt.plot(np.arange(len(cost_that)), cost_that)
        plt.ylabel('mse')
        plt.xlabel('training steps')
        plt.show()
