"""
Reinforcement learning maze example.

Red rectangle:          explorer.
Black rectangles:       hells       [reward = -1].
Yellow bin circle:      paradise    [reward = +1].
All other states:       ground      [reward = 0].

This script is the environment part of this example.
The RL is in RL_brain.py.

View more on my tutorial page: https://morvanzhou.github.io/tutorials/
"""
import numpy as np
import time
import math
import random

UNIT = 40   # pixels
MAZE_H = 4  # grid height
MAZE_W = 4  # grid width

radius=0.289;
numRB=4;
timeRB = 0.001;
Time = 10;
video_total=8;
NumUE = 6
para = 0.001

B=180000;
L= [230,331, 477,  688, 991, 1427, 2056,961];
simulation_times = 100;
###########################################
sim_Seq = 10;
sim_Times = 50;
###########################################
Power = 30;
Power_add=10;
DOPPLER_HZ = 30.0
###########################################
radius=0.5;
minDist = 0.2;
maxDist = 0.3;
penetration_loss = 30.0;
###########################################


def _jakes_correlation(doppler_hz, interval_seconds):
    argument = 2 * math.pi * doppler_hz * interval_seconds
    term = 1.0
    correlation = term
    order = 1
    while True:
        term *= -(argument * argument / 4) / (order * order)
        correlation += term
        if abs(term) < 1e-14:
            return correlation
        order += 1



class Maze:
    def __init__(self):
        self.action_space = range(1, NumUE+1)
        self.n_actions = len(self.action_space)
        self.n_features = NumUE * numRB + NumUE
        # self.title('maze')
        # self.geometry('{0}x{1}'.format(MAZE_H * UNIT, MAZE_H * UNIT))
        self._build_maze()
        self.NumUE = NumUE
        self.NumRB = numRB
        self.rate = np.zeros(NumUE)
        self.rate_direction = np.zeros(NumUE)
        self.Loss = np.zeros((NumUE,numRB))
        self.n_actions = NumUE
        self.r_direction_init = np.zeros(NumUE)
        self._channel_rng = np.random.default_rng(0)
        self._fading = np.ones((NumUE, numRB), dtype=np.complex128)

        ############################################ 赋值移动速度
        self.rate[0] = 10*para
        self.rate[1] = 5*para
        # self.rate[2] = 2*para
        # self.rate[3] = 6*para
        self.rate[4] = 3*para
        # self.rate[5] = 8*para
        # self.rate[6] = 2*para
        # self.rate[7] = 3*para
        # self.rate[8] = 1*para
        # self.rate[9] = 7*para
        # self.rate[10] = 9*para

        ######################################################
    def _build_maze(self):
        # self.canvas = tk.Canvas(self, bg='white',
        #                    height=MAZE_H * UNIT,
        #                    width=MAZE_W * UNIT)
        #
        # # create grids
        # for c in range(0, MAZE_W * UNIT, UNIT):
        #     x0, y0, x1, y1 = c, 0, c, MAZE_H * UNIT
        #     self.canvas.create_line(x0, y0, x1, y1)
        # for r in range(0, MAZE_H * UNIT, UNIT):
        #     x0, y0, x1, y1 = 0, r, MAZE_W * UNIT, r
        #     self.canvas.create_line(x0, y0, x1, y1)
        #
        # # create origin
        # origin = np.array([20, 20])
        #
        # # hell
        # hell1_center = origin + np.array([UNIT * 2, UNIT])
        # self.hell1 = self.canvas.create_rectangle(
        #     hell1_center[0] - 15, hell1_center[1] - 15,
        #     hell1_center[0] + 15, hell1_center[1] + 15,
        #     fill='black')
        #
        #
        # # create oval
        # oval_center = origin + UNIT * 2
        # self.oval = self.canvas.create_oval(
        #     oval_center[0] - 15, oval_center[1] - 15,
        #     oval_center[0] + 15, oval_center[1] + 15,
        #     fill='yellow')
        #
        # # create red rect
        # self.rect = self.canvas.create_rectangle(
        #     origin[0] - 15, origin[1] - 15,
        #     origin[0] + 15, origin[1] + 15,
        #     fill='red')
        #
        # # pack all
        # self.canvas.pack()

        # r_x = random.random(self.NumUE) * radius;
        # r_y = random.random(self.NumUE) * radius;
        #
        # for m in range(self.NumUE):
        #     flag = 1;
        #     while (flag == 1):
        #         flag = 0;
        #         if (r_x(m) ^ 2 + r_y(m) ^ 2 < (minDist) ^ 2 or r_x(m) ^ 2 + r_y(m) ^ 2 > (maxDist) ^ 2):
        #             flag = 1
        #             random.seed(None)
        #             r_x[m]= random.random() * radius
        #             r_y[m] = random.random() * radius
        #             continue;
        #
        # self.rx = r_x
        # self.ry = r_y


        r =  [0]*NumUE


        for m in range(0, NumUE):
            r[m] = random.random() * radius
            flag = 1;
            while (flag == 1):
                flag = 0;
                if (r[m] < minDist or r[m]> maxDist):
                    flag = 1
                    r[m] = random.random() * radius
                    continue;

        self.r_init = r

    def reset_channel(self, seed):
        self._channel_rng = np.random.default_rng(seed)
        self._fading = self._draw_rayleigh_channel()

    def _draw_rayleigh_channel(self):
        shape = (self.NumUE, self.NumRB)
        real = self._channel_rng.standard_normal(shape)
        imaginary = self._channel_rng.standard_normal(shape)
        return (real + 1j * imaginary) / math.sqrt(2)

    def _advance_channel(self):
        correlation = _jakes_correlation(DOPPLER_HZ, timeRB)
        innovation_scale = math.sqrt(max(0.0, 1.0 - correlation ** 2))
        innovation = self._draw_rayleigh_channel()
        self._fading = correlation * self._fading + innovation_scale * innovation

    def _path_loss_db(self, r_move):
        distances = np.asarray(r_move, dtype=float)
        if distances.shape != (self.NumUE,):
            raise ValueError(f"Expected {self.NumUE} user distances")

        fading_power = np.abs(self._fading) ** 2
        fading_power = np.maximum(fading_power, np.finfo(float).tiny)
        return (
            128.1
            + 37.6 * np.log10(distances[:, np.newaxis])
            + penetration_loss
            - 10 * np.log10(fading_power)
        )






    def Dis_update(self, r_move, rate_direction):
        r_move_next = r_move.copy()
        rate_direction_next = rate_direction.copy()
        for m in range(self.NumUE):
            if self.rate[m] != 0:
                if rate_direction[m] == 0:
                    r_move_next[m] = r_move[m] + self.rate[m]*timeRB
                    if r_move_next[m] <= maxDist:
                        rate_direction_next[m] = 0
                    if r_move_next[m] > maxDist:
                        rate_direction_next[m] = 1
                        r_move_next[m] = maxDist - (r_move[m] - maxDist)
                if rate_direction[m] == 1:
                    r_move_next[m] = r_move[m] - self.rate[m] * timeRB
                    if r_move_next[m] > minDist:
                        rate_direction_next[m] = 1
                    if r_move_next[m] < minDist:
                        rate_direction_next[m] = 0
                        r_move_next[m] = minDist + (minDist - r_move[m])

        self._advance_channel()

        return r_move_next, rate_direction_next

    def Loss_cal(self, r_move):
         return self._path_loss_db(r_move).T.tolist()



    def In_bitrate_cal(self, r_move):
         path_loss_db = self._path_loss_db(r_move)
         noise = 10.0 ** (-174.0 / 10.0) * B
         snr = 10.0 ** ((Power - path_loss_db) / 10.0) / (noise * numRB)
         return (B * np.log2(1 + snr) / 1000000).T.tolist()

    def allocated_bitrate_cal(self, r_move, allocation):
        allocation = np.asarray(allocation)
        expected_shape = (self.NumRB, self.NumUE)
        if allocation.shape != expected_shape:
            raise ValueError(f"Expected RB-by-user allocation with shape {expected_shape}")
        if not np.all(np.isin(allocation, (0, 1))):
            raise ValueError("Allocation entries must be binary")

        path_loss_db = self._path_loss_db(r_move).T
        received_power = 10.0 ** ((Power - path_loss_db) / 10.0)
        channel_gain = 10.0 ** (-path_loss_db / 10.0)
        noise_power = 10.0 ** (-174.0 / 10.0) * B * numRB
        rates = np.zeros(expected_shape)

        for rb_index in range(self.NumRB):
            allocated_users = np.flatnonzero(allocation[rb_index])
            for user_index in allocated_users:
                weaker_users = allocated_users[
                    channel_gain[rb_index, allocated_users]
                    < channel_gain[rb_index, user_index]
                ]
                interference = received_power[rb_index, weaker_users].sum()
                sinr = received_power[rb_index, user_index] / (
                    noise_power + interference
                )
                rates[rb_index, user_index] = B * np.log2(1 + sinr) / 1000000

        return rates


    # def call_multipath(self):
    #
    #     x1= np.random.normal(0, 0.2, size=None)
    #     x2= np.random.normal(0, 0.2, size=None)
    #     multipath = abs((x1+x2)*4)
    #
    #     return multipath




    # def reset(self):
    #     self.update()
    #     time.sleep(0.1)
    #     self.canvas.delete(self.rect)
    #     origin = np.array([20, 20])
    #     self.rect = self.canvas.create_rectangle(
    #         origin[0] - 15, origin[1] - 15,
    #         origin[0] + 15, origin[1] + 15,
    #         fill='red')
    #     # return observation
    #     return (np.array(self.canvas.coords(self.rect)[:2]) - np.array(self.canvas.coords(self.oval)[:2]))/(MAZE_H*UNIT)
    #




    def env_update(self):

        self.Dis_update()
        self.Loss_update()





