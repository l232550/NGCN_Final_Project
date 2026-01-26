

import math

import numpy as np

import videoRD
NumUE = 6
numRB = 4
B=180000;
Power = 38;
timeRB = 0.001;
Tc = 10;

class PF_alg:
    def __init__(self):


        #self.arlfa = 0.9;
        self.Tc = 10
        self.N_ue = NumUE
        self.N_RB = numRB
        self.Arate = np.zeros(NumUE)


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


    def PF_update(self,loss):

        allocated_RB = [0]*NumUE
        allocated_Bit = [0]*NumUE
        total_bit_for_PF =[0]*NumUE
        average_bitRate = [0]*NumUE
        bitrateRB = [0] * NumUE
        bitrate_PF = [0]*NumUE
        average_bitrate_ref = self.Arate

        SNR = [0]*NumUE

        maxLog = 0;
        index = 1;
        for m in range(self.N_ue):
            noise = 10.0 ** (-174.0 / 10.0) * B
            SNR[m] = 10.0 ** ((Power - loss[m]) / 10.0) / (noise * numRB)
            bitrateRB[m] = B * math.log((1 + SNR[m]),2) /1000000
            if(average_bitrate_ref[m] == 0):
                average_bitrate_ref[m] = 0.01
            tmpValue = bitrateRB[m] / average_bitrate_ref[m]
            if (maxLog < tmpValue):
                maxLog = tmpValue
                index = m



        for i in range(self.N_ue):
            if i == index:
                bitrate_PF[i] = (1 - 1 / Tc) * self.Arate[i] + (bitrateRB[i] * numRB) / Tc;
            if i != index:
                bitrate_PF[i] = (1 - 1 / Tc) * self.Arate[i]

        self.Arate = bitrate_PF


