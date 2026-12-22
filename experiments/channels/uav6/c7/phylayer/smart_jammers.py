from enum import Enum
from random import random, randint

import numpy as np

from phylayer.device import Device, DevType, DevState
from phylayer.devicebase import DeviceBase
from phylayer.transmitter import Transmitter
from utils.types import SigInfo, Packet, Data
from utils.timer import Timer
from agent.deeplearning import AgentDQN
from phylayer.moniter import Sensor
from phylayer.environment import Environment
from utils.logger import logout


p_j_min = 0.01  # Minimum jamming power
p_j_max = 0.3  # Maximum jamming power
V_J = 5  # Number of discrete jamming power levels


def get_power_level(P_min, P_max, V_J, power_value):
    """
    Get the discrete power level for a given power value.

    :param P_min: Minimum power
    :param P_max: Maximum power
    :param V_J: Number of discrete levels
    :param power_value: Actual power value
    :return: Discrete power level (integer from 0 to V_J)
    """
    step = (P_max - P_min) / V_J
    if power_value <= P_min:
        return 0
    elif power_value >= P_max:
        return V_J
    else:
        return int((power_value - P_min) / step)

def get_power_value(P_min, P_max, V_J, power_level):
    """
    Get the power value for a given discrete power level.

    :param P_min: Minimum power
    :param P_max: Maximum power
    :param V_J: Number of discrete levels
    :param power_level: Discrete power level (integer from 0 to V_J)
    :return: Corresponding power value
    """
    step = (P_max - P_min) / V_J
    return P_min + power_level * step


class JamMode(Enum):
    RAND = 1
    COMB = 2
    SWEEP = 3
    SMART = 4


class SimpleJammer(Transmitter):

    def __init__(self, env):
        DeviceBase.__init__(self, DevType.JAM, env)
        self._tx_timer = Timer('Jammer')  # timer for sending signal
        self._radiation = True
        self._packet = None
        self._jamming_mode = JamMode.SWEEP
        self._freq_list = [0]
        self._count = 0
        self._speed = 1
        self._offset = 0
        self._dynamic = False
        self._dev_type = DevType.JAM

        self._agent: AgentDQN = None
        self._sensor: Sensor = None  # sensing device
        self._s = None  # sensing state
        self._env: Environment = env  # specify the class of _env
        self._average_r = 0
        self._reward_records = []

    def addAgent(self, agent):
        self._agent = agent

    def addSensor(self, sensor: Sensor):  # add an agent and sensor for learning
        self._sensor: Sensor = sensor
        self._sensor.setPos(self._pos)  # assign pos to the sensor
        self._sensor.setEnablePlot(False)  # plotting will significantly affect the running speed
        # you can activate it if you want see the detail process.

    def encode_action(self,channel, level, num_levels):
        """
        Encode the channel7 and power level into a single value.

        :param channel: The channel7 number (0 to 9)
        :param level: The power level (0 to 4)
        :param num_levels: The number of discrete power levels
        :return: Encoded action as a single integer
        """
        return channel * num_levels + level

    def decode_action(self,encoded_action, num_levels):
        """
        Decode the encoded action back into channel7 and power level.

        :param encoded_action: The encoded action as a single integer
        :param num_levels: The number of discrete power levels
        :return: Tuple (channel7, level)
        """
        channel = encoded_action // num_levels
        level = encoded_action % num_levels
        return channel, level
    def enableLearning(self):
        self._learning = True

    def setOffset(self, offset):
        self._offset = offset

    def setJammingMode(self, jm, dynamic):
        self._dynamic = dynamic
        self._jamming_mode = jm

    def randomJamming(self):
        num = randint(1, 4)
        self._freq_list = np.random.choice(4, num, replace=False) + self._offset
        self.send()

    def sweepJamming(self):
        freq = self._freq_list[0]
        freq = (freq + self._speed)
        if freq == self._env.num_of_channels - 1:
            self._speed = -1
        if freq == 0:
            self._speed = 1

        self._param.setFreq(freq)
        self.send()
        self._freq_list[0] = freq

    def combJamming(self):
        self._freq_list = [2, 5, 8]
        self.send()

    def smartJamming(self):
        # 干扰成功获得奖励
        if self._learning is not True:
            return


        #获取所有是接收器的链路是否接受数据成功
        r = 0
        count = 0
        for i in self._env._link_list:
            if i.rx_dev is not None:
                if i.getReceiveResult():    #接收成功 >阈值
                    r += -i.rx_dev.param.power*0.5

                else:
                    r += i.rx_dev._transmission_rate - i.rx_dev.param.power*0.5    #接收失败
                    count +=1

        if count!= 0:
            r = r / (count) #平均奖励

        # training
        ob_r = []
        for i in self._env._link_list:
            if i.rx_dev is not None:
                if i.getReceiveResult():
                    ob_r.append(0)
                else:
                    ob_r.append(1)



        wf = self._sensor.waterfall  # get the current waterfall
        freq = self._freq_list[0]  # get current channel7
        power = self._param.power  # get current power
        level = get_power_level(p_j_min,p_j_max, V_J, power)

        a = self.encode_action(freq, level, 5)  # get current action

        self._average_r = self._average_r * 0.98 + 0.02 * (r + 1) / 2
        self.reward_records.append(self._average_r)

        ob_r = np.array(ob_r)
        if ob_r.ndim == 1:
            ob_r = ob_r.reshape(1, -1)  # Reshape to a 2D array with one row
        if ob_r.shape[1] != wf.shape[1]:
            if ob_r.shape[1] < wf.shape[1]:
                ob_r = np.pad(ob_r, ((0, 0), (0, wf.shape[1] - ob_r.shape[1])), 'constant')
            else:
                ob_r = ob_r[:, :wf.shape[1]]
        print("wf shape:", wf.shape)
        print("ob_r shape:", ob_r.shape)

        wf = np.vstack((wf, ob_r))

        sp = wf.copy().reshape(self._agent.input_shape)  # change the data format
        if self._s is not None:
            self._agent.learning(self._s, a, r, sp)
        self._s = sp

        # make a new decision
        a_new = self._agent.getAction(self._s)
        new_freq, new_power_level = self.decode_action(a_new, V_J)
        new_power = get_power_value(p_j_min, p_j_max, V_J, new_power_level)
        print("干扰器新的动作",new_freq)
        self._freq_list = [new_freq]
        self._param.setPower(new_power)
        self.send()








    def work(self, time_stamp):
        self._time_stamp = time_stamp
        self._tx_timer.work()
        if self._tx_timer.timeout:  # catch the timeout event
            self._state = DevState.IDLE
            self._tx_timer.reset()
            self._output_power = 0.0

        if self._state == DevState.IDLE:  #

            if self._dynamic:
                self._count = (self._count + 1) % 4
                # if self._count == 0:
                # self._offset = (1 - self._offset / 5) * 5

            if self._jamming_mode == JamMode.RAND:
                self.randomJamming()
                return

            if self._jamming_mode == JamMode.SWEEP:
                self.sweepJamming()
                return

            if self._jamming_mode == JamMode.COMB:
                self.combJamming()

            if self._jamming_mode == JamMode.SMART:
                if self._time_stamp % 2 == 0:
                    self.smartJamming()
                return

    def setSlotDuration(self, duration):
        data = Data(None, None, duration)
        self._packet = Packet(data, None, None, 0, False)
        # noise signal is regard as the modulation of a special packet

    def send(self):
        if self._packet is None:
            return
        duration = self._packet.data.duration  # signal duration is determined by the data
        self._tx_timer.setDuration(duration)
        self._tx_timer.start()
        self._output_power = self._param.power  # turn on the transmitter so that all receiver can receive it's signal
        self._state = DevState.SEND
        return

    def getOutputPower(self, freq):
        if freq >= self._env.num_of_channels:  # beyond the number of channel7 of the environment
            return 0.0

        if freq in self._freq_list:
            return self._output_power
        else:
            return 0.0

    @property
    def reward_records(self):
        return self._reward_records
