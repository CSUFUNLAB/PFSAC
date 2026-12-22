import random

import numpy as np

from agent.deeplearning import AgentDQN
from agent.DDPG import AgentMADDPG
from net.simpletrafficnode import SimpleTrafficNode
from phylayer.environment import Environment
from phylayer.moniter import Sensor
from utils.logger import logout
from utils.types import Msg, MsgName

p_j_min = 0.01  # Minimum jamming power
# p_j_max = 0.2  # Maximum jamming power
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


class SmartNode(SimpleTrafficNode):
    def __init__(self, pos, env):
        SimpleTrafficNode.__init__(self, pos, env)
        self._agent: AgentDQN = None  # learning agent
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

    def work(self, time_stamp):
        SimpleTrafficNode.work(self, time_stamp)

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

    def doAction(self, port):
        if self._learning is not True:
            return
        logout.info('TS_%d Node%d do action', self._time_stamp, self.id)

        # training
        link = self.getLink(port)
        wf = self._sensor.waterfall  # get the current waterfall   有点问题

        # start = 0.15
        # end = 0.3
        # step = 0.05
        # possible_values = [round(start + step * i, 2) for i in range(int((end - start) / step) + 1)]
        # p_j_max =  random.choice(possible_values)
        p_j_max = link.tx_dev.max_power

        if link.rx_dev is None:
            channel = link.tx_dev.param.freq  # get current action
            power = link.tx_dev.param.power # get current action
            power_level = get_power_level(p_j_min, p_j_max, V_J, power)
        else:
            channel = link.rx_dev.param.freq  # get current action
            power = link.rx_dev.param.power  # get current action
            power_level = get_power_level(p_j_min, p_j_max, V_J, power)



        a = self.encode_action(channel,power_level,V_J)# get current action



        # r = self._env._device_list[link.dst.node]._transmission_rate-power*1

        # a = link.rx_dev.param.freq  # get current action

        # if link.getReceiveResult():
        #     r = 1
        # else:
        #     r = -1
        if link.getReceiveResult():
            rate = self._env._device_list[link.dst.node]._transmission_rate
            power_r = power*1e7
            r = self._env._device_list[link.dst.node]._transmission_rate-power*0.7
            ob_r = 1
        else:
            r = -power*1e6
            ob_r = 0

        self._average_r = self._average_r * 0.98 + 0.02 * (r + 1) / 2
        print('TS_%s Node(%d,%d),r=%d' % (self._time_stamp, self._id, link.id, r))
        self.reward_records.append(self._average_r)

        ob_C = wf[1, channel]
        ob = np.array([ob_C, ob_r])
        sp = ob.copy().reshape(self._agent.input_shape)  # change the data format
        if self._s is not None:
            self._agent.learning(self._s, a, r, sp)
        self._s = sp

        # make a new decision
        a_new = self._agent.getAction(self._s)
        new_freq, new_power_level = self.decode_action(a_new, V_J)
        new_power = get_power_value(p_j_min, p_j_max, V_J, new_power_level)
        print("新的动作",new_freq)
        if link.rx_dev is None:
            link.tx_dev.param.setFreq(new_freq)
            link.tx_dev.param.setPower(new_power)
        else:
            link.rx_dev.param.setFreq(new_freq)
            link.rx_dev.param.setPower(new_power)

        # inform its partner
        msg = Msg(MsgName.SET_TRX_FREQ, self._time_stamp, link.dst, new_freq)
        self._env.msgSwitch(msg)

    @property
    def reward_records(self):
        return self._reward_records
