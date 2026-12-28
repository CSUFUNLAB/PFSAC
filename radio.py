"""Radio, link and node simulation for the UAV communication experiments.

Copyright (c) 2022 liuxin. All rights reserved.
Modified 2026-12-28: consolidate the original simulation layers and
parameterize the propagation and reward variants. See LICENSE (GPL-3.0).
"""
import math
from dataclasses import dataclass
from enum import Enum

import numpy as np


def setup(method, height, jammers):
    """Configure new environments. Each jammer registers its own device."""
    global _height, _random_baseline
    _height = float(height)
    _random_baseline = method.upper() == "RANDOM"


setup("PFSAC", 10, 1)


@dataclass(eq=False)
class Pos:
    # The shared sensor recognizes its host by position object identity.
    x: float
    y: float


@dataclass
class Addr:
    node: int
    port: int


class DevParam:
    def __init__(self, power, freq, band):
        self.power = float(power)
        self.freq = int(freq)
        self.band = int(band)

    def setFreq(self, freq):
        self.freq = freq

    def setPower(self, power):
        self.power = power


@dataclass
class Packet:
    src: Addr
    dst: Addr
    duration: int = 1


@dataclass
class SigInfo:
    param: DevParam
    packet: Packet


class DevType(Enum):
    TX = 1
    RX = 2
    JAM = 3
    SEN = 4


class DevState(Enum):
    IDLE = 0
    SEND = 1
    RECV = 2


class JamMode(Enum):
    SMART = 4


def distance(a, b):
    dx, dy = a.x - b.x, a.y - b.y
    return math.sqrt(dx * dx + dy * dy)


def channelSimulation(a, b):
    d = distance(a, b)
    reference = 10 * math.log10((4 * math.pi * 2.4e9 / 3e8) ** 2)
    return 1.0 / (2.05 * 10 * math.log10(d) + reference) if d > 1 else 1.0


def channelSimulation_new(a, b, height=None):
    """Jamming channel with elevation-dependent line-of-sight probability."""
    d = distance(a, b)
    if d <= 1:
        return 1.0
    h = _height if height is None else height
    theta = (180 / math.pi) * math.atan(h / d)
    los = 1 / (1 + 11.95 * math.exp(-0.14 * (theta - 11.95)))
    loss = 2.05 * 10 * math.log10(d)
    return 1.0 / ((loss + 1) * los + (loss + 20) * (1 - los))


class Environment:
    INFINITESIMAL = 1e-100

    def __init__(self, num_of_channels):
        self._device_list = []
        self._link_list = []
        self._node_list = []
        self.num_of_channels = num_of_channels
        self.noise = 0.001 * np.power(10, -114 / 10)
        self.height = _height
        self.tx_failure_cost = 1e6 if _random_baseline else 0.7
        self.jam_failure_cost = 1e6 if _random_baseline else 0.5

    def registerDevice(self, device):
        self._device_list.append(device)
        return len(self._device_list) - 1

    def registerLink(self, link):
        self._link_list.append(link)
        return len(self._link_list) - 1

    def registerNode(self, node):
        self._node_list.append(node)
        return len(self._node_list) - 1

    def getDstReceiver(self, dst):
        return self._node_list[dst.node].getLink(dst.port).rx_dev

    def getScrTransmitter(self, src):
        return self._node_list[src.node].getLink(src.port).tx_dev

    def sigSwitch(self, sig):
        self.getDstReceiver(sig.packet.dst).recv(sig)

    def getRxSnr(self, rx, sig):
        freq = sig.param.freq
        if rx.param.freq != freq:
            return self.INFINITESIMAL
        tx = self.getScrTransmitter(sig.packet.src)
        signal = tx.getOutputPower(freq) * channelSimulation(tx.pos, rx.pos)
        interference = self.noise
        for dev in self._device_list:
            if not dev.radiation or dev.id == tx.id:
                continue
            power = dev.getOutputPower(freq)
            if power > 0.0:
                if dev.type == DevType.JAM:
                    gain = channelSimulation_new(rx.pos, dev.pos, self.height)
                else:
                    gain = channelSimulation(rx.pos, dev.pos)
                interference += power * gain
        return signal / interference if interference > 0 else 1000

    def sense(self, pos, freq, sense_list=None):
        total = self.noise
        for dev in sense_list or self._device_list:
            if not dev.radiation:
                continue
            power = dev.getOutputPower(freq)
            if power > 0.0:
                if dev.type == DevType.JAM and dev.pos != pos:
                    gain = channelSimulation_new(dev.pos, pos, self.height)
                else:
                    gain = channelSimulation(dev.pos, pos)
                total += power * gain
        return total

    def work(self, time_stamp):
        # Order matters. Jammers see the previous slot's reception outcomes.
        for dev in self._device_list:
            if dev.type == DevType.JAM:
                dev.work(time_stamp)
        for node in self._node_list:
            node.work(time_stamp)
        for dev in self._device_list:
            if dev.radiation and dev.type != DevType.JAM:
                dev.work(time_stamp)
        for dev in self._device_list:
            if not dev.radiation:
                dev.work(time_stamp)


class Timer:
    """Expire on the tick following the final active tick."""
    def __init__(self):
        self.remaining = None

    def start(self, duration):
        self.remaining = duration

    def work(self):
        if self.remaining is None:
            return False
        if self.remaining > 0:
            self.remaining -= 1
            return False
        self.remaining = None
        return True


class DeviceBase:
    def __init__(self, dtype, env):
        self.type = dtype
        self.state = DevState.IDLE
        self._env = env
        self.id = env.registerDevice(self)
        self.param = DevParam(0, 0, 0)
        self.pos = Pos(0, 0)
        self.radiation = dtype in (DevType.TX, DevType.JAM)
        self._output_power = 0
        self.max_power = 0
        self.task_level = 0

    def setPos(self, pos):
        self.pos = pos

    def setParam(self, param):
        self.param = param

    def setMaxPower(self, power):
        self.max_power = power

    def setTaskLevel(self, level):
        self.task_level = level

    def getOutputPower(self, freq):
        if freq < self._env.num_of_channels and abs(self.param.freq - freq) <= self.param.band / 2:
            return self._output_power
        return 0.0


class Transmitter(DeviceBase):
    def __init__(self, env, dtype=DevType.TX):
        super().__init__(dtype, env)
        self._tx_timer = Timer()

    def work(self, time_stamp):
        if self._tx_timer.work():
            self.state = DevState.IDLE
            self._output_power = 0.0

    def _start(self, duration):
        self._tx_timer.start(duration)
        self._output_power = self.param.power
        self.state = DevState.SEND

    def send(self, packet):
        self._start(packet.duration)
        self._env.sigSwitch(SigInfo(self.param, packet))


class Receiver(DeviceBase):
    def __init__(self, env):
        super().__init__(DevType.RX, env)
        self._rx_timer = Timer()
        self._snr_list = []
        self._transmission_rate = 0

    def recv(self, sig):
        self.state = DevState.RECV
        self._cur_sig = sig
        self._rx_timer.start(sig.packet.duration)

    def demodSucceed(self):
        # The source uses the first dB sample, stores bps and tests Mbps.
        snr_db = self._snr_list[0]
        if snr_db > 0:
            self._transmission_rate = 1e6 * math.log2(1 + snr_db)
            return self._transmission_rate / 1e6 > self.task_level
        self._transmission_rate = 2e6
        return False

    def work(self, time_stamp):
        if self._rx_timer.work():
            self.state = DevState.IDLE
            result = self.demodSucceed()
            self._link._receive_succeed = result
            src = self._cur_sig.packet.src
            self._env._link_list[src.node]._receive_succeed = result
            self._snr_list = []
        if self.state == DevState.RECV:
            snr = self._env.getRxSnr(self, self._cur_sig)
            self._snr_list.append(10 * np.log10(snr))


class Sensor(DeviceBase):
    def __init__(self, env):
        super().__init__(DevType.SEN, env)

    def setTWL(self, twl):
        size = (twl, self._env.num_of_channels)
        self.waterfall = np.ones(size)
        self._spec_list = list(np.ones(size) * self._env.noise)

    def work(self, time_stamp):
        powers = [self._env.sense(self.pos, ch) for ch in range(self._env.num_of_channels)]
        self._spec_list.pop(0)
        self._spec_list.append(np.array(powers))
        for n, spectrum in enumerate(reversed(self._spec_list)):
            self.waterfall[n] = 10 * np.log10(spectrum)


class LinkLayerBase:
    def __init__(self, tx_dev, rx_dev, env):
        self.tx_dev, self.rx_dev = tx_dev, rx_dev
        self._id = env.registerLink(self)
        self._receive_succeed = False
        self._packet = None
        self.device = tx_dev or rx_dev
        self.device._link = self

    def getReceiveResult(self):
        return self._receive_succeed

    def allowSending(self):
        return self.tx_dev is not None and self.tx_dev.state == DevState.IDLE

    def work(self, time_stamp):
        if self.tx_dev is not None and time_stamp % 2 == 0:
            self._node.doAction(self.src.port)
            self._receive_succeed = False
            self.tx_dev.send(self._packet)


class Node:
    def __init__(self, pos, env):
        self.pos = pos
        self._env = env
        self.id = env.registerNode(self)
        self._link_list = []
        self._learning = False

    def addLink(self, link):
        link.src = Addr(self.id, len(self._link_list))
        link._node = self
        link.device.setPos(self.pos)
        self._link_list.append(link)

    def getLink(self, port):
        return self._link_list[port]

    def setParam(self, tx_param, rx_param, port):
        link = self.getLink(port)
        if tx_param is not None:
            link.tx_dev.setParam(tx_param)
        if rx_param is not None:
            link.rx_dev.setParam(rx_param)

    def setMaxPower(self, tx_power, port):
        self.getLink(port).tx_dev.setMaxPower(tx_power)

    def setTaskLevel(self, task_level, port):
        self.getLink(port).rx_dev.setTaskLevel(task_level)

    def getTaskLevel(self, port):
        return self.getLink(port).rx_dev.task_level

    def setPos(self, pos):
        # Node mobility and initial radio locations are distinct in the source.
        self.pos = pos


def connect(node1, port1, node2, port2):
    node1.getLink(port1).dst = Addr(node2.id, port2)
    node2.getLink(port2).dst = Addr(node1.id, port1)


class SimpleTrafficNode(Node):
    def work(self, time_stamp):
        link = self.getLink(0)
        if link.allowSending():
            link._packet = Packet(link.src, link.dst)
        for link in self._link_list:
            link.work(time_stamp)


def get_power_level(low, high, levels, power):
    if power <= low:
        return 0
    if power >= high:
        return levels
    return int((power - low) / ((high - low) / levels))


def get_power_value(low, high, levels, level):
    return low + level * ((high - low) / levels)


class Learning:
    """State transitions common to a UAV transmitter and a smart jammer."""
    def addAgent(self, agent):
        self._agent = agent
        self._s = None
        self._average_r = 0
        self.reward_records = []

    def addSensor(self, sensor):
        self._sensor = sensor
        sensor.setPos(self.pos)

    def enableLearning(self):
        self._learning = True

    def act(self, observation, reward, channel, power, max_power):
        level = get_power_level(0.01, max_power, 5, power)
        action = channel * 5 + level
        self._average_r = self._average_r * 0.98 + 0.02 * (reward + 1) / 2
        self.reward_records.append(self._average_r)
        sp = observation.copy().reshape(self._agent.input_shape)
        if self._s is not None:
            self._agent.learning(self._s, action, reward, sp)
        self._s = sp
        new_action = self._agent.getAction(self._s)
        return new_action // 5, get_power_value(0.01, max_power, 5, new_action % 5)


class SmartNode(SimpleTrafficNode, Learning):
    def doAction(self, port):
        if not self._learning:
            return
        link = self.getLink(port)
        param = link.tx_dev.param
        success = link.getReceiveResult()
        if success:
            receiver = self._env._device_list[link.dst.node]
            reward = receiver._transmission_rate - param.power * 0.7
        else:
            reward = -param.power * self._env.tx_failure_cost
        obs = np.array([self._sensor.waterfall[1, param.freq], int(success)])
        freq, power = self.act(obs, reward, param.freq, param.power, link.tx_dev.max_power)
        param.setFreq(freq)
        param.setPower(power)
        self._env.getDstReceiver(link.dst).param.setFreq(int(freq))


class SimpleJammer(Transmitter, Learning):
    def __init__(self, env):
        super().__init__(env, DevType.JAM)
        self._freq_list = [0]
        self._learning = False

    def setJammingMode(self, jm, dynamic):
        if jm != JamMode.SMART or dynamic:
            raise ValueError("Only static SMART jammers are used by the experiments")

    def setSlotDuration(self, duration):
        self.duration = duration

    def getOutputPower(self, freq):
        if freq < self._env.num_of_channels and freq in self._freq_list:
            return self._output_power
        return 0.0

    def smartJamming(self):
        reward = 0
        failures = []
        for link in self._env._link_list:
            rx = link.rx_dev
            if rx is None:
                continue
            if link.getReceiveResult():
                reward += -rx.param.power * self._env.jam_failure_cost
                failures.append(0)
            else:
                reward += rx._transmission_rate - rx.param.power * 0.5
                failures.append(1)
        count = sum(failures)
        if count:
            reward /= count

        wf = self._sensor.waterfall
        # Adapt one receiver status per pair to the number of channels.
        status = np.zeros((1, wf.shape[1]), dtype=int)
        visible = failures[:wf.shape[1]]
        status[0, :len(visible)] = visible
        obs = np.vstack((wf, status))
        freq, power = self.act(obs, reward, self._freq_list[0], self.param.power, 0.3)
        self._freq_list = [freq]
        self.param.setPower(power)
        self._start(self.duration)

    def work(self, time_stamp):
        super().work(time_stamp)
        if self.state == DevState.IDLE and self._learning and time_stamp % 2 == 0:
            self.smartJamming()
