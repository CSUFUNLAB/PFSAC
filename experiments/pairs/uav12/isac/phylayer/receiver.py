import numpy as np
from numpy import mean

from phylayer.device import Device, DevType, DevState
from phylayer.devicebase import DeviceBase
from utils.logger import logout
from utils.timer import Timer
import math
# receiver
from utils.types import Msg, MsgName, Addr


class Receiver(DeviceBase):
    def __init__(self, env):
        DeviceBase.__init__(self, DevType.RX, env)
        self._rx_timer = Timer('Recv')  # timer for record the snr during the duration of a packet.
        self._cur_sig = []
        self._snr_list = []  #
        self._record = []
        self._average_r = 0
        self._snr_th = 6  # the snr requirement that can be changed according to your scenario
        self._req_valid_rate = 0.9  # the required rate that snr is larger than the snr_th
        self._radiation = False
        # self._receive_succeed = False
        self._transmission_rate = 0


    def setTaskLevel(self, task_level):
        self._task_level = task_level

    def demodSucceed(self):  #
        valid_times = 0
        B = 1e6  # 带宽Hz   1MHz
        # self._transmission_rate = (B * math.log2(1 + self._snr_list[0])) / 1_000_000  # 传输速率 单位bps
        # for n in range(0, len(self._snr_list)):
        #     if self._snr_list[n] > self._snr_th:  #
        #         valid_times = valid_times + 1
        # if valid_times / self._cur_sig.packet.data.duration >= self._req_valid_rate:  # 70%的数据正确就能解码成功
        #     return True
        # else:
        #     return False

        if self._snr_list[0] > 0:
            rate = (B* math.log2(1 + self._snr_list[0]))/1e6 # 传输速率 单位bps
            if rate > self.task_level: # 传输速率大于8Mbps=8*10^6bps
                self._transmission_rate = B* math.log2(1 + self._snr_list[0])
                return True
            else:
                self._transmission_rate = B * math.log2(1 + self._snr_list[0])
                return False
        else:
            self._transmission_rate = 2e6
            return False


    def getReceiveResult(self):
        return self._receive_succeed

    def work(self, time_stamp):
        self._time_stamp = time_stamp
        # self._rx_timer._timeout = True
        self._rx_timer.work()
        # self._rx_timer._timeout = True
        if self._rx_timer.timeout:
            self._state = DevState.IDLE
            self._rx_timer.reset()
            if self.demodSucceed():
                logout.info('TS_%d Dev%d demod(mean_snr=%2.2f) is OK', self._time_stamp, self._id, self._transmission_rate)
                if self._link is not None:
                    self._link.recv(self._cur_sig.packet)
                    # 获取信号的源地址的link_list
                    tx_link = self._env._link_list[self._cur_sig.packet.src.node]
                    tx_link._receive_succeed = True
                    # inform the upper level to cope the packet. Call the function directly for quick response,
                    # but it will increase the call depth, which is need to be avoided.
            else:
                logout.info('TS_%d Dev%d demod(mean_snr=%2.2f) is FAILED', self._time_stamp, self._id,
                            self._transmission_rate)
                self._link.recvF(self._cur_sig.packet)
                tx_link = self._env._link_list[self._cur_sig.packet.src.node]
                tx_link._receive_succeed = False

            self._snr_list = []  # clear snr list

        if self._state == DevState.RECV:  # continuously calculate the snr during the receiving procedure
            snr = self._env.getRxSnr(self, self._cur_sig)
            snr_db = 10 * np.log10(snr)
            self._snr_list.append(snr_db)

    def recv(self, sig):  # this function is loaded by env
        self._state = DevState.RECV
        duration = sig.packet.data.duration
        self._cur_sig = sig
        self._rx_timer.setDuration(duration)
        self._rx_timer.start()


class MultiChannelReceiver(Receiver):
    def __init__(self, env):
        Receiver.__init__(self, env)
        self._type = DevType.MRX
        self._freq_list = [0,1, 2, 3]

    def setFreqList(self,freq_list):
        self._freq_list=freq_list
