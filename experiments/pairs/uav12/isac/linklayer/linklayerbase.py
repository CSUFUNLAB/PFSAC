# It doesn't have any sending and receiving buffer and the coping process of link-layer, hence it is always used by
# non-communication nodes, such as jamming node, as a bridge for tx and rx devices.
from linklayer.linklayer import LinkLayer
from net.node import Node
from phylayer.device import DevState, Device
from phylayer.environment import Environment
from utils.types import Addr, Data, Packet
from utils.logger import logout


# #he base class of link-layer.
class LinkLayerBase(LinkLayer):
    def __init__(self, tx_dev: Device, rx_dev: Device, env: Environment):
        LinkLayer.__init__(self, tx_dev, rx_dev, env)
        self._node: Node = None
        self._id = env.registerLink(self)
        self._receive_succeed = False
        self._packet = None

    def getpacket(self):
        return self._packet

    def getReceiveResult(self):
        return self._receive_succeed

    def allowSending(self):
        if self._tx_dev is None:
            return False
        else:
            return self._tx_dev.state == DevState.IDLE

    def addSendPacket(self, data: Data, dst: Addr):  # send it directly, the real link-layer put it into a buffer first
        packet = Packet(data, self._src, dst, 0, False)
        # self.send(packet)
        self._packet = packet
        return

    def send(self, packet):
        logout.info('Send %s', packet.toStr())
        self._tx_dev.send(packet)  # hand over to the physic device

    def recv(self, packet):  # receive from the
        logout.info('TS_%d Link%d Recv %s', self._time_stamp, self._id, packet.toStr())
        # show the receiving results
        self._receive_succeed = True

    def recvF(self, packet):  # receive from the
        logout.info('TS_%d Link%d Recv %s', self._time_stamp, self._id, packet.toStr())
        # show the receiving results
        self._receive_succeed = False

    def sendAction(self):

        # time_in_slot = (self._time_stamp-1) % 2

        if self._time_stamp % 2== 0:
            self._node.doAction(self._src.port)
            self._receive_succeed = False
            packet = self.getpacket()
            self.send(packet)

    def work(self, time_stamp):
        self._time_stamp = time_stamp
        if self._tx_dev is not None:
            self.sendAction()



    def setNode(self, node: Node):
        self._node = node
        self._info_str = 'Link(%d,%d)' % (self._node.id, self._src.port)
        if self._tx_dev is not None:
            self._tx_dev.setNode(node)
        if self._rx_dev is not None:
            self._rx_dev.setNode(node)
