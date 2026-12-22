# Author liuxin
# email liuxin2017125@glut.edu.cn
# Copyright (c) 2022 liuxin. All rights reserved.
import random
import numpy as np
from matplotlib import pyplot as plt

from phylayer.receiver import Receiver
from phylayer.transmitter import Transmitter
from phylayer.environment import Environment
from linklayer.linklayerbase import LinkLayerBase
from net.node import connect
from net.simpletrafficnode import SimpleTrafficNode
from utils.types import Pos, DevParam, Data, DataStyle
from utils.logger import logout
from phylayer.smart_jammers import SimpleJammer, JamMode
from net.smartnodes import SmartNode
from phylayer.moniter import Sensor
from agent.DDPG import AgentMADDPG
from agent.deeplearning import AgentDQN
from ISAC import AgentISAC
import json

power_level = 5

def addTxNode(pos: Pos, env: Environment):
    tx = Transmitter(env)
    link = LinkLayerBase(tx, None, env)  # for physic simulation only
    node = SmartNode(pos, env)
    node.addLink(link)
    return node

def addRxNode(pos: Pos, env: Environment):
    rx = Receiver(env)
    link = LinkLayerBase(None, rx, env)  # for physic simulation only
    node = SimpleTrafficNode(pos, env)
    node.addLink(link)
    return node

def configureNode(node, param, max_power):
    node.setParam(param, None, 0)
    node.setMaxPower(max_power, 0)

def configureRxNode(node, param, task_level):
    node.setParam(None, param, 0)
    node.setTaskLevel(task_level, 0)

def addJammers(jammer_positions: list, env: Environment):
    """
    根据传入的干扰器位置列表创建并配置多个干扰器。
    """
    jammers = []
    for pos in jammer_positions:
        jammer = SimpleJammer(env)
        jammer.setParam(DevParam(0.01, 0, 1))
        jammer.setPos(pos)
        jammer.setSlotDuration(1)
        jammer.enableLearning()
        jammer.setJammingMode(JamMode.SMART, False)

        # 配置干扰器使用的智能体
        shape = [3, env.num_of_channels, 1]  # 输入形状
        agent = AgentDQN(shape, env.num_of_channels * power_level, 0.8, 0.5)
        jammer.addAgent(agent)
        jammers.append(jammer)
    return jammers

def initializeNodes(env):
    tx_positions = [Pos(0, 0), Pos(2,2), Pos(5, 5), Pos(7,7), Pos(10, 10), Pos(12,12), Pos(15, 15), Pos(20, 20), Pos(22, 22), Pos(30,30), Pos(32,32), Pos(35,35)]
    rx_positions = [Pos(55, 55), Pos(55,55), Pos(55,55), Pos(55, 55), Pos(52, 52), Pos(52,52), Pos(52, 52), Pos(52, 52), Pos(25, 25), Pos(25,25), Pos(25,25), Pos(25,25)]

    tx_params = [DevParam(0.01, 0, 1), DevParam(0.01, 4, 1), DevParam(0.01, 0, 1), DevParam(0.01, 4, 1), DevParam(0.01, 0, 1),
                 DevParam(0.01, 4, 1), DevParam(0.01, 0, 1), DevParam(0.01, 4, 1), DevParam(0.01, 4, 1), DevParam(0.01, 0, 1),
                 DevParam(0.01, 4, 1), DevParam(0.01, 0, 1)]
    rx_params = [DevParam(0.01, 0, 1), DevParam(0.01, 4, 1), DevParam(0.01, 0, 1), DevParam(0.01, 4, 1),
                 DevParam(0.01, 0, 1), DevParam(0.01, 0, 1), DevParam(0.01, 4, 1), DevParam(0.01, 0, 1), 
                 DevParam(0.01, 4, 1), DevParam(0.01, 4, 1), DevParam(0.01, 0, 1), DevParam(0.01, 4, 1)]

    tx_nodes = [addTxNode(pos, env) for pos in tx_positions]
    rx_nodes = [addRxNode(pos, env) for pos in rx_positions]

    max_powers = [0.1, 0.1, 0.1, 0.15, 0.15, 0.2, 0.2, 0.2, 0.25, 0.25, 0.25, 0.25]
    
    task_levels = [5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3]

    for i, node in enumerate(tx_nodes):
        configureNode(node, tx_params[i], max_powers[i])

    for i, node in enumerate(rx_nodes):
        configureRxNode(node, rx_params[i], task_levels[i])

    return tx_nodes, rx_nodes

    for i, node in enumerate(tx_nodes):
        configureNode(node, tx_params[i], max_powers[i])

    for i, node in enumerate(rx_nodes):
        configureRxNode(node, rx_params[i], task_levels[i])

    return tx_nodes, rx_nodes



if __name__ == '__main__':

    num_simulations = 20
    simu_times = 4000

    all_rewards = []

    for sim_index in range(num_simulations):
        env = Environment(7)
        tx_nodes, rx_nodes = initializeNodes(env)

        for tx_node, rx_node in zip(tx_nodes, rx_nodes):
            connect(tx_node, 0, rx_node, 0)
        
        # 定义多个干扰器的位置，例如这里创建两个干扰器
        jammer_positions = [Pos(50, 50), Pos(60, 60)]
        jammers = addJammers(jammer_positions, env)

        sensor = Sensor(env)
        sensor.setTWL(2)

        # 给所有干扰器添加传感器
        for jammer in jammers:
            jammer.addSensor(sensor)
   

        for tx_node in tx_nodes:
            tx_node.addSensor(sensor)
            tx_node.enableLearning()
            agent = AgentISAC([1, 2, 1], env.num_of_channels * power_level, 0.8, 0.5)
            tx_node.addAgent(agent)


        for tx_node, rx_node in zip(tx_nodes, rx_nodes):
            tx_node.showInfo()
            rx_node.showInfo()

        data = Data(DataStyle.PLD, 'hello', 10)

        logout.info(f'start simulation {sim_index + 1}....')
        r = np.zeros([simu_times])

        for t in range(simu_times):
            if t != 0 and t % 2 == 0:
                random.shuffle(tx_nodes)
                for i, tx_node in enumerate(tx_nodes):
                    rx_node = rx_nodes[i]
                    if i % 2 == 0:
                        rx_node.setPos(Pos(random.uniform(0, 100), random.uniform(0, 100)))
                        rx_node.setTaskLevel(random.randint(1, 4), 0)
                    else:
                        rx_node.setPos(rx_nodes[i - 1].pos)
                        rx_node.setTaskLevel(rx_nodes[i - 1].getTaskLevel(0), 0)

                    tx_node.setPos(
                        Pos(rx_node.pos.x + random.uniform(-20, 20), rx_node.pos.y + random.uniform(-20, 20)))
                    connect(tx_node, 0, rx_node, 0)

            env.work(t)

        average_reward = []
        for i in range(len(tx_nodes[0].reward_records)):
            avg_reward = sum(tx_node.reward_records[i] for tx_node in tx_nodes) / len(tx_nodes)
            average_reward.append(avg_reward)
        
        # 计算所有干扰器的平均 reward
        jammer_avg_reward = []
        for i in range(len(jammers[0].reward_records)):
            avg_reward = sum(jammer.reward_records[i] for jammer in jammers) / len(jammers)
            jammer_avg_reward.append(avg_reward)

        simu_rewards = []
        for tx_node in tx_nodes:
            UAV_pair_reward = np.mean(tx_node.reward_records)
            simu_rewards.append(UAV_pair_reward)

        simu_reward_filename = f'simu_reward_{sim_index + 1}.json'
        with open(simu_reward_filename, 'w+') as simu_reward_file:
            json.dump(list(simu_rewards), simu_reward_file)

        uav_reward_filename = f'UAV_reward_{sim_index + 1}.json'
        with open(uav_reward_filename, 'w+') as uav_reward_file:
            json.dump(list(average_reward), uav_reward_file)

        jammer_reward_filename = f'jammer_reward_{sim_index + 1}.json'
        with open(jammer_reward_filename, 'w+') as jammer_reward_file:
            json.dump(list(jammer_avg_reward), jammer_reward_file)

        all_rewards.append({
            'average_reward': average_reward,
            'jammer_reward': jammer_avg_reward
        })

    # Plot all rewards
    for rewards in all_rewards:
        plt.plot(rewards['average_reward'], '-')
        plt.plot(rewards['jammer_reward'], '-')

    plt.show()

    # Save all rewards to a single file
    all_rewards_filename = 'all_rewards.json'
    with open(all_rewards_filename, 'w+') as all_rewards_file:
        json.dump(all_rewards, all_rewards_file)
