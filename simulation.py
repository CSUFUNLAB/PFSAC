# Author liuxin, liuxin2017125@glut.edu.cn
# Copyright (c) 2022 liuxin. All rights reserved.
# Modified 2026-12-28: share setup, mobility and output across experiments.
"""Run one configuration, preserving the original order of node operations."""
import json
import random

import numpy as np

import agents
import radio
from radio import DevParam, Pos, connect


# Initial diagonal coordinates, transmitter and receiver frequencies, maximum
# power (W) and task levels. Each task level has a fixed initial receiver site.
RX_SITE = {5: 55, 4: 52, 3: 25, 2: 30}
LAYOUTS = {
    4: ([0, 10, 20, 22],
        [0, 4, 0, 4], [0, 4, 0, 4],
        [.1, .15, .2, .2], [5, 4, 3, 3]),
    6: ([0, 5, 10, 15, 20, 22],
        [0, 4, 0, 4, 0, 4], [0, 4, 0, 4, 0, 4],
        [.1, .15, .2, .2, .25, .25], [5, 5, 4, 4, 3, 3]),
    7: ([0, 5, 10, 15, 20, 22, 32],
        [0, 4, 0, 4, 0, 4, 4], [0, 4, 0, 4, 0, 4, 4],
        [.1, .15, .14, .2, .22, .25, .25], [5, 5, 4, 4, 3, 3, 2]),
    8: ([0, 2, 5, 10, 12, 15, 20, 22],
        [0, 4, 0, 0, 4, 0, 4, 4], [0, 4, 0, 0, 4, 0, 4, 4],
        [.1, .1, .15, .15, .2, .2, .25, .25], [5, 5, 5, 4, 4, 4, 3, 3]),
    10: ([0, 2, 5, 7, 10, 12, 15, 20, 22, 30],
         [0, 4, 0, 4, 0, 4, 0, 4, 4, 0], [0, 4, 0, 4, 0, 0, 4, 0, 4, 4],
         [.1, .1, .1, .15, .15, .2, .2, .25, .25, .25], [5]*4 + [4]*3 + [3]*3),
    12: ([0, 2, 5, 7, 10, 12, 15, 20, 22, 30, 32, 35],
         [0, 4, 0, 4, 0, 4, 0, 4, 4, 0, 4, 0], [0, 4, 0, 4, 0, 0, 4, 0, 4, 4, 0, 4],
         [.1, .1, .1, .15, .15, .2, .2, .2, .25, .25, .25, .25], [5]*4 + [4]*4 + [3]*4)
}


def nodes(env, pairs):
    sites, tf, rf, powers, tasks = LAYOUTS[pairs]
    tx, rx = [], []
    for x in sites:
        link = radio.LinkLayerBase(radio.Transmitter(env), None, env)
        node = radio.SmartNode(Pos(x, x), env)
        node.addLink(link)
        tx.append(node)
    for x in map(RX_SITE.get, tasks):
        link = radio.LinkLayerBase(None, radio.Receiver(env), env)
        node = radio.SimpleTrafficNode(Pos(x, x), env)
        node.addLink(link)
        rx.append(node)
    for node, f, power in zip(tx, tf, powers):
        node.setParam(DevParam(.01, f, 1), None, 0)
        node.setMaxPower(power, 0)
    for node, f, task in zip(rx, rf, tasks):
        node.setParam(None, DevParam(.01, f, 1), 0)
        node.setTaskLevel(task, 0)
    for t, r in zip(tx, rx):
        connect(t, 0, r, 0)
    return tx, rx


def add_jammers(env, count, method):
    sites = {1: [50], 2: [50, 60], 3: [40, 50, 60], 4: [40, 50, 60, 70]}
    jammers = []
    for x in sites[count]:
        y = 50 if (method, count, x) == ('PFSAC', 4, 40) else x
        j = radio.SimpleJammer(env)
        j.setParam(DevParam(.01, 0, 1))
        j.setPos(Pos(x, y))
        j.setSlotDuration(1)
        j.enableLearning()
        j.setJammingMode(radio.JamMode.SMART, False)
        c = env.num_of_channels
        j.addAgent(agents.AgentDQN([3, c, 1], 5*c, .8, .5))
        jammers.append(j)
    return jammers


def move(tx, rx):
    random.shuffle(tx)
    for i, (t, r) in enumerate(zip(tx, rx)):
        if i % 2 == 0:
            r.setPos(Pos(random.uniform(0, 100), random.uniform(0, 100)))
            r.setTaskLevel(random.randint(1, 4), 0)
        else:
            r.setPos(rx[i-1].pos)
            r.setTaskLevel(rx[i-1].getTaskLevel(0), 0)
        t.setPos(Pos(r.pos.x + random.uniform(-20, 20), r.pos.y + random.uniform(-20, 20)))
        connect(t, 0, r, 0)


def average(group):
    return [sum(n.reward_records[i] for n in group) / len(group)
            for i in range(len(group[0].reward_records))]


def run(job, out):
    method, c, n = job['algorithm'], job['channels'], job['pairs']
    k = job['jammers']
    agents.setup(method, c, job['a'])
    radio.setup(method, job['h_i'], k)
    # The last node to attach the shared sensor sets its position. Some
    # single-jammer scripts also use the multi-jammer attachment order.
    multi = k > 1 or method == 'FD3PG' or (
        job['experiment'].startswith('pairs/') and (method != 'PFSAC' or n in (4, 12)))
    folder = {'FD3PG': 'PFSAC', 'RANDOM': 'Random'}.get(method, method)
    path = out/'examples' if method == 'ISAC' else out/'data'/folder
    path.mkdir(parents=True, exist_ok=True)
    history = []
    for index in range(1, job['simulations'] + 1):
        print(f"Simulation {index}/{job['simulations']}", flush=True)
        env = radio.Environment(c)
        tx, rx = nodes(env, n)
        jammers = add_jammers(env, k, method)
        sensor = radio.Sensor(env)
        sensor.setTWL(2)
        if multi:
            for jammer in jammers:
                jammer.addSensor(sensor)
        for t in tx:
            t.addSensor(sensor)
            t.enableLearning()
            t.addAgent(agents.make_agent([1, 2, 1], 5*c, .8, .5))
        if not multi:
            jammers[0].addSensor(sensor)

        for slot in range(job['simu_times']):
            if slot and slot % 2 == 0:
                move(tx, rx)
            env.work(slot)

        uav = average(tx)
        jam = average(jammers) if multi else list(jammers[0].reward_records)
        record = dict(average_reward=uav, jammer_reward=jam)
        if method != 'IDQN':
            means = [np.mean(t.reward_records) for t in tx]
            (path/f'simu_reward_{index}.json').write_text(json.dumps(means))
            if method == 'RANDOM':
                record['simu_reward'] = means
        (path/f'UAV_reward_{index}.json').write_text(json.dumps(uav))
        (path/f'jammer_reward_{index}.json').write_text(json.dumps(jam))
        if method in ('IDQN', 'ISAC', 'RANDOM') or (method == 'FSAC' and not multi):
            history.append(record)
    if method not in ('PFSAC', 'FD3PG'):
        (path/'all_rewards.json').write_text(json.dumps(history))
