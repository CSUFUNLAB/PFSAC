"""UAV policies and DQN jammer from the PFSAC simulations.

Original simulator copyright (c) 2022 liuxin. All rights reserved.
Modified 2026-12-28 to share the model builders, replay and scheduling code.
"""
import numpy as np
import tensorflow as tf


def network(shape, outputs=1, actor=False):
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=shape)
    x = layers.Conv2D(16, (10, 4), strides=2, padding="same", activation="tanh")(inputs)
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="sigmoid")(x)
    y = layers.Dense(outputs, activation="softmax" if actor else "linear")(x)
    model = tf.keras.Model(inputs, y)
    model.compile(optimizer="adam", loss="categorical_crossentropy" if actor else "mse")
    return model


def fit(model, states, target):
    history = model.fit(states, target, batch_size=32, epochs=10, verbose=0)
    return history.history["loss"][-1]


def soft_update(target, source, tau):
    for dst, src in zip(target.trainable_variables, source.trainable_variables):
        dst.assign(dst * (1 - tau) + src * tau)


class ReplayAgent:
    Batch_Size = 128
    Max_Record_Size = 5000
    idle_loss = 0

    def __init__(self, shape, na, gama, alpha):
        self.input_shape = list(shape)
        self._num_of_actions = na
        self._gama = gama
        self._alpha = alpha
        self._records = []
        self.loss_records = []
        self._count = 0
        self._update_interval = 10
        self._epsilon = 1.0
        self._delta = 1e-3

    def getRandomAction(self):
        return np.random.randint(0, self._num_of_actions)

    def getAction(self, s):
        if np.random.rand() < self._epsilon:
            return self.getRandomAction()
        x = s.reshape([1] + self.input_shape)
        return np.argmax(self._model.predict(x, verbose=0))

    def sample(self):
        n = self.Batch_Size
        states = np.zeros([n] + self.input_shape)
        actions = np.zeros((n, 1), dtype="int32")
        rewards = np.zeros((n, 1))
        following = np.zeros_like(states)
        index = np.random.choice(len(self._records), n, replace=False)
        for i, j in enumerate(index):
            states[i], actions[i], rewards[i], following[i] = self._records[j]
        return states, actions, rewards, following

    def learning(self, s, a, r, sp):
        self._records.append((s, a, r, sp))
        if len(self._records) > self.Max_Record_Size:
            self._records.pop(0)
        loss = self.idle_loss
        if len(self._records) >= self.Batch_Size:
            if self._count == 0:
                loss = self.update()
                self.loss_records.append(loss)
            self._count = (self._count + 1) % self._update_interval
        self._epsilon = max(0, self._epsilon - self._delta)
        return loss


class AgentDQN(ReplayAgent):
    def __init__(self, shape, na, gama, alpha):
        super().__init__(shape, na, gama, alpha)
        self._model = network(shape, na)

    def update(self):
        s, action, r, sp = self.sample()
        pred = self._model.predict(sp, verbose=0)
        target = self._model.predict(s, verbose=0)
        for i, a in enumerate(action):
            y = r[i] + self._gama * np.max(pred[i])
            target[i, a] = target[i, a] * (1 - self._alpha) + y * self._alpha
        return fit(self._model, s, target)


class AgentRandom(AgentDQN):
    # The random baseline also constructs a CNN before drawing uniform actions.
    def getAction(self, s):
        return self.getRandomAction()

    def learning(self, s, a, r, sp):
        return s


class AgentISAC(ReplayAgent):
    idle_loss = (0, 0)
    tensor_calls = False

    def __init__(self, shape, na, gama, alpha, tau=0.005):
        super().__init__(shape, na, gama, alpha)
        self._tau = tau
        self._actor = self._model = network(shape, na, actor=True)
        self._critic1 = network(shape)
        self._critic2 = network(shape)
        # Each target is initialized independently in the source simulations.
        self._critic1_target = network(shape)
        self._critic2_target = network(shape)

    def update(self):
        s, _, r, sp = self.sample()
        if self.tensor_calls:
            s = tf.convert_to_tensor(s, dtype=tf.float32)
            sp = tf.convert_to_tensor(sp, dtype=tf.float32)
            q1 = self._critic1_target(sp, training=False)
            q2 = self._critic2_target(sp, training=False)
        else:
            q1 = self._critic1_target.predict(sp, verbose=0)
            q2 = self._critic2_target.predict(sp, verbose=0)
        target = r + self._gama * np.minimum(q1, q2)
        loss1 = fit(self._critic1, s, target)
        loss2 = fit(self._critic2, s, target)

        options = {"training": True} if self.tensor_calls else {}
        with tf.GradientTape() as tape:
            probs = tf.clip_by_value(self._actor(s, **options), 1e-8, 1.0)
            q_min = tf.minimum(self._critic1(s, **options), self._critic2(s, **options))
            actor_loss = tf.reduce_mean(self._alpha * tf.math.log(probs) - q_min)
        params = self._actor.trainable_variables
        grads = tape.gradient(actor_loss, params)
        self._actor.optimizer.apply_gradients(zip(grads, params))
        soft_update(self._critic1_target, self._critic1, self._tau)
        soft_update(self._critic2_target, self._critic2, self._tau)
        return loss1, loss2, actor_loss


class AgentFSAC(AgentISAC):
    def aggregate(self, shared, local):
        for dst, src in zip(local.trainable_variables, shared.trainable_variables):
            dst.assign(src)

    def update(self):
        self.aggregate(g1_Critic, self._critic1)
        self.aggregate(g2_Critic, self._critic2)
        loss = super().update()
        soft_update(g1_Critic, self._critic1, self._tau)
        soft_update(g2_Critic, self._critic2, self._tau)
        return loss


class AgentFD3PG(AgentFSAC):
    # This branch uses direct tensor calls for target inference and actor training.
    tensor_calls = True


class AgentPFSAC(AgentFSAC):
    def aggregate(self, shared, local):
        server = shared.trainable_variables
        params = local.trainable_variables
        if tf.reduce_sum(server[0] - params[0]) == 0:
            return
        # Retain Keras clone initialization and the original local/delta update.
        tmp = tf.keras.models.clone_model(local)
        tmp.set_weights(local.get_weights())
        copies = [tf.Variable(p) for p in tmp.trainable_variables]
        tmp.compile(optimizer="adam", loss="mse")
        a = personal_weight
        for copy, p, g in zip(copies, params, server):
            copy.assign(p * (1 - a) + (g - p) * a)
        for p, copy in zip(params, copies):
            p.assign(copy)


METHODS = {"PFSAC": AgentPFSAC, "FSAC": AgentFSAC, "FD3PG": AgentFD3PG,
           "ISAC": AgentISAC, "IDQN": AgentDQN, "RANDOM": AgentRandom}


def setup(method, channels, a):
    """Initialize once per experiment. The shared models persist across its runs."""
    global agent_type, personal_weight, g_Actor, g1_Critic, g2_Critic
    agent_type = METHODS[method]
    personal_weight = float(a) if method == "PFSAC" else None
    g_Actor = g1_Critic = g2_Critic = None
    # The IDQN entry imports FSAC and initializes its models before creating DQNs.
    if method in ("PFSAC", "FSAC", "FD3PG", "IDQN"):
        shape = [1, 2, 1]
        g_Actor = network(shape, channels * 5, actor=True)
        g1_Critic = network(shape)
        g2_Critic = network(shape)


def make_agent(shape, actions, gamma, alpha):
    return agent_type(shape, actions, gamma, alpha)
