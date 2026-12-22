import numpy as np
import tensorflow as tf

from agent.policy import getPolicy, executePolicy


def Create_Actor(shape, out_dim):
    inputs = tf.keras.Input(shape=shape)
    cn = tf.keras.layers.Conv2D(filters=16, kernel_size=(10, 4), strides=2, padding='same', activation='tanh')(inputs)
    fl = tf.keras.layers.Flatten()(cn)
    fl = tf.keras.layers.Dense(512, activation='sigmoid')(fl)
    outputs = tf.keras.layers.Dense(out_dim, activation='softmax')(fl)
    model = tf.keras.models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    return model


def Create_Critic(shape):
    inputs = tf.keras.Input(shape=shape)
    cn = tf.keras.layers.Conv2D(filters=16, kernel_size=(10, 4), strides=2, padding='same', activation='tanh')(inputs)
    fl = tf.keras.layers.Flatten()(cn)
    fl = tf.keras.layers.Dense(512, activation='sigmoid')(fl)
    outputs = tf.keras.layers.Dense(1, activation='linear')(fl)
    model = tf.keras.models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='mse')
    return model


class AgentAC:
    Batch_Size = 128
    Max_Record_Size = 5000

    def __init__(self, shape, na, gama, alpha):
        self._input_shape = shape
        self._num_of_actions = na
        self._gama = gama
        self._alpha = alpha
        self._records = []
        self._input_shape = shape
        self._actor = Create_Actor(self._input_shape, self._num_of_actions)
        self._critic = Create_Critic(self._input_shape)
        self._count = 0
        self._update_interval = 10
        self._epsilon = 1.0
        self._delta = 1e-3
        self._loss_records = []
        self._ref = 1.0
        self._average_r = 0.0
        self._updated = True

    def enableLearning(self, updated):
        self._updated = False

    def setExploration(self, delta):
        self._delta = delta

    def get_greed_action(self, s):
        policy = self._actor.predict(s.reshape([1] + self._input_shape))
        a = np.argmax(policy)
        return a

    def getRandomAction(self):
        a = np.random.randint(0, self._num_of_actions)
        return a

    def getAction(self, s):
        seed = np.random.rand()
        if seed < self._epsilon:
            a = self.getRandomAction()
        else:
            a = self.get_greed_action(s)
        return a

    def updateNetworks(self):
        record_size = len(self._records)

        s_batch = np.zeros(([self.Batch_Size] + self._input_shape))
        a_batch = np.zeros((self.Batch_Size, 1), dtype='int32')
        r_batch = np.zeros((self.Batch_Size, 1))
        sp_batch = np.zeros(([self.Batch_Size] + self._input_shape))

        # select samples randomly
        index = np.random.choice(record_size, self.Batch_Size, replace=False)
        for n in range(0, self.Batch_Size):
            [s, a, r, sp] = self._records[index[n]]
            s_batch[n] = s
            a_batch[n] = a
            r_batch[n] = r
            sp_batch[n] = sp

        # calculate target values for Critic
        target = r_batch + self._gama * self._critic.predict(sp_batch)
        critic_loss = self._critic.fit(s_batch, target, batch_size=32, epochs=10, verbose=0).history['loss'][-1]

        # calculate advantages for Actor
        advantages = target - self._critic.predict(s_batch)
        actions_one_hot = tf.keras.utils.to_categorical(a_batch, num_classes=self._num_of_actions)
        actor_loss = self._actor.fit(s_batch, actions_one_hot, sample_weight=advantages.squeeze(), batch_size=32, epochs=10, verbose=0).history['loss'][-1]

        self._loss_records.append((critic_loss, actor_loss))

        return critic_loss, actor_loss

    def learning(self, s, a, r, sp):
        if not self._updated:
            self._ref = 0.5
            return

        exp = [s, a, r, sp]
        self._average_r = 0.99 * self._average_r + 0.01 * r
        self._ref = 0.5 / max(self._average_r, 0.1)
        print('ref=', self._ref)

        loss = (0, 0)
        self._records.append(exp)
        if self.getRecordSize() > self.Max_Record_Size:
            self._records.pop(0)

        if self.getRecordSize() >= self.Batch_Size:
            if self._count == 0:
                loss = self.updateNetworks()
            self._count = (self._count + 1) % self._update_interval

        self._epsilon = max(0, self._epsilon - self._delta)
        return loss

    def getRecordSize(self):
        return len(self._records)

    def saveModel(self, name):
        self._actor.save(name + '_actor')
        self._critic.save(name + '_critic')

    def loadModel(self, name):
        self._actor = tf.keras.models.load_model(name + '_actor')
        self._critic = tf.keras.models.load_model(name + '_critic')

    def saveRecord(self, name):
        N = self.getRecordSize()
        s_batch = np.zeros(([N] + self._input_shape))
        for n in range(0, N):
            [s, a, r, sp] = self._records[n]
            s_batch[n] = s
        np.savez(name, N=N, M=self._num_of_actions, s=s_batch)

    @property
    def input_shape(self):
        return self._input_shape

    @property
    def loss_records(self):
        return self._loss_records
