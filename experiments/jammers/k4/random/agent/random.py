import numpy as np
import tensorflow as tf

from agent.policy import getPolicy, executePolicy


def Create_CNN(shape, out_dim):
    inputs = tf.keras.Input(shape=shape)

    cn = tf.keras.layers.Conv2D(filters=16, kernel_size=(10, 4), strides=2,
                                padding='same', activation='tanh')(inputs)

    fl = tf.keras.layers.Flatten()(cn)
    fl = tf.keras.layers.Dense(512, activation='sigmoid')(fl)
    outputs = tf.keras.layers.Dense(out_dim, activation='linear')(fl)  # for q learning, linear is very important
    model = tf.keras.models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam',
                  loss='mse')  # categorical_cross entropy
    return model


class AgentRandom:
    Batch_Size = 128
    Max_Record_Size = 5000

    def __init__(self, shape, na, gama, alpha):
        self._input_shape = shape
        self._num_of_actions = na
        self._gama = gama
        self._alpha = alpha
        self._records = []
        self._input_shape = shape
        self._model = Create_CNN(self._input_shape, self._num_of_actions)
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
        q_sa = self._model.predict(s.reshape([1] + list(self._input_shape)))
        print('q=', q_sa)
        a = np.argmax(q_sa)
        return a

    def getRandomAction(self):
        a = np.random.randint(0, self._num_of_actions)
        return a

    # def getAction(self, s):
    #     seed = np.random.rand()
    #     if seed < self._epsilon:
    #         a = self.getRandomAction()
    #     else:
    #         a = self.get_greed_action(s)
    #     return a

    def getAction(self, s):
        a = self.getRandomAction()
        return a

    def learning(self, s, a, r, sp):  #

        return s




    @property
    def input_shape(self):
        return self._input_shape

    @property
    def loss_records(self):
        return self._loss_records
