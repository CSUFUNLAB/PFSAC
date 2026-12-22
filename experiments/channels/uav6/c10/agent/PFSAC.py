import numpy as np
import tensorflow as tf
import random
from typing import List, Tuple
from agent.policy import getPolicy, executePolicy
from phylayer.environment import Environment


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

def soft_update(target, source, tau=0.005):
    for target_param, param in zip(target.trainable_variables, source.trainable_variables):
        target_param.assign(target_param * (1 - tau) + param * tau)

#全局变量Actor和Critic网络
shape = [1, 2, 1]

g_Actor = Create_Actor(shape,10*5)
g1_Critic = Create_Critic(shape)
g2_Critic = Create_Critic(shape)

class AgentPFSAC:
    Batch_Size = 128
    Max_Record_Size = 5000

    def __init__(self, shape, na, gama, alpha,tau=0.005):
        self._input_shape = shape
        self._num_of_actions = na
        self._gama = gama
        self._alpha = alpha
        self._records = []
        self._input_shape = shape
        self._actor = Create_Actor(self._input_shape, self._num_of_actions)
        self._critic1 = Create_Critic(self._input_shape)
        self._critic2 = Create_Critic(self._input_shape)
        self._critic1_target = Create_Critic(self._input_shape)
        self._critic2_target = Create_Critic(self._input_shape)
        self._count = 0
        self._update_interval = 10
        self._epsilon = 1.0
        self._delta = 1e-3
        self._loss_records = []
        self._ref = 1.0
        self._average_r = 0.0
        self._updated = True

        self.rand_percent = 80
        self.eta = 0.01
        self.weights = None
        self.start_phase = True
        self.num_pre_loss = 10
        self.threshold = 1e-3
        self._tau = tau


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
        taget_q1 = self._critic1_target.predict(sp_batch)
        taget_q2 = self._critic2_target.predict(sp_batch)
        target = r_batch + self._gama * np.minimum(taget_q1, taget_q2)
        critic1_loss = self._critic1.fit(s_batch, target, batch_size=32, epochs=10, verbose=0).history['loss'][-1]
        critic2_loss = self._critic2.fit(s_batch, target, batch_size=32, epochs=10, verbose=0).history['loss'][-1]

        # calculate advantages for Actor
        with tf.GradientTape() as tape:
            probs = self._actor(s_batch)
            probs = tf.clip_by_value(probs, 1e-8, 1.0)
            log_probs = tf.math.log(probs)

            q1 = self._critic1(s_batch)
            q2 = self._critic2(s_batch)
            q_min = tf.minimum(q1, q2)
            actor_loss = tf.reduce_mean(self._alpha * log_probs - q_min)

        grads = tape.gradient(actor_loss, self._actor.trainable_variables)
        self._actor.optimizer.apply_gradients(zip(grads, self._actor.trainable_variables))
        soft_update(self._critic1_target, self._critic1, self._tau)
        soft_update(self._critic2_target, self._critic2, self._tau)
        self._loss_records.append((critic1_loss, critic2_loss, actor_loss))
        return critic1_loss, critic2_loss, actor_loss



        return critic1_loss,critic2_loss, actor_loss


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
                # g_Critic.set_weights(self._critic.get_weights())
                self.adaptive_local_aggregation(g1_Critic, self._critic1)
                self.adaptive_local_aggregation(g2_Critic, self._critic2)
                loss = self.updateNetworks()
                self.soft_update_global_network()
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


    def adaptive_local_aggregation(self,
                                   global_model: tf.keras.Model,
                                   local_model: tf.keras.Model) -> None:
        """
        Generates the Dataloader for the randomly sampled local training data and
        preserves the lower layers of the update.

        Args:
            global_model: The received global/aggregated model.
            local_model: The trained local model.

        Returns:
            None.
        """
        # obtain the references of the parameters
        params_g = global_model.trainable_variables
        params = local_model.trainable_variables

        # deactivate ALA at the 1st communication iteration
        if tf.reduce_sum(params_g[0] - params[0]) == 0:
            return

        # temp local model only for weight learning
        model_t = tf.keras.models.clone_model(local_model)
        model_t.set_weights(local_model.get_weights())
        params_t = [tf.Variable(param) for param in model_t.trainable_variables]

        # compile the model
        model_t.compile(optimizer='adam', loss='mse')

        # initialize the weight to all ones in the beginning
        if self.weights is None:
            self.weights = [tf.Variable(tf.ones_like(param)) for param in params]

        # initialize all layers in the temp local model
        a = 0.3
        for param_t, param, param_g, weight in zip(params_t, params, params_g, self.weights):
            param_t.assign(param *(1 - a)+ (param_g - param) *a)

        # obtain initialized local model
        for param, param_t in zip(params, params_t):
            param.assign(param_t)

    def soft_update_global_network(self):
        """
        Soft updates the global network with the local model.
        """
        params_g1 = g1_Critic.trainable_variables
        params1 = self._critic1.trainable_variables

        params_g2 = g2_Critic.trainable_variables
        params2 = self._critic2.trainable_variables


        for param_g1, param1 in zip(params_g1, params1):
            param_g1.assign(param_g1 * (1 - self._tau) + param1 * self._tau)

        for param_g2, param2 in zip(params_g2, params2):
            param_g2.assign(param_g2 * (1 - self._tau) + param2 * self._tau)

    @property
    def input_shape(self):
        return self._input_shape

    @property
    def loss_records(self):
        return self._loss_records
