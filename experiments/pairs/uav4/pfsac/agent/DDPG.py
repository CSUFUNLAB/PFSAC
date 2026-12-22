import numpy as np
import tensorflow as tf
from agent.policy import getPolicy, executePolicy


def Create_Actor(shape, action_dim):
    inputs = tf.keras.Input(shape=shape)
    cn = tf.keras.layers.Conv2D(filters=16, kernel_size=(10, 4), strides=2, padding='same', activation='tanh')(inputs)
    fl = tf.keras.layers.Flatten()(cn)
    fl = tf.keras.layers.Dense(512, activation='sigmoid')(fl)
    outputs = tf.keras.layers.Dense(action_dim, activation='tanh')(fl)  # Actions for MADDPG are continuous
    model = tf.keras.models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001))  # Change lr to learning_rate
    return model


def Create_Critic(shape, action_dim):
    state_inputs = tf.keras.Input(shape=shape)
    action_inputs = tf.keras.Input(shape=(action_dim,))
    combined = tf.keras.layers.concatenate([tf.keras.layers.Flatten()(state_inputs), action_inputs])

    fl = tf.keras.layers.Dense(512, activation='sigmoid')(combined)
    outputs = tf.keras.layers.Dense(1, activation='linear')(fl)  # Q-value
    model = tf.keras.models.Model([state_inputs, action_inputs], outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')  # Change lr to learning_rate
    return model


class AgentMADDPG:
    Batch_Size = 128
    Max_Record_Size = 5000

    def __init__(self, shape, action_dim, gamma, alpha):
        self._input_shape = shape
        self._action_dim = action_dim
        self._gamma = gamma
        self._alpha = alpha
        self._records = []
        self._actor = Create_Actor(self._input_shape, self._action_dim)
        self._critic = Create_Critic(self._input_shape, self._action_dim)
        self._target_actor = Create_Actor(self._input_shape, self._action_dim)
        self._target_critic = Create_Critic(self._input_shape, self._action_dim)
        self._update_target_networks()
        self._epsilon = 1.0
        self._delta = 1e-3
        self._loss_records = []

    def _update_target_networks(self):
        self._target_actor.set_weights(self._actor.get_weights())
        self._target_critic.set_weights(self._critic.get_weights())

    def enableLearning(self, updated):
        self._updated = False

    def setExploration(self, delta):
        self._delta = delta

    def getAction(self, state):
        state = state.reshape([1] + self._input_shape)
        action = self._actor.predict(state)
        return action[0]

    def get_random_action(self):
        return np.random.uniform(-1, 1, self._action_dim)

    def update(self):
        if len(self._records) < self.Batch_Size:
            return

        batch = np.random.choice(self._records, self.Batch_Size, replace=False)
        states, actions, rewards, next_states = zip(*batch)

        states = np.array(states)
        actions = np.array(actions)
        rewards = np.array(rewards).reshape(-1, 1)
        next_states = np.array(next_states)

        # Update Critic
        target_actions = self._target_actor.predict(next_states)
        future_rewards = self._target_critic.predict([next_states, target_actions])

        targets = rewards + self._gamma * future_rewards
        self._critic.fit([states, actions], targets, verbose=0)

        # Update Actor
        with tf.GradientTape() as tape:
            new_actions = self._actor(states)
            critic_value = self._critic([states, new_actions])
            actor_loss = -tf.reduce_mean(critic_value)
        actor_grads = tape.gradient(actor_loss, self._actor.trainable_variables)
        self._actor.optimizer.apply_gradients(zip(actor_grads, self._actor.trainable_variables))

        self._update_target_networks()

    def learning(self, state, action, reward, next_state):
        self._records.append((state, action, reward, next_state))
        if len(self._records) > self.Max_Record_Size:
            self._records.pop(0)
        self.update()

    def saveModel(self, actor_name, critic_name):
        self._actor.save(actor_name)
        self._critic.save(critic_name)

    def loadModel(self, actor_name, critic_name):
        self._actor = tf.keras.models.load_model(actor_name)
        self._critic = tf.keras.models.load_model(critic_name)
        self._update_target_networks()

    @property
    def input_shape(self):
        return self._input_shape

    @property
    def loss_records(self):
        return self._loss_records
