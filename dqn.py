from __future__ import generator_stop
from exp_replay import ExperienceReplay
import numpy as np
import tensorflow as tf
import re
from processimage import processimage


class DQN:

    def __init__(self,
            env,
            batchsize=64,
            pic_size=(96, 96),
            num_frame_stack=3,
            gamma=0.95,
            frame_skip=3,
            train_freq=3,
            initial_epsilon=1,
            min_epsilon=0.05,
            render=False,
            epsilon_decay_steps=int(100000),
            min_experience_size=int(1000),
            experience_capacity=int(100000),
            target_network_update_freq=1000,
            regularization = 1e-6,
            optimizer_params = None,
            action_map=None
    ):
        self.exp_history = ExperienceReplay(
            num_frame_stack,
            capacity=experience_capacity,
            pic_size=pic_size
        )

        # in playing mode we don't store the experience to agent history
        # but this cache is still needed to get the current frame stack
        self.playing_cache = ExperienceReplay(
            num_frame_stack,
            capacity=num_frame_stack * 5 + 10,
            pic_size=pic_size
        )

        if action_map is not None:
            self.dim_actions = len(action_map)
        else:
            self.dim_actions = env.action_space.n

        self.target_network_update_freq = target_network_update_freq
        self.action_map = action_map
        self.env = env
        self.batchsize = batchsize
        self.num_frame_stack = num_frame_stack
        self.gamma = gamma
        self.frame_skip = frame_skip
        self.train_freq = train_freq
        self.initial_epsilon = initial_epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay_steps = epsilon_decay_steps
        self.render = render
        self.min_experience_size = min_experience_size
        self.pic_size = pic_size
        self.regularization = regularization
        # These default magic values always work with Adam
        self.global_step = tf.Variable(0, trainable=False, dtype=tf.int64)
        lr = 0.001
        self.optimizer_params = optimizer_params or dict(learning_rate=lr, epsilon=1e-7)

        self.do_training = True
        self.playing_epsilon = 0.0

        self.state_size = (self.num_frame_stack,) + self.pic_size
        self.global_counter = 0
        self.episode_counter = 0
        
        # TF2 models
        self.train_model = None
        self.target_model = None
        self.optimizer = None

    def build_graph(self):
        # Build train and target networks
        self.train_model = self.create_model("train")
        self.target_model = self.create_model("target")
        
        # Copy weights from train to target
        self.update_target_network()
        
        # Create optimizer
        self.optimizer = tf.keras.optimizers.Adam(**self.optimizer_params)

    def create_model(self, name):
        """Create a Keras model for the Q-network"""
        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(8, (7, 7), strides=4, activation='relu', 
                                  kernel_regularizer=tf.keras.regularizers.l2(self.regularization),
                                  input_shape=(self.pic_size[0], self.pic_size[1], self.num_frame_stack),
                                  name=f'{name}_conv1'),
            tf.keras.layers.MaxPooling2D(pool_size=2, strides=2),
            tf.keras.layers.Conv2D(16, (3, 3), strides=1, activation='relu',
                                  kernel_regularizer=tf.keras.regularizers.l2(self.regularization),
                                  name=f'{name}_conv2'),
            tf.keras.layers.MaxPooling2D(pool_size=2, strides=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(400, activation='relu',
                                 kernel_regularizer=tf.keras.regularizers.l2(self.regularization),
                                 name=f'{name}_dense1'),
            tf.keras.layers.Dense(self.dim_actions, activation=None,
                                 kernel_regularizer=tf.keras.regularizers.l2(self.regularization),
                                 name=f'{name}_output')
        ], name=name)
        return model

    # def check_early_stop(self, reward, totalreward):
    #     return False, 0.0

    def get_random_action(self):
        return np.random.choice(self.dim_actions)

    def get_epsilon(self):
        if not self.do_training:
            return self.playing_epsilon
        elif self.global_counter >= self.epsilon_decay_steps:
            return self.min_epsilon
        else:
            # linear decay
            r = 1.0 - self.global_counter / float(self.epsilon_decay_steps)
            return self.min_epsilon + (self.initial_epsilon - self.min_epsilon) * r

    @tf.function
    def train_step(self, prev_state, next_state, reward, actions, done_mask):
        """Single training step using TF2 eager execution"""
        with tf.GradientTape() as tape:
            # Get Q values from target network
            qsa_targets = self.target_model(next_state, training=False)
            
            # Get Q values from train network
            qsa_estimates = self.train_model(prev_state, training=True)
            
            # Calculate target Q values
            not_done = tf.cast(tf.logical_not(tf.cast(done_mask, tf.bool)), tf.float32)
            q_target = tf.reduce_max(qsa_targets, axis=-1) * self.gamma * not_done + reward
            
            # Get Q values for actions taken
            action_indices = tf.stack([tf.range(self.batchsize), actions], axis=1)
            q_estimates_for_input_action = tf.gather_nd(qsa_estimates, action_indices)
            
            # Calculate loss
            training_loss = tf.reduce_mean(tf.square(q_target - q_estimates_for_input_action))
            
            # Add regularization losses
            reg_loss = sum(self.train_model.losses)
            total_loss = training_loss + reg_loss
        
        # Apply gradients
        gradients = tape.gradient(total_loss, self.train_model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.train_model.trainable_variables))
        
        return total_loss

    def train(self):
        batch = self.exp_history.sample_mini_batch(self.batchsize)
        
        prev_state = tf.constant(batch["prev_state"], dtype=tf.float32)
        next_state = tf.constant(batch["next_state"], dtype=tf.float32)
        reward = tf.constant(batch["reward"], dtype=tf.float32)
        actions = tf.constant(batch["actions"], dtype=tf.int32)
        done_mask = tf.constant(batch["done_mask"], dtype=tf.int32)
        
        self.train_step(prev_state, next_state, reward, actions, done_mask)

    def play_episode(self, render, load_checkpoint):
        eh = (
            self.exp_history if self.do_training
            else self.playing_cache
        )
        total_reward = 0
        total_score = 0
        frames_in_episode = 0

        # Gym v2 reset returns (observation, info)
        result = self.env.reset()
        if isinstance(result, tuple):
            first_frame, _ = result
        else:
            first_frame = result
        first_frame_pp = processimage.process_image(first_frame)

        eh.start_new_episode(first_frame_pp)

        epsilon = self.get_epsilon()
        while True:
            if np.random.rand() > epsilon and not load_checkpoint:
                current_state = eh.current_state()[np.newaxis, ...]
                q_values = self.train_model(current_state, training=False)
                action_idx = tf.argmax(q_values[0]).numpy()
            elif not load_checkpoint:
                action_idx = self.get_random_action()
            elif load_checkpoint:
                current_state = eh.current_state()[np.newaxis, ...]
                q_values = self.train_model(current_state, training=False)
                action_idx = tf.argmax(q_values[0]).numpy()

            if self.action_map is not None:
                action = self.action_map[action_idx]
            else:
                action = action_idx

            reward = 0
            score = 0
            for _ in range(self.frame_skip):
                # Gym v2 step returns (observation, reward, terminated, truncated, info)
                step_result = self.env.step(action)
                if len(step_result) == 5:
                    observation, r, terminated, truncated, info = step_result
                    done = terminated or truncated
                else:
                    observation, r, done, info = step_result
                # No need to call render() in gym v2 with render_mode set


                score += r
                #Increase rewards on the last frames if reward is positive
                if r > 0:
                    r = r + frames_in_episode*0.2 #in 230 frames late game it adds +- 50 reward to tiles
                reward += r

                if done:
                    break

            early_done, punishment = self.check_early_stop(reward, total_reward, frames_in_episode)
            if early_done:
                reward += punishment

            done = done or early_done

            total_reward += reward
            total_score += score
            frames_in_episode += 1
            observation = processimage.process_image(observation)
            eh.add_experience(observation, action_idx, done, reward)

            if self.do_training:
                self.global_counter += 1
                self.global_step.assign_add(1)
                if self.global_counter % self.target_network_update_freq == 0:
                    self.update_target_network()
                train_cond = (
                    self.exp_history.counter >= self.min_experience_size and
                    self.global_counter % self.train_freq == 0
                )
                if train_cond:
                    self.train()

            if done:
                if self.do_training:
                    self.episode_counter += 1

                return total_score, total_reward, frames_in_episode, epsilon

    def update_target_network(self):
        """Copy weights from train network to target network"""
        self.target_model.set_weights(self.train_model.get_weights())

    def load_tf1_weights(self, checkpoint_path):
        """Load weights from TensorFlow 1.x checkpoint"""
        print("Loading TF1 checkpoint is not fully supported in TF2.")
        print("You may need to retrain or convert the checkpoint manually.")
