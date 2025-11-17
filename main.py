from __future__ import absolute_import, division, print_function, unicode_literals
from car_dqn import CarRacingDQN
import os
import tensorflow as tf
try:
    import gymnasium as gym
except ImportError:
    import gym
import _thread
import re
import sys
import numpy as np

#Ensure its running on GPU
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

load_checkpoint = False  # Set to True once you have Box2D working or have trained a new model
checkpoint_path = "Train_Test_Data/train24_checkpoint"
train_episodes = 15000
save_freq_episodes = train_episodes/100 ###############333
finished = False
opendir = checkpoint_path + '.txt'
text_results = open(opendir, "w")
# Set render based on whether we're loading a checkpoint (testing) or training
render = load_checkpoint

frame_skip = 3 #frame_skip number n. model is trained n to n times only
model_config = dict(
    min_epsilon=0.05,
    max_negative_rewards=8,
    min_experience_size=int(100), #######################################33
    experience_capacity=int(150000),
    num_frame_stack=frame_skip,
    frame_skip=frame_skip,
    train_freq=frame_skip,
    batchsize=64,
    epsilon_decay_steps=int(100000),
    target_network_update_freq=int(1000), #Updates the target network every 10000 global steps by copying them from the prediction network to the target network
    gamma=0.95,
    render=render,
)

dqn_scores = []
eps_history = []
avg_score_all = [0]

env = gym.make('CarRacing-v2', render_mode='human' if render else None)

dqn_agent = CarRacingDQN(env=env, **model_config)
dqn_agent.build_graph()

#Initialize save checkpoints
checkpoint = tf.train.Checkpoint(model=dqn_agent)
manager = tf.train.CheckpointManager(checkpoint, checkpoint_path, max_to_keep=1000)

#Choice to load checkpoints
if load_checkpoint:
    train_episodes = 150
    save_freq_episodes = 0
    print("loading the latest checkpoint from %s" % checkpoint_path)
    latest = manager.latest_checkpoint
    if latest:
        # Try to extract global counter from checkpoint path
        match = re.search(r"ckpt-(\d+)", latest)
        if match:
            dqn_agent.global_counter = int(match.group(1))
        checkpoint.restore(latest)
        print(f"Restored from {latest}")
    else:
        # Try old TF1 checkpoint format
        ckpt = tf.train.get_checkpoint_state(checkpoint_path)
        if ckpt and ckpt.model_checkpoint_path:
            print("Found TF1 checkpoint, attempting to load...")
            global_counter = int(re.findall(r"-(\d+)$", ckpt.model_checkpoint_path)[0])
            dqn_agent.global_counter = global_counter
            # TF1 checkpoints need manual variable mapping
            dqn_agent.load_tf1_weights(ckpt.model_checkpoint_path)
        else:
            print(f"No checkpoint found at {checkpoint_path}")
else:
    if checkpoint_path is not None:
        assert not os.path.exists(checkpoint_path), \
            "checkpoint path already exists but load_checkpoint is false"


def save_checkpoint():
    save_path = manager.save(checkpoint_number=dqn_agent.global_counter)
    print("saved to %s - %d" % (save_path, dqn_agent.global_counter))


def one_episode(eps_history,dqn_scores,avg_score_all,render,load_checkpoint):
    score, reward, frames, epsilon = dqn_agent.play_episode(render, load_checkpoint)

    eps_history.append(epsilon)

    dqn_scores.append(score)
    i = dqn_agent.episode_counter
    avg_score = np.mean(dqn_scores[max(0, i - 100):(i + 1)])
    avg_score_all.append(avg_score)
    max_avg_score = max(avg_score_all)
    if avg_score >= max_avg_score:
        new_max = ' => New HighScore! <= '
        highscore = True
    else:
        new_max = ''
        highscore = False



    strm = ("#> episode: %i | score: %.2f | total steps: %i | epsilon: %.5f | average 100 score: %.2f" %
            (i, score, dqn_agent.global_counter, epsilon, avg_score))

    print(strm + new_max)

    text_results = open(opendir, "a")
    text_results.write(strm + new_max + '\n')
    text_results.close()

    if not load_checkpoint:
        save_cond = (
            dqn_agent.episode_counter % save_freq_episodes == 0
            and checkpoint_path is not None
            and dqn_agent.do_training
        )
        if save_cond or (highscore and dqn_agent.episode_counter > 100):
            save_checkpoint()

    return eps_history,dqn_scores,avg_score_all

def input_thread(list):
    input("...enter to stop after current episode\n")
    list.append("OK")


def main_loop(eps_history,dqn_scores,avg_score_all,render,load_checkpoint):
    #call training loop
    list = []
    _thread.start_new_thread(input_thread, (list,))
    while True:
        if list:
            break
        if dqn_agent.do_training and dqn_agent.episode_counter >= train_episodes:

            break
        eps_history,dqn_scores,avg_score_all = one_episode(eps_history,dqn_scores,avg_score_all,render,load_checkpoint)

    print("done")
    text_results.close()
    exit()
    return eps_history,dqn_scores,avg_score_all


if train_episodes > 0 and dqn_agent.episode_counter < train_episodes and not load_checkpoint :
    print("now training... you can early stop with enter...")
    print("##########")
    sys.stdout.flush()
    main_loop(eps_history,dqn_scores,avg_score_all,render,load_checkpoint)
    save_checkpoint()
    print("ok training done")

else:
    print("now just playing...")
    sys.stdout.flush()
    main_loop(eps_history,dqn_scores,avg_score_all,render,load_checkpoint)


