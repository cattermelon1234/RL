import gymnasium as gym
import time
import numpy as np
from dqn import DQN  # Assuming DQN is defined in dqn.py
from torch import optim
from replay import ReplayBuffer
import itertools as it
import yaml
import random
import torch
import torch.nn as nn
import os 
import matplotlib
from datetime import datetime
from datetime import timedelta
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATE_FORMAT = "%m-%d %H:%M:%S"
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

matplotlib.use('Agg')
                
class Agent:
    def __init__(self, hyperparameter_set):
        with open("hyperparameters.yaml", "r") as file:
            all_hyperparameter_sets = yaml.safe_load(file)
            hyperparams = all_hyperparameter_sets[hyperparameter_set]

        self.hyperparameter_set = hyperparameter_set
        self.env_id = hyperparams["env_id"]
        self.replay_buffer_size = hyperparams["replay_buffer_size"]
        self.network_sync_rate = hyperparams["network_sync_rate"]
        self.stop_on_reward = hyperparams["stop_on_reward"]
        self.mini_batch_size = hyperparams["mini_batch_size"]
        self.epsilon_init = hyperparams["epsilon_init"]
        self.epsilon_decay = hyperparams["epsilon_decay"]
        self.epsilon_min = hyperparams["epsilon_min"]
        self.learning_rate_a = hyperparams["learning_rate_a"]
        self.discount_factor_g = hyperparams["discount_factor_g"]
        self.fc1_nodes = hyperparams['fc1_nodes']

        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        self.LOG_FILE = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.log')
        self.MODEL_FILE = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.pt')
        self.GRAPH_FILE = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.png')

    def save_graph(self, rewards_per_episode, epsilon_history):
        plt.figure(figsize=(12, 6))

        # Plot rewards per episode
        plt.subplot(2, 1, 1)
        plt.plot(rewards_per_episode, label="Reward per Episode")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title(f"Rewards Over Time - {self.hyperparameter_set}")
        plt.grid(True)
        plt.legend()

        # Plot epsilon decay
        plt.subplot(2, 1, 2)
        plt.plot(epsilon_history, label="Epsilon")
        plt.xlabel("Episode")
        plt.ylabel("Epsilon")
        plt.title(f"Epsilon Decay - {self.hyperparameter_set}")
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        plt.savefig(self.GRAPH_FILE)
        plt.close()

    def run(self, render=False, is_training=True):
        env = gym.make("CartPole-v1", render_mode="human" if render else None)
        action_space = env.action_space.n
        state_space = env.observation_space.shape[0]
        done = False
        rewards_per_episode = []
        dqn = DQN(state_space, action_space, self.fc1_nodes).to(device)

        if is_training:
            epsilon_history = []
            start_time = datetime.now()
            last_graph_update = start_time
            log_message = f"{start_time.strftime(DATE_FORMAT)}: Training starting..."
            print(log_message)
            with open(self.LOG_FILE, 'w') as file:
                file.write(log_message + '\n')
            epsilon = self.epsilon_init
            replay_buffer = ReplayBuffer(capacity=self.replay_buffer_size)
            self.optimizer = torch.optim.Adam(dqn.parameters(), lr=self.learning_rate_a)

            steps = 0

            target_dqn = DQN(state_space, action_space, self.fc1_nodes).to(device)
            target_dqn.load_state_dict(dqn.state_dict())
            best_reward = -9999999
        
        else:
            dqn.load_state_dict(torch.load(self.MODEL_FILE))
            dqn.eval()
            epsilon = self.epsilon_min

        for episode in it.count():
            state, _ = env.reset()
            # convert state to a tensor
            state = torch.tensor(state, dtype=torch.float, device=device)
            ep_reward = 0.0
            done = False
            while (not done and ep_reward < self.stop_on_reward):
                if random.random() < epsilon: 
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.int64, device=device)
                else: 
                    with torch.no_grad():
                        # Use the DQN to predict the best action
                        action = np.argmax(dqn(torch.unsqueeze(state, dim=0)).squeeze()) #unsqueeze to add batch dimension
                        # action is a tensor, we need action.item() to get the value of the tensor

                next_state, reward, done, _, info = env.step(action.item())
                ep_reward += reward
                next_state = torch.tensor(next_state, dtype=torch.float, device=device)
                reward = torch.tensor(reward, dtype=torch.float, device=device)

                if is_training:
                    replay_buffer.add((state, action, reward, next_state, done))
                    steps += 1
                
                state = next_state
            rewards_per_episode.append(ep_reward)

            if is_training:
                if ep_reward > best_reward:
                    log_message = f"{datetime.now().strftime(DATE_FORMAT)}: New best reward {ep_reward:0.1f} ({(ep_reward-best_reward)/best_reward*100:+.1f}%) at episode {episode}, saving model..."
                    print(log_message)
                    with open(self.LOG_FILE, 'a') as file:
                        file.write(log_message + '\n')
                    
                    torch.save(dqn.state_dict(), self.MODEL_FILE)
                    best_reward = ep_reward
                
                current_time = datetime.now()
                if current_time - last_graph_update > timedelta(seconds=10):
                    self.save_graph(rewards_per_episode, epsilon_history)
                    last_graph_update = current_time
                
                if len(replay_buffer) > self.mini_batch_size:
                    mini_batch = replay_buffer.sample(self.mini_batch_size)
                    self.optimize(mini_batch, dqn, target_dqn)

                    epsilon = max(self.epsilon_min, epsilon * self.epsilon_decay)
                    epsilon_history.append(epsilon)

                    if steps > self.network_sync_rate:
                        target_dqn.load_state_dict(dqn.state_dict())
                        steps = 0

    def optimize(self, mini_batch, dqn, target_dqn):
        states, actions, rewards, next_states, dones = zip(*mini_batch)
        states = torch.stack(states)
        actions = torch.stack(actions)
        rewards = torch.stack(rewards)
        next_states = torch.stack(next_states)
        dones = torch.tensor(dones).float().to(device)

        with torch.no_grad():
            # calculate the target Q-values using the target DQN
            target_q = rewards + (1 - dones) * self.discount_factor_g * target_dqn(next_states).max(dim=1)[0]
        current_q = dqn(states).gather(1, actions.unsqueeze(dim=1)).squeeze()

        # calculate the loss of this transition
        loss = self.loss_fn(current_q, target_q)

        # perform SGD step on the DQN
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

if __name__ == "__main__":
    agent = Agent("cartpole1")
    agent.run(render=True, is_training=True)
    print("Training finished.")