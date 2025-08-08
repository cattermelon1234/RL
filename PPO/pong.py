import gym
import torch
import torch.nn as nn
import numpy as np
import cv2
from collections import deque
from torch.distributions import Categorical

# --------------------
# ENV WRAPPERS
# --------------------

class PreprocessFrame(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0, 255, (84, 84, 1), dtype=np.uint8)

    def observation(self, obs):
        obs = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        obs = cv2.resize(obs, (84, 84), interpolation=cv2.INTER_AREA)
        return obs[:, :, None]

class FrameStack(gym.Wrapper):
    def __init__(self, env, k=4):
        super().__init__(env)
        self.k = k
        self.frames = deque([], maxlen=k)
        shp = env.observation_space.shape
        self.observation_space = gym.spaces.Box(0, 255, (shp[0], shp[1], k), dtype=np.uint8)

    def reset(self):
        obs = self.env.reset()
        for _ in range(self.k):
            self.frames.append(obs)
        return np.concatenate(self.frames, axis=-1)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.frames.append(obs)
        return np.concatenate(self.frames, axis=-1), reward, done, info

def make_env():
    env = gym.make("PongNoFrameskip-v4")
    env = PreprocessFrame(env)
    env = FrameStack(env, k=4)
    return env

# --------------------
# ACTOR-CRITIC NETWORK
# --------------------

class ActorCritic(nn.Module):
    def __init__(self, num_actions):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU()
        )
        self.fc = nn.Sequential(nn.Linear(7 * 7 * 64, 512), nn.ReLU())
        self.policy_head = nn.Linear(512, num_actions)
        self.value_head = nn.Linear(512, 1)

    def forward(self, x):
        x = x / 255.0
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return self.policy_head(x), self.value_head(x)

    def act(self, x):
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

# --------------------
# MAIN LOOP (COLLECT)
# --------------------

def collect_trajectory(env, model, steps=2048):
    obs = env.reset()
    obs = torch.tensor(obs).permute(2, 0, 1).unsqueeze(0).float().cuda()
    traj = {"obs": [], "actions": [], "log_probs": [], "values": [], "rewards": [], "dones": []}

    for _ in range(steps):
        with torch.no_grad():
            action, log_prob, _, value = model.act(obs)
        next_obs, reward, done, _ = env.step(action.item())

        traj["obs"].append(obs)
        traj["actions"].append(action)
        traj["log_probs"].append(log_prob)
        traj["values"].append(value)
        traj["rewards"].append(torch.tensor([reward], dtype=torch.float32).cuda())
        traj["dones"].append(torch.tensor([1 - done], dtype=torch.float32).cuda())

        obs = torch.tensor(next_obs).permute(2, 0, 1).unsqueeze(0).float().cuda()
        if done:
            obs = env.reset()
            obs = torch.tensor(obs).permute(2, 0, 1).unsqueeze(0).float().cuda()

    return traj

# --------------------
# TRAINING STARTER
# --------------------

if __name__ == "__main__":
    env = make_env()
    obs_space = env.observation_space.shape
    num_actions = env.action_space.n

    model = ActorCritic(num_actions).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-4)

    for iteration in range(10):  # Increase this for longer training
        traj = collect_trajectory(env, model)
        print(f"Collected {len(traj['obs'])} steps.")

        # TODO: Add GAE + PPO update here
        # (You can add this next based on our earlier explanation)

    print("Done collecting. Time to implement PPO update!")
