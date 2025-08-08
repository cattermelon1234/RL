import numpy as np
import gymnasium as gym
from time import sleep

q_table = np.load("q_table_taxi.npy")

env = gym.make("Taxi-v3", render_mode="ansi")
state, _= env.reset()
done = False

# Play the game using the learned Q-table
while not done:
    action = np.argmax(q_table[state])
    next_state, reward, done, _, _ = env.step(action)
    print(env.render())
    state = next_state
    sleep(0.5)

