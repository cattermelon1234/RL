from collections import deque
import random

class ReplayBuffer:
    def __init__(self, capacity, seed=None):
        self.buffer = deque([], maxlen=capacity)

        if seed is not None:
            random.seed(seed)

    def add(self, transition):
        """Add a transition to the replay buffer."""
        self.buffer.append(transition)

    def sample(self, batch_size):
        """Sample a batch of transitions from the replay buffer."""
        if len(self.buffer) < batch_size:
            raise ValueError("Not enough samples in the buffer to sample a batch.")
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        """Return the current size of the replay buffer."""
        return len(self.buffer)