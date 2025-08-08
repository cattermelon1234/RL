import gymnasium as gym
from gym import spaces
import numpy as np

class AntibodyEnv(gym.Env):
    def __init__(self, antibody_dataset, orcaa_predictor, max_steps=10):
        super(AntibodyEnv, self).__init__()
        
        self.antibody_dataset = antibody_dataset  # List of tuples (VH_seq, VL_seq)
        self.orcaa_predictor = orcaa_predictor    # Function: seq -> property score
        
        self.max_steps = max_steps
        self.current_step = 0
        
        # Example: total length = VH + VL (fixed length aligned by AHo)
        self.vh_length = len(antibody_dataset[0][0])
        self.vl_length = len(antibody_dataset[0][1])
        self.seq_length = self.vh_length + self.vl_length
        
        # Amino acids: 20 standard + maybe special tokens
        self.aa_list = list("ACDEFGHIKLMNPQRSTVWY")
        self.num_aa = len(self.aa_list)
        
        # Action space: choose position and new amino acid
        self.action_space = spaces.Discrete(self.seq_length * self.num_aa)
        
        # Observation space: one-hot encoded VH+VL sequence
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(self.seq_length, self.num_aa),
                                            dtype=np.float32)
        
        self.original_sequence = None  # Original concatenated VH+VL as list of chars
        self.current_sequence = None   # Current sequence mutated by actions

    def reset(self):
        # Randomly pick an antibody sequence from dataset
        vh_seq, vl_seq = self.antibody_dataset[np.random.randint(len(self.antibody_dataset))]
        self.original_sequence = list(vh_seq + vl_seq)
        self.current_sequence = self.original_sequence.copy()
        self.current_step = 0
        
        return self._seq_to_onehot(self.current_sequence)
    
    def step(self, action):
        self.current_step += 1
        
        # Decode action to position and new residue
        pos = action // self.num_aa
        aa_idx = action % self.num_aa
        new_aa = self.aa_list[aa_idx]
        
        # Mutate sequence at pos
        self.current_sequence[pos] = new_aa
        
        # Calculate reward via ORCAA (pass VH+VL sequences)
        vh_part = ''.join(self.current_sequence[:self.vh_length])
        vl_part = ''.join(self.current_sequence[self.vh_length:])
        reward = self.orcaa_predictor(vh_part, vl_part)
        
        # Optional penalty for divergence (e.g., Hamming distance)
        divergence = sum(1 for o, c in zip(self.original_sequence, self.current_sequence) if o != c)
        penalty = divergence * 0.1  # Tunable coefficient
        reward -= penalty
        
        # Done if max steps reached
        done = self.current_step >= self.max_steps
        
        obs = self._seq_to_onehot(self.current_sequence)
        
        return obs, reward, done, {}
    
    def _seq_to_onehot(self, seq):
        # Convert sequence string list to one-hot encoded np array
        onehot = np.zeros((self.seq_length, self.num_aa), dtype=np.float32)
        for i, aa in enumerate(seq):
            if aa in self.aa_list:
                idx = self.aa_list.index(aa)
                onehot[i, idx] = 1.0
        return onehot
