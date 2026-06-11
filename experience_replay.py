from collections import deque
import random

'''
Handles replay memory, max_len: Maximum no. of steps stored
seed can be used for replayability
batch_size is set from the yaml
'''


class ReplayMemory():
    def __init__(self, max_len, seed =None):
        self.memory = deque([],maxlen=max_len)
        if seed is not None:
            random.seed(seed)
            
    def append(self, transition):
        self.memory.append(transition)
        
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    def __len__(self):
        return len(self.memory)