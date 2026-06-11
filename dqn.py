from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


'''
An extremly basic MLP implementation, state and action dims taken from the environment metadata,'
hidden dim: Is set by hyperparams yaml, higher is set for flappy bird
'''
class  DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(DQN, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim) # Only 2 hidden layers
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


if __name__ == "__main__":
    # For testing purposes
    state_dim = 12
    action_dim = 2 
    model = DQN(state_dim, action_dim)
    state = torch.randn(10, state_dim)
    output = model(state)
    
    print(f"Input shape: {state.shape}")
    print(f"Output Q-values shape: {output.shape}")
    print(f"Q-values: {output}")
