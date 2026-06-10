import flappy_bird_gymnasium
import gymnasium
from dqn import DQN
import torch
from experience_replay import ReplayMemory
import itertools
import yaml
import random
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import argparse
from datetime import datetime, timedelta
device = "cuda" if torch.cuda.is_available() else "cpu"

import os 
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR,exist_ok=True)


class Agent():
    
    def __init__(self, hyperparams_set):
        with open("hyperparams.yaml", "r") as f:
            self.hyperparams = yaml.safe_load(f)[hyperparams_set]
        self.env_id = self.hyperparams["env_id"]
        self.replay_memory_size = self.hyperparams["replay_memmory_size"]
        self.batch_size = self.hyperparams["batch_size"]
        self.epsilon_init = self.hyperparams["epsilon_init"]
        self.epsilon_decay = self.hyperparams["epsilon_decay"]
        self.epsilon_min = self.hyperparams["epsilon_min"]
        self.network_sync_rate = self.hyperparams["network_sync_rate"]
        self.learning_rate = self.hyperparams["learning_rate"]
        self.discount_factor_g = self.hyperparams["discount_factor_g"]
        self.loss_fn = nn.MSELoss()
        self.optimizer = None
        self.stop = self.hyperparams["stop"]
        self.fcl = self.hyperparams["fcl"]
        
        self.LOG_FILE   = os.path.join(RUNS_DIR, f'{self.env_id}.log')
        self.MODEL_FILE = os.path.join(RUNS_DIR, f'{self.env_id}.pt')
        self.GRAPH_FILE = os.path.join(RUNS_DIR, f'{self.env_id}.png')
    
    def run(self, is_training=True, render=False):
        DATE_FORMAT = "%m-%d %H:%M:%S"
        if is_training:
            start_time = datetime.now()
            last_graph_update_time = start_time

            log_message = f"{start_time.strftime(DATE_FORMAT)}: Training starting..."
            print(log_message)
            with open(self.LOG_FILE, 'w') as file:
                file.write(log_message + '\n')
            
        
        
        # env = gymnasium.make("FlappyBird-v0", render_mode="human" if render else None, use_lidar=False)
        env = gymnasium.make("CartPole-v1", render_mode="human" if render else None)
        
        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n
        policy = DQN(num_states, num_actions,self.fcl).to(device)
        
        rewards_per_episode = []
        epsilon_history = []
        
        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            
            epsilon = self.epsilon_init
            
            target = DQN(num_states, num_actions,self.fcl).to(device)
            target.load_state_dict(policy.state_dict())
            self.optimizer = torch.optim.Adam(policy.parameters(),lr=self.learning_rate)
            
            steps=0
            best_reward = -999999
            
        else:
            policy.load_state_dict(torch.load(self.MODEL_FILE))
            policy.eval()
            
        for episode in itertools.count(): # Train indefinitely 
            # Reset env before each loop
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)
            
            terminated = False
            episode_reward = 0.0
            
            
            # Training Loop
            while (not terminated and episode_reward < self.stop) :
                
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.int64, device=device)
                    
                else:
                    with torch.no_grad():
                        # Convert 1D states to 2D 
                        action = policy(state.unsqueeze(0)).squeeze().argmax()
                
                # Processing:
                new_state, reward, terminated, _, info = env.step(action.item())
                episode_reward += reward
                
                
                new_state = torch.tensor(new_state, dtype=torch.float, device=device)
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                
                if is_training:
                    memory.append((state, action, new_state, reward, terminated))
                    steps+=1
                
                # Move to the next state
                state = new_state
                
            rewards_per_episode.append(episode_reward)
            
            if is_training:
                if episode_reward > best_reward:
                    log_message = f"{datetime.now().strftime(DATE_FORMAT)}: New best reward {episode_reward:0.1f} ({(episode_reward-best_reward)/best_reward*100:+.1f}%) at episode {episode}, saving model..."
                    print(log_message)
                    with open(self.LOG_FILE, 'a') as file:
                        file.write(log_message + '\n')
                    torch.save(policy.state_dict(),self.MODEL_FILE)
                    
                    
                    best_reward = episode_reward
                    
            current_time = datetime.now()
            if current_time - last_graph_update_time > timedelta(seconds=10):
                self.save_graph(rewards_per_episode, epsilon_history)
                last_graph_update_time = current_time

            
            
            if len(memory) > self.batch_size:
                
                batch_size = memory.sample(self.batch_size)
                self.optimise(batch_size, policy, target)
                
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min )
                epsilon_history.append(epsilon)
                
                if steps > self.network_sync_rate:
                    target.load_state_dict(policy.state_dict())
                    steps=0

    def save_graph(self, rewards_per_episode, epsilon_history):
        fig = plt.figure(1)

        # Plot average rewards (Y-axis) vs episodes (X-axis)
        mean_rewards = np.zeros(len(rewards_per_episode))
        for x in range(len(mean_rewards)):
            mean_rewards[x] = np.mean(rewards_per_episode[max(0, x-99):(x+1)])
        plt.subplot(121) # plot on a 1 row x 2 col grid, at cell 1
        # plt.xlabel('Episodes')
        plt.ylabel('Mean Rewards')
        plt.plot(mean_rewards)

        # Plot epsilon decay (Y-axis) vs episodes (X-axis)
        plt.subplot(122) # plot on a 1 row x 2 col grid, at cell 2
        # plt.xlabel('Time Steps')
        plt.ylabel('Epsilon Decay')
        plt.plot(epsilon_history)

        plt.subplots_adjust(wspace=1.0, hspace=1.0)

        # Save plots
        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)



                    
    def optimise(self, batch_size, policy, target):
        states, actions, new_states, rewards, terminations = zip(*batch_size)
        states = torch.stack(states)
        actions = torch.stack(actions)
        new_states = torch.stack(new_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        with torch.no_grad():
            target_q = rewards + (1-terminations) * self.discount_factor_g * target(new_states).max(dim=1)[0]

        current_q = policy(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()

        # Compute loss
        loss = self.loss_fn(current_q, target_q)

        # Optimize the model (backpropagation)
        self.optimizer.zero_grad()  # Clear gradients
        loss.backward()             # Compute gradients
        self.optimizer.step()       # Update network parameters i.e. weights and biases
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()

    dql = Agent(hyperparams_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)