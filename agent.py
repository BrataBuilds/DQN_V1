import gymnasium
import flappy_bird_gymnasium 
from dqn import DQN
import torch
from experience_replay import ReplayMemory
import itertools
import yaml
import random
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import argparse
from datetime import datetime, timedelta
import os 

# Sometimes cuda can cause issues, switch to cpu only 
device = "cuda" if torch.cuda.is_available() else "cpu"

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

class Agent():
    
    # Load the params from the yaml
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
        self.optimizer = None # Initialised later
        self.stop = self.hyperparams["stop"]
        self.fcl = self.hyperparams["fcl"]
        
        self.LOG_FILE   = os.path.join(RUNS_DIR, f'{self.env_id}.log')
        self.MODEL_FILE = os.path.join(RUNS_DIR, f'{self.env_id}.pt')
        self.GRAPH_FILE = os.path.join(RUNS_DIR, f'{self.env_id}.png')
    
    def run(self, is_training=True, render=False):
        # Start logging 
        DATE_FORMAT = "%m-%d %H:%M:%S"
        if is_training:
            start_time = datetime.now()
            last_graph_update_time = start_time

            log_message = f"{start_time.strftime(DATE_FORMAT)}: Training starting..."
            print(log_message)
            with open(self.LOG_FILE, 'w') as file:
                file.write(log_message + '\n')
                
        # Choose the environment to run
        env = gymnasium.make("FlappyBird-v0", render_mode="human" if render else None, use_lidar=False)
        # env = gymnasium.make("CartPole-v1", render_mode="human" if render else None)
        
        # Number of inputs 
        num_states = env.observation_space.shape[0]
        # Number of outputs 
        num_actions = env.action_space.n
        # Load the models into the active network
        policy = DQN(num_states, num_actions, self.fcl).to(device)
        
        rewards_per_episode = []
        epsilon_history = []
        
        if is_training:
            # Store the agent's past experiences
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init
            
            target = DQN(num_states, num_actions, self.fcl).to(device)
            target.load_state_dict(policy.state_dict())
            self.optimizer = torch.optim.Adam(policy.parameters(), lr=self.learning_rate)
            
            steps = 0
            best_reward = -999999
            
        else:
            policy.load_state_dict(torch.load(self.MODEL_FILE, map_location=device))
            policy.eval()
        
        # Run training loop until max reward is hit or infinity
        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)
            
            done = False 
            episode_reward = 0.0
            
            # Training Loop
            while (not done and episode_reward < self.stop):
                
                # Start the agent with random actions 
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.int64, device=device)
                else:
                    with torch.no_grad():
                        action = policy(state.unsqueeze(0)).squeeze().argmax()
                
                # Executing the chosen move
                new_state, reward, terminated, truncated, info = env.step(action.item())
                # Prevent hitting the ceiling in the early runs
                # if reward == -0.5:
                #     reward = -2.0
                # elif reward == -1.0 :
                #     reward = -10.0
                done = terminated or truncated
                episode_reward += reward
                
                new_state = torch.tensor(new_state, dtype=torch.float, device=device)
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                
                if is_training:
                    # Save details in the replay memory buffer
                    memory.append((state, action, new_state, reward, terminated))
                    steps += 1
                    
                    # Network Optimization step
                    if len(memory) > self.batch_size:
                        batch = memory.sample(self.batch_size)
                        self.optimise(batch, policy, target)
                        
                        epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                        
                        if steps > self.network_sync_rate:
                            target.load_state_dict(policy.state_dict())
                            steps = 0

                # Move to the next state
                state = new_state
                
            # End of da Episode 
            rewards_per_episode.append(episode_reward)
            
            if is_training:
                epsilon_history.append(epsilon) 

                # Save model when a new best reward is obtained, 
                if episode_reward > best_reward:
                    pct_increase = ((episode_reward - best_reward) / abs(best_reward) * 100) if best_reward != 0 else 0
                    log_message = f"{datetime.now().strftime(DATE_FORMAT)}: New best reward {episode_reward:0.1f} ({pct_increase:+.1f}%) at episode {episode}, saving model..."
                    print(log_message)
                    with open(self.LOG_FILE, 'a') as file:
                        file.write(log_message + '\n')
                    torch.save(policy.state_dict(), self.MODEL_FILE)
                    
                    best_reward = episode_reward
                    
            current_time = datetime.now()
            # Update graph every 10 seconds 
            if is_training and (current_time - last_graph_update_time > timedelta(seconds=10)):
                self.save_graph(rewards_per_episode, epsilon_history)
                last_graph_update_time = current_time
                
            # Exit after reaching the ma score during inferencing
            if not is_training and episode_reward >= self.stop:
                print(f"Target score of {self.stop} reached. Evaluation complete.")
                break

    # Draw sum graphs
    def save_graph(self, rewards_per_episode, epsilon_history):
        fig = plt.figure(1)

        mean_rewards = np.zeros(len(rewards_per_episode))
        for x in range(len(mean_rewards)):
            mean_rewards[x] = np.mean(rewards_per_episode[max(0, x-99):(x+1)])
            
        plt.subplot(121) 
        plt.ylabel('Mean Rewards')
        plt.plot(mean_rewards)

        plt.subplot(122) 
        plt.ylabel('Epsilon Decay')
        plt.plot(epsilon_history)

        plt.subplots_adjust(wspace=0.4, hspace=1.0) # Tweaked wspace for better readability

        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)

    def optimise(self, batch, policy, target):
        states, actions, new_states, rewards, terminations = zip(*batch)
        states = torch.stack(states)
        actions = torch.stack(actions)
        new_states = torch.stack(new_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)
        
        # q calculations

        with torch.no_grad():
            # DQN
            # target_q = rewards + (1 - terminations) * self.discount_factor_g * target(new_states).max(dim=1)[0]
            # DDQN
            best_actions = policy(new_states).argmax(dim=1)
            target_q = rewards + (1-terminations) * self.discount_factor_g * target(new_states).gather(dim=1, index=best_actions.unsqueeze(dim=1)).squeeze()

        current_q = policy(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()  
        loss.backward()             
        self.optimizer.step()       


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='Key of the hyperparameters set in yaml')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()

    dql = Agent(hyperparams_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True,render=False)
    else:
        dql.run(is_training=False, render=True)