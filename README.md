# FlappyRL
DQN implementation using pytorch to run cartpole and play flappy bird

## 1. Intro
For a long time I wanted to make a RL based project and I decided to start small and work with a simple DQN that can play flappy bird. I would like to thank [Johnny Code](https://youtube.com/playlist?list=PL58zEckBH8fCMIVzQCRSZVPUp3ZAVagWi&si=y8V6JFlbmDJj_SF2) for his amazing tutorial. Environment was acquired from [Gynasium](https://github.com/markub3327/flappy-bird-gymnasium). I am quite happy with how it turned out, after using a DDQN configuration, I ran for it about 20 mins for around 8000 episodes and the model was easily able to clear over 200 levels (as by a max score).

<p align="center">
  <img src="./runs/gameplay.gif" width="250" height="400" alt="Gameplay preview">
</p>

## 2. Setup 

### Prerequisites

Ensure you have `uv` installed on your system. 

#### On Windows.
```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
#### Linux
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

```

### Installation & Running the Agent

1. **Clone the repository** 
```bash
git clone https://github.com/BrataBuilds/DQN_V1
cd DQN_V1
```
2. **Install dependencies:** 
> Note this installs the cuda version of torch
```bash
uv sync
```
If you want to use the cpu version of torch type:
```bash
uv add "torch>=2.12.0" "torchvision>=0.27.0"
```


3. **Execute the training loop:** Run the agent using `uv run`, passing the target environment profile defined in the `hyperparams.yaml` file.

```bash
uv run agent.py flappybird_1
```
If you want to execute the cartpole configuration:
```python
env = gymnasium.make("FlappyBird-v0", render_mode="human" if render else None, use_lidar=False)
# env = gymnasium.make("CartPole-v1", render_mode="human" if render else None)
```
Uncomment the second line and comment out the first one. Then type:
```bash
uv run agent.py cartpole1
```

## 3. Math stuff

This project implements both Deep Q-Networks (DQN) and Double Deep Q-Networks (DDQN).

### Standard Deep Q-Network (DQN)

In standard Q-learning, the agent seeks to learn a policy that maximizes the total expected future reward. The Q-value, $Q(s, a)$, represents the expected cumulative reward of taking action $a$ in state $s$. DQN approximates this function using a neural network parametrized by $\theta$.

The target Q-value in a standard DQN is calculated using the **Bellman Equation**:


$$Y_t^{DQN} = R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a'; \theta_{target})$$

* $R_{t+1}$: The immediate reward received after taking an action.
* $\gamma$: The discount factor (between 0 and 1), representing the importance of long-term rewards over immediate ones.
* $\theta_{target}$: The weights of a separate "Target Network" that is updated less frequently than the main policy network to ensure stable training.

**The Flaw of Standard DQN (Overestimation Bias):**
Because standard DQN uses the same network ($\theta_{target}$) to both *select* the best future action and *evaluate* its value, it is highly susceptible to overestimation. 

```python
target_q = rewards + (1 - terminations) * self.discount_factor_g * target(new_states).max(dim=1)[0]

```

### Double Deep Q-Network (DDQN)

DDQN solves this overestimation bias by decoupling the action **selection** process from the action **evaluation** process.

Instead of taking the max over the Target Network, DDQN uses the active Policy Network ($\theta$) to pick what it thinks is the best action, but strictly uses the Target Network ($\theta_{target}$) to evaluate how much that action is actually worth:


$$Y_t^{DDQN} = R_{t+1} + \gamma Q(S_{t+1}, \arg\max_{a} Q(S_{t+1}, a; \theta); \theta_{target})$$

The networks are optimized by minimizing the Mean Squared Error (MSE) between the predicted Q-values and the target Q-values:

$$L(\theta) = \mathbb{E}\left[ \left( Y_t - Q(S_t, A_t; \theta) \right)^2 \right]$$

---

```python
best_actions = policy(new_states).argmax(dim=1)
target_q = rewards + (1-terminations) * self.discount_factor_g * target(new_states).gather(dim=1, index=best_actions.unsqueeze(dim=1)).squeeze()

```

## 4 Performance Analysis

The following plots visualize the training progression of the DDQN agent on the `FlappyBird-v0` environment over roughly 8,000 episodes.


![Plots](./runs/FlappyBird-v0.png)

### Plot 1: Epsilon Decay (Right Graph)

The Epsilon variable controls the Exploration vs. Exploitation tradeoff.

* **The Curve:** The agent follows a smooth exponential decay curve, bottoming out at its minimum value (around $\epsilon = 0.01$) near **Episode 2000**.
* **Impact:** After Episode 2000, the agent is acting almost entirely on the predictions of its neural network.

### Plot 2: Mean Rewards Progression (Left Graph)

The reward graph perfectly illustrates the distinct phases of deep reinforcement learning in a complex spatial environment.

* **Phase 1: Episodes 0 - 1000**
The rewards start heavily in the negative (around -10). The agent always moves to the top edge of the screen.
* **Phase 2: Episodes 1000 - 5500**
Despite epsilon reaching its minimum around episode 2000, the reward curve completely flatlines for the next 3,500 episodes. This is the hardest phase of Flappy Bird training. The agent has learned how to hover in the middle and stay alive for a few frames avoiding the immediate death penalty, but its  has not yet firgured how to  navigate through a pipe gap.
* **Phase 3: The Breakthrough (Episodes 5500+)**
Around episode 5500, the network finally correlates its Y-axis position with the pipe gap coordinates. It violently breaks out of the plateau, skyrocketing from ~5 up to **peaks exceeding 50**. A mean reward of 50 indicates the agent is successfully navigating dozens of pipes consecutively. 



## Input layer (contains - the current game state)
- the last pipe's horizontal position
- the last top pipe's vertical position
- the last bottom pipe's vertical position
- the next pipe's horizontal position
- the next top pipe's vertical position
- the next bottom pipe's vertical position
- the next next pipe's horizontal position
- the next next top pipe's vertical position
- the next next bottom pipe's vertical position
- player's vertical position
- player's vertical velocity
- player's rotation
## Hidden layers : Fully connected layers 
Taken from the yaml.
## Output layers (action performed)
- 0 - do nothing
- 1 - flap

