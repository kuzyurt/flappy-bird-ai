# 📚 API Reference

> **Complete API documentation for the Flappy Bird AI Agent**

## 📋 Table of Contents

- [Core Classes](#core-classes)
- [Environment API](#environment-api)
- [Agent API](#agent-api)
- [Evaluation API](#evaluation-api)
- [Utility Functions](#utility-functions)
- [Configuration](#configuration)
- [Examples](#examples)

## 🏗️ Core Classes

### FlappyBirdEnv

OpenAI Gym-compatible environment for Flappy Bird.

```python
from src.flappy_bird_env import FlappyBirdEnv

class FlappyBirdEnv:
    def __init__(self, render_mode=None)
    def step(self, action)
    def reset(self, seed=None, options=None)
    def render(self)
    def close()
```

#### Constructor
```python
env = FlappyBirdEnv(render_mode="human")
```

**Parameters:**
- `render_mode` (str, optional): Rendering mode
  - `None`: No rendering (fastest)
  - `"human"`: Visual rendering for watching
  - `"rgb_array"`: Return RGB arrays (for recording)

#### Methods

##### `step(action)`
Execute one environment step.

```python
observation, reward, terminated, truncated, info = env.step(action)
```

**Parameters:**
- `action` (int): Action to take (0=do nothing, 1=jump)

**Returns:**
- `observation` (np.ndarray): State vector [bird_y, bird_vel, pipe_x, pipe_gap_y]
- `reward` (float): Reward for this step
- `terminated` (bool): Whether episode ended (bird crashed)
- `truncated` (bool): Whether episode was truncated (time limit)
- `info` (dict): Additional information

**Example:**
```python
env = FlappyBirdEnv()
obs, _ = env.reset()

for _ in range(1000):
    action = env.action_space.sample()  # Random action
    obs, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        obs, _ = env.reset()
```

##### `reset(seed=None, options=None)`
Reset environment to initial state.

```python
observation, info = env.reset(seed=42)
```

**Parameters:**
- `seed` (int, optional): Random seed for reproducibility
- `options` (dict, optional): Additional reset options

**Returns:**
- `observation` (np.ndarray): Initial state vector
- `info` (dict): Additional information

### FlappyBirdDQNAgent

Main agent class for training and evaluation.

```python
from src.dqn_agent import FlappyBirdDQNAgent

class FlappyBirdDQNAgent:
    def __init__(self)
    def create_environment(self, render=False)
    def train(self, total_timesteps, config="standard")
    def load_model(self, model_path)
    def save_model(self, save_path)
    def evaluate(self, num_episodes=10, render=False)
```

#### Constructor
```python
agent = FlappyBirdDQNAgent()
```

Creates a new agent instance with default settings.

#### Methods

##### `create_environment(render=False)`
Create a standardized environment.

```python
env = agent.create_environment(render=True)
```

**Parameters:**
- `render` (bool): Whether to enable visual rendering

**Returns:**
- `FlappyBirdEnv`: Configured environment instance

##### `train(total_timesteps, config="standard")`
Train the agent.

```python
agent.train(total_timesteps=100000, config="standard")
```

**Parameters:**
- `total_timesteps` (int): Number of training steps
- `config` (str): Training configuration
  - `"quick"`: Fast training (10K steps)
  - `"standard"`: Balanced training (100K steps)
  - `"intensive"`: Long training (500K+ steps)

**Example:**
```python
agent = FlappyBirdDQNAgent()

# Quick training
agent.train(total_timesteps=10000, config="quick")

# Save the trained model
agent.save_model("models/my_model.zip")
```

##### `load_model(model_path)`
Load a pre-trained model.

```python
agent.load_model("models/best_model.zip")
```

**Parameters:**
- `model_path` (str): Path to the model file (.zip)

##### `save_model(save_path)`
Save the current model.

```python
agent.save_model("models/my_model.zip")
```

**Parameters:**
- `save_path` (str): Path where to save the model

##### `evaluate(num_episodes=10, render=False)`
Evaluate the agent's performance.

```python
rewards, scores = agent.evaluate(num_episodes=5, render=True)
```

**Parameters:**
- `num_episodes` (int): Number of episodes to evaluate
- `render` (bool): Whether to show visual rendering

**Returns:**
- `rewards` (list): List of episode rewards
- `scores` (list): List of episode scores (pipes passed)

## 🧪 Evaluation API

### AgentEvaluator

Comprehensive evaluation and testing tools.

```python
from scripts.evaluate_agent import AgentEvaluator

class AgentEvaluator:
    def __init__(self, model_path)
    def quick_evaluation(self, num_episodes=10, render=False)
    def comprehensive_evaluation(self, num_episodes=50)
    def benchmark_test(self, duration_minutes=5)
    def play_demo_games(self, num_games=3, slow_demo=True)
```

#### Constructor
```python
evaluator = AgentEvaluator("models/best_model.zip")
```

**Parameters:**
- `model_path` (str): Path to the trained model

#### Methods

##### `quick_evaluation(num_episodes=10, render=False)`
Quick performance assessment.

```python
results = evaluator.quick_evaluation(num_episodes=10, render=False)
```

**Returns:**
```python
{
    'mean_reward': 45.2,
    'std_reward': 12.1,
    'mean_score': 8.5,
    'max_score': 15,
    'success_rate': 0.8  # Percentage with score > 0
}
```

##### `comprehensive_evaluation(num_episodes=50)`
Detailed performance analysis.

```python
summary, detailed_results = evaluator.comprehensive_evaluation(50)
```

**Returns:**
- `summary` (dict): Statistical summary
- `detailed_results` (list): Per-episode results

##### `benchmark_test(duration_minutes=5)`
Time-based performance test.

```python
results = evaluator.benchmark_test(duration_minutes=5)
```

**Returns:**
```python
{
    'total_episodes': 45,
    'total_time': 300.0,
    'episodes_per_minute': 9.0,
    'average_score': 12.3,
    'best_score': 28
}
```

##### `play_demo_games(num_games=3, slow_demo=True)`
Interactive demo with speed controls.

```python
evaluator.play_demo_games(num_games=3, slow_demo=True)
```

**Interactive Controls:**
- `1-6`: Change speed (1=slowest, 6=fastest)
- `SPACE`: Pause/Resume
- `ESC`: Quit
- `ENTER`: Start game

## ⚙️ Configuration

### Training Configurations

Pre-defined training configurations available:

```python
TRAINING_CONFIGS = {
    'quick': {
        'total_timesteps': 10000,
        'learning_rate': 1e-3,
        'buffer_size': 10000,
        'batch_size': 32,
        'target_update_interval': 500,
        'learning_starts': 100
    },
    'standard': {
        'total_timesteps': 100000,
        'learning_rate': 3e-4,
        'buffer_size': 50000,
        'batch_size': 64,
        'target_update_interval': 1000,
        'learning_starts': 500
    },
    'intensive': {
        'total_timesteps': 500000,
        'learning_rate': 3e-5,
        'buffer_size': 200000,
        'batch_size': 64,
        'target_update_interval': 1500,
        'learning_starts': 500
    }
}
```

### Custom Configuration

```python
# Create custom training configuration
custom_config = {
    'total_timesteps': 200000,
    'learning_rate': 5e-4,
    'buffer_size': 100000,
    'batch_size': 64,
    'target_update_interval': 1200,
    'learning_starts': 1000,
    'exploration_fraction': 0.1,
    'exploration_final_eps': 0.05
}

# Use with agent
agent = FlappyBirdDQNAgent()
agent.train(config=custom_config)
```

## 🔧 Utility Functions

### Environment Utilities

```python
from src.flappy_bird_env import FlappyBirdEnv

# Create environment with custom settings
env = FlappyBirdEnv(render_mode="human")

# Get environment information
print(f"Action space: {env.action_space}")
print(f"Observation space: {env.observation_space}")

# Check if environment is valid
from gymnasium.utils.env_checker import check_env
check_env(env)
```

### Model Utilities

```python
import os
from stable_baselines3 import DQN

# Load model directly
model = DQN.load("models/best_model.zip")

# Get model information
print(f"Policy: {model.policy}")
print(f"Learning rate: {model.learning_rate}")
print(f"Buffer size: {model.buffer_size}")

# Predict action
obs = env.reset()[0]
action, _states = model.predict(obs, deterministic=True)
```

## 📊 Examples

### Basic Training Example

```python
from src.dqn_agent import FlappyBirdDQNAgent

# Create and train agent
agent = FlappyBirdDQNAgent()
agent.train(total_timesteps=50000, config="standard")

# Save model
agent.save_model("models/my_trained_model.zip")

# Evaluate performance
rewards, scores = agent.evaluate(num_episodes=10, render=True)
print(f"Average score: {sum(scores) / len(scores):.1f}")
```

### Custom Environment Example

```python
from src.flappy_bird_env import FlappyBirdEnv
import numpy as np

# Create environment
env = FlappyBirdEnv(render_mode="human")

# Manual control loop
obs, _ = env.reset()
total_reward = 0

for step in range(1000):
    # Simple policy: jump if bird is falling
    action = 1 if obs[1] > 0 else 0  # obs[1] is bird velocity
    
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    
    if terminated or truncated:
        print(f"Episode ended. Score: {info.get('score', 0)}")
        obs, _ = env.reset()
        total_reward = 0

env.close()
```

### Evaluation Example

```python
from scripts.evaluate_agent import AgentEvaluator

# Load and evaluate model
evaluator = AgentEvaluator("models/best_model.zip")

# Quick evaluation
quick_results = evaluator.quick_evaluation(num_episodes=10)
print(f"Mean score: {quick_results['mean_score']:.1f}")

# Comprehensive evaluation
summary, details = evaluator.comprehensive_evaluation(num_episodes=50)
print(f"Success rate: {summary['success_rate']:.1%}")

# Interactive demo
evaluator.play_demo_games(num_games=3)
```

### Batch Processing Example

```python
import os
from src.dqn_agent import FlappyBirdDQNAgent

# Train multiple models with different configurations
configs = ["quick", "standard", "intensive"]

for config in configs:
    print(f"Training with {config} configuration...")
    
    agent = FlappyBirdDQNAgent()
    agent.train(config=config)
    
    # Save model
    model_path = f"models/{config}_model.zip"
    agent.save_model(model_path)
    
    # Quick evaluation
    rewards, scores = agent.evaluate(num_episodes=5)
    avg_score = sum(scores) / len(scores)
    
    print(f"{config} model - Average score: {avg_score:.1f}")
```

## 🐛 Error Handling

### Common Exceptions

```python
try:
    agent = FlappyBirdDQNAgent()
    agent.load_model("nonexistent_model.zip")
except FileNotFoundError:
    print("Model file not found!")

try:
    env = FlappyBirdEnv()
    obs, _ = env.reset()
    action = 5  # Invalid action (only 0 or 1 allowed)
    env.step(action)
except ValueError as e:
    print(f"Invalid action: {e}")

try:
    agent.train(total_timesteps=-1000)  # Invalid timesteps
except ValueError as e:
    print(f"Invalid training parameter: {e}")
```

### Best Practices

1. **Always check file existence** before loading models
2. **Validate parameters** before training
3. **Use try-catch blocks** for robust error handling
4. **Check environment compatibility** with `check_env()`
5. **Monitor memory usage** during training

---

**For more examples, see the `examples/` directory! 📖**