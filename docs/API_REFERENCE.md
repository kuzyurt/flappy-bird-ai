# API Reference

Reference for the core Python modules and evaluation helpers in **Flappy Bird AI**.

## Core Classes

### `FlappyBirdEnv` (`src/flappy_bird_env.py`)

Low-level environment wrapper around `Game` (`src/flappy_bird.py`).

```python
from src.flappy_bird_env import FlappyBirdEnv

env = FlappyBirdEnv(render=False, reward_mode="sparse")
state = env.reset()  # np.ndarray of shape (4,)
next_state, reward, done, info = env.step(action)  # action in {0, 1}
env.render()
env.close()
```

- **`__init__(render=False, reward_mode="sparse")`**:
  - `render` (`bool`): Whether `env.render()` pumps Pygame events and draws frames.
  - `reward_mode` (`str`): `"sparse"` (`+1.0` per pipe, `-1.0` on death, `0.0` otherwise) or `"shaped"`.
- **`reset() -> np.ndarray`**: Resets game state and returns the 4-element normalized observation vector.
- **`step(action: int) -> tuple[np.ndarray, float, bool, dict]`**: Advances one frame (`action=1` jumps, `action=0` coasts). `info` contains `score`, `bird_y`, and `bird_velocity`.

### `FlappyBirdGymEnv` (`src/dqn_agent.py`)

Gymnasium-compatible (`gymnasium.Env`) wrapper around `FlappyBirdEnv`.

```python
from src.dqn_agent import FlappyBirdGymEnv
from gymnasium.utils.env_checker import check_env

env = FlappyBirdGymEnv(render_mode=None, reward_mode="sparse")
check_env(env)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

- `observation_space`: `Box(low=[0.0, -1.0, 0.0, -1.0], high=[1.0, 1.0, 1.0, 1.0], dtype=np.float32)`
- `action_space`: `Discrete(2)` (`0`: wait, `1`: jump)

### `FlappyBirdDQNAgent` (`src/dqn_agent.py`)

High-level wrapper around Stable-Baselines3 `DQN`.

```python
from src.dqn_agent import FlappyBirdDQNAgent

agent = FlappyBirdDQNAgent(
    learning_rate=1e-4,
    buffer_size=200000,
    learning_starts=1000,
    batch_size=64,
    tau=1.0,
    gamma=0.99,
    train_freq=4,
    gradient_steps=1,
    target_update_interval=1000,
    exploration_fraction=0.3,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    max_grad_norm=10,
    tensorboard_log="./tensorboard_logs/",
    verbose=1,
    reward_mode="sparse",
    per_enabled=False,
    model_dir="models",
    log_dir="logs",
)
```

Key methods:

- **`create_environment(render=False) -> FlappyBirdGymEnv`**
- **`setup_training(total_timesteps=100000)`**: Creates training/eval `DummyVecEnv` instances and initializes (or re-attaches) the SB3 `DQN` model.
- **`train(total_timesteps=100000, save_freq=10000, early_stop_reward=None, lr_reduce_trigger=None, lr_reduction_factor=0.5) -> TrainingCallback`**
- **`load_model(model_path, override_hyperparams=True)`**: Loads an SB3 `.zip` checkpoint.
- **`save_model(save_path)`**: Saves `self.model` to `save_path`.
- **`evaluate(num_episodes=10, render=False, seed=None, greedy=True, max_steps=None) -> tuple[list[float], list[int]]`**: Returns `(rewards, scores)`.
- **`play_game(num_games=1)`**: Plays rendered desktop episodes with the loaded model.

## Evaluation API (`scripts/evaluate_agent.py`)

### `AgentEvaluator`

```python
from scripts.evaluate_agent import AgentEvaluator

evaluator = AgentEvaluator("models/best_model.zip")
quick = evaluator.quick_evaluation(num_episodes=10, render=False, greedy=True, seed=42)
summary, episodes = evaluator.comprehensive_evaluation(num_episodes=20, save_results=True)
bench = evaluator.benchmark_test(duration_minutes=1)
```

- **`quick_evaluation(...) -> dict`**: Returns keys `num_episodes`, `rewards`, `scores`, `mean_reward`, `std_reward`, `mean_score`, `std_score`, `min_score`, `max_score`, `median_score`.
- **`comprehensive_evaluation(...) -> tuple[dict, list[dict]]`**: Returns `(results, episode_data)` where `results` contains `summary`, `score_statistics` (`min`, `max`, `median`, `success_rate` % with score >= 10), and `action_analysis` (`jump_rate`).
- **`benchmark_test(duration_minutes=1) -> dict`**: Returns `episodes_completed`, `average_score`, `best_score`, `episodes_per_minute`.
- **`play_demo_games(num_games=3, slow_demo=True, greedy=True, seed=None)`**: Interactive rendered demo with `1`–`6` speed keys, `SPACE` pause/resume, and `ESC` quit.

## Direct SB3 Loading

Because `models/best_model.zip` references `PrioritizedReplayBufferSimple` from `src/dqn_agent.py`, import `src.dqn_agent` (or add `src/` to `sys.path`) before calling `DQN.load` directly:

```python
import src.dqn_agent  # registers dqn_agent module alias
from stable_baselines3 import DQN

model = DQN.load("models/best_model.zip", device="cpu")
```
