# Technical Documentation — Flappy Bird AI

Developer overview of the game engine, RL environment wrapper, DQN agent, and ONNX web export.

## Architecture Overview

```text
src/flappy_bird.py       (Pygame physics, pipe generator, rendering)
        │
        ▼
src/flappy_bird_env.py   (FlappyBirdEnv: 4D normalized state, sparse/shaped rewards)
        │
        ▼
src/dqn_agent.py         (FlappyBirdGymEnv wrapper + FlappyBirdDQNAgent on SB3 DQN)
        │
        ├──► models/best_model.zip          (Trained SB3 checkpoint)
        └──► scripts/export_to_onnx.py      ─► web_models/flappy_bird_dqn.onnx
```

## Game Constants (`src/flappy_bird.py`)

- Canvas: `SCREEN_WIDTH = 400`, `SCREEN_HEIGHT = 600`
- Bird: `x = 100`, `BIRD_RADIUS = 15`, `GRAVITY = 0.25`, `BIRD_JUMP = -5`
- Pipes: `PIPE_SPEED = 3`, `PIPE_WIDTH = 50`, `BASE_PIPE_GAP = 150`, `MIN_PIPE_GAP = 120`, `MAX_PIPE_GAP = 180`
- Floor/ceiling boundary: `bird.y < 0` or `bird.y > SCREEN_HEIGHT - 46` (`y = 554`)

These same physics constants are mirrored in `web_models/app.js` for browser inference.

## Environment Implementation (`src/flappy_bird_env.py`)

### Observation Vector (4D Normalized)

`FlappyBirdEnv.get_state()` computes:

1. `bird.y / SCREEN_HEIGHT` — vertical bird position (`[0, 1]`)
2. `bird.velocity / 10.0` — normalized vertical velocity (approx. `[-1, 1]`)
3. `(next_pipe.x - bird.x) / SCREEN_WIDTH` — normalized horizontal distance to the next pipe (`[0, 1]`)
4. `(bird.y - gap_center) / SCREEN_HEIGHT` — normalized vertical offset from the next gap center (`[-1, 1]`)

where `gap_center = next_pipe.height + next_pipe.gap_size / 2.0` (the next pipe is the first pipe with `pipe.x + pipe.width > bird.x`).

### Action Space

- `0`: Do nothing (gravity only)
- `1`: Flap (`bird.velocity = -5`)

### Reward Modes

- **`sparse` (default)**:
  - `+1.0` when passing a pipe
  - `-1.0` on death (`game_over`)
  - `0.0` otherwise
- **`shaped` (legacy)**:
  - `+0.1 / 60.0` per frame survived
  - `+10.0` per pipe passed
  - `-10.0` on death

### Gymnasium Wrapper (`FlappyBirdGymEnv`)

`src/dqn_agent.py` wraps `FlappyBirdEnv` in `FlappyBirdGymEnv(gymnasium.Env)` with:

- `action_space = spaces.Discrete(2)`
- `observation_space = spaces.Box(low=[0.0, -1.0, 0.0, -1.0], high=[1.0, 1.0, 1.0, 1.0], dtype=np.float32)`
- Standard 5-tuple `step()` (`obs, reward, terminated, truncated, info`) and 2-tuple `reset()` (`obs, info`).

## DQN Agent (`src/dqn_agent.py`)

### Model & Hyperparameters

`FlappyBirdDQNAgent` builds a Stable-Baselines3 `DQN("MlpPolicy", ...)` network with default SB3 MLP architecture (`[64, 64]` hidden layers, `ReLU` activations, 4 inputs -> 2 Q-value outputs).

Default `FlappyBirdDQNAgent` constructor settings:

- `learning_rate = 1e-4`
- `buffer_size = 200000`
- `learning_starts = 1000`
- `batch_size = 64`
- `tau = 1.0`
- `gamma = 0.99`
- `train_freq = 4`, `gradient_steps = 1`
- `target_update_interval = 1000`
- `exploration_fraction = 0.3`, `exploration_initial_eps = 1.0`, `exploration_final_eps = 0.05`
- `max_grad_norm = 10`
- Optional `PrioritizedReplayBufferSimple` when `per_enabled=True` (`--per` in `scripts/train_agent.py`), with periodic TD-error priority refreshes and optional linear `alpha` annealing in `TrainingCallback`.

The shipped `models/best_model.zip` uses `[4, 64, 64, 2]`, `buffer_size=150000`, `gamma=0.99`, `exploration_fraction=0.15`, `exploration_final_eps=0.05`, and `PrioritizedReplayBufferSimple`.

## ONNX Web Demo (`scripts/export_to_onnx.py` & `web_models/`)

`scripts/export_to_onnx.py` wraps `model.policy.q_net` in `QNetworkWrapper` and exports opset 12 ONNX (`obs: [batch, 4] float32` -> `q_values: [batch, 2] float32`) to `web_models/flappy_bird_dqn.onnx`.

```bash
python scripts/export_to_onnx.py models/best_model.zip web_models/flappy_bird_dqn.onnx
```

In the browser (`web_models/app.js`), `onnxruntime-web` runs inference on the same 4-feature vector and picks action `1` when `q[1] > q[0]`.

## Development & Testing

```bash
git clone https://github.com/kuzyurt/flappy-bird-ai.git
cd flappy-bird-ai
pip install -r requirements.txt
pip install pytest

# Compile check all Python files
python -m compileall -q -f run.py src scripts examples tests

# Run headless tests
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python -m pytest tests/ -v

# Quick training smoke test
python scripts/train_agent.py --config quick --timesteps 5000
```
