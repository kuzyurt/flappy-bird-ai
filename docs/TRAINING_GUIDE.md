# Training Guide

Guide to training and evaluating Flappy Bird DQN agents with `scripts/train_agent.py`.

## Quick Start Training

```bash
# Quick smoke training (10,000 steps)
python run.py --train-quick
# or directly:
python scripts/train_agent.py --config quick

# Balanced standard training (200,000 steps)
python scripts/train_agent.py --config standard

# Longer intensive training (500,000 steps)
python scripts/train_agent.py --config intensive

# List all presets in scripts/train_agent.py
python scripts/train_agent.py --list-configs
```

## Training Presets (`scripts/train_agent.py`)

| Preset | Timesteps | Learning Rate | Buffer Size | Batch Size | Target Update | Exploration Fraction |
|--------|----------:|--------------:|------------:|-----------:|--------------:|---------------------:|
| `quick` | 10,000 | `1e-3` | 10,000 | 32 | 500 | 0.30 |
| `standard` | 200,000 | `1e-4` | 100,000 | 32 | 750 | 0.20 |
| `intensive` | 500,000 | `5e-5` | 100,000 | 64 | 2,000 | 0.05 |
| `experimental` | 200,000 | `2e-4` | 75,000 | 48 | 1,500 | 0.08 |
| `fine_tune` | 800,000 | `8e-5` | 150,000 | 32 | 1,000 | 0.02 |
| `advanced_fine_tune` | 2,000,000 | `3e-5` | 200,000 | 64 | 1,500 | 0.01 |
| `recovery` | 1,000,000 | `8e-5` | 150,000 | 48 | 1,000 | 0.15 |

## Useful CLI Options

```bash
# Override timesteps and learning rate
python scripts/train_agent.py --config standard --timesteps 100000 --lr 2e-4

# Enable proportional prioritized experience replay (PER-lite)
python scripts/train_agent.py --config recovery --per --per-alpha 0.6 --per-alpha-end 0.3 --per-alpha-anneal-steps 500000

# Continue training from a checkpoint
python scripts/train_agent.py --config fine_tune --load models/best_model.zip

# Switch between sparse (+1/-1/0, default) and legacy shaped reward
python scripts/train_agent.py --config standard --reward-mode sparse
```

## Monitoring & Outputs

Each run creates a timestamped directory inside `training_sessions/`:

```text
training_sessions/session_YYYYMMDD_HHMMSS/
├── models/
│   ├── best_model.zip
│   └── final_model.zip
├── logs/
│   ├── evaluations.npz
│   └── monitor.csv
├── plots/
│   └── training_progress.png
├── tensorboard_logs/
├── training_config.json
└── evaluation_results.json
```

View metrics in TensorBoard:

```bash
tensorboard --logdir=training_sessions/
```

Generate analysis plots from saved sessions:

```bash
python scripts/visualize_training.py --list
python scripts/visualize_training.py --all --save plots_out/ --no-show
```

## Programmatic Usage

```python
import sys
sys.path.insert(0, "src")
from dqn_agent import FlappyBirdDQNAgent

agent = FlappyBirdDQNAgent(
    learning_rate=1e-4,
    buffer_size=150000,
    batch_size=64,
    exploration_fraction=0.15,
    exploration_final_eps=0.05,
    per_enabled=True,
    model_dir="training_sessions/custom/models",
    log_dir="training_sessions/custom/logs",
    tensorboard_log="training_sessions/custom/tensorboard_logs",
)
agent.train(total_timesteps=50000, save_freq=10000)
agent.save_model("training_sessions/custom/models/custom_model.zip")
```

## Troubleshooting

- **Slow or stalled early learning**: Increase exploration or try `--per` (`python scripts/train_agent.py --config standard --per`).
- **Unstable training**: Lower `--lr` (e.g., `--lr 5e-5`) or use the `--config recovery` preset.
- **Session not found in `visualize_training.py`**: Pass `--session training_sessions/session_<timestamp>` explicitly and make sure `logs/monitor.csv` exists.
