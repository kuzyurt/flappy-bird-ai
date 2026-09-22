# Flappy Bird AI

A small reinforcement learning project: an agent that learns to play Flappy Bird.
I started this in September 2025 to get my hands dirty with DQN, and cleaned it
up a year later so it actually runs with one command and is easy to browse.

![AI playing Flappy Bird](preview.gif)

Video version with the browser demo included: [demo.mp4](demo.mp4)

## What it does

The agent sees 4 numbers (bird height, velocity, distance to the next pipe,
height difference to the gap) and decides every frame: flap or do nothing.
Reward is simple: +1 per pipe, -1 on death, nothing otherwise. That turned out
to be more stable than rewarding "staying alive" every frame.

Typical scores with the shipped model are 10-30, with outliers up to ~40.
Humans usually get 5-10, so it beats me comfortably.

## Run it

You need Python 3.10+.

```bash
pip install -r requirements.txt
python run.py
```

That opens a window and the trained agent plays 3 games. More options:

```bash
python run.py --play         # play yourself, SPACE to flap
python run.py --web          # browser version at http://127.0.0.1:8000/game_demo.html
python run.py --eval         # score check without a window
python run.py --train-quick  # 10k steps, just to verify training works
```

The browser demo runs the same policy exported to ONNX, so no Python needed
once the page is served. There are three modes on the page: AI only,
AI vs. player, and player only.

## How training works

Standard DQN from Stable-Baselines3, wrapped around a small Pygame
implementation of Flappy Bird. Nothing fancy:

- MLP policy, 4 inputs, 2 actions
- replay buffer 100k-200k, gamma 0.99
- exploration fraction 0.2-0.3, never fully greedy
- sparse reward (+1 pipe / -1 death)

Longer configs live in `scripts/train_agent.py`:

```bash
python scripts/train_agent.py --config standard    # ~200k steps, decent
python scripts/train_agent.py --config intensive   # ~500k steps, better
python scripts/train_agent.py --list-configs       # show all
```

There is a longer writeup of what went wrong at 12M steps (policy collapse,
replay buffer saturation) in `docs/ML_ENGINEER_REVIEW.md`. Short version:
prioritized replay + sparse rewards + longer exploration fixed most of it.

## Repo layout

```
run.py               # start here, one command for everything
src/
  flappy_bird.py     # game + rendering (physics kept stable for the trained model)
  flappy_bird_env.py # 4-value state, sparse reward
  dqn_agent.py       # DQN setup, callbacks
scripts/
  train_agent.py     # training presets
  evaluate_agent.py  # eval + live demo with speed keys 1-6
web_models/
  game_demo.html     # browser demo (ONNX, works offline after first load)
  flappy_bird_dqn.onnx
models/best_model.zip  # shipped pretrained model
tests/               # smoke tests, run with pytest
docs/                # install / training / api notes
```

## Notes

- The game physics haven't changed since training, only the drawing got nicer.
  If you tweak gravity / pipe speed, retrain - the old model won't transfer.
- `training_sessions/`, `tensorboard_logs/` and `evaluation_results/` are empty
  on purpose, they get filled when you train. Kept out of git.
- Tested on Windows with Python 3.12, Pygame 2.6, SB3 2.7. Should work on
  macOS/Linux too, the web demo definitely does.

## License

MIT, see [LICENSE](LICENSE).
