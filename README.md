# Flappy Bird AI

A reinforcement learning project where a Deep Q-Network (DQN) agent learns to
play Flappy Bird from scratch in Pygame, paired with an ONNX browser demo.

![AI playing Flappy Bird](preview.gif)

Video version with the browser demo included: [demo.mp4](demo.mp4)

## What it does

The agent sees 4 normalized numbers (bird height, velocity, horizontal distance
to the next pipe, vertical offset from the gap center) and picks one of two
actions every frame: flap or do nothing. The default reward is sparse (`+1` per
pipe passed, `-1` on death, `0` otherwise), which stays more stable than
rewarding every survived frame.

In headless evaluation (`python run.py --eval`), the shipped model
(`models/best_model.zip`) scores around 45–65 pipes. Pipe speed rises with
every pipe passed, so a round ends once the pace outruns the policy; that,
not unlucky spawns, sets the range.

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

The browser demo (`web_models/game_demo.html`, plus mobile view at
`web_models/flappy_bird_mobile.html`) runs the exact same policy exported from
`models/best_model.zip` to ONNX via `scripts/export_to_onnx.py`. Three modes are
available on the page: AI only, AI vs. player, and player only.

## How training works

Standard DQN from Stable-Baselines3 (`MlpPolicy`, `[64, 64]` hidden layers),
wrapped around a Pygame implementation of Flappy Bird:

- 4 normalized inputs, 2 discrete actions (`0` wait, `1` flap)
- `gamma = 0.99`, replay buffer `100k–200k` (`150k` for `models/best_model.zip`)
- nonzero final exploration (`exploration_final_eps = 0.05`)
- sparse reward (`+1` pipe / `-1` death) with optional proportional prioritized replay (`--per`)

Training presets live in `scripts/train_agent.py`:

```bash
python scripts/train_agent.py --config standard    # 200k steps
python scripts/train_agent.py --config intensive   # 500k steps
python scripts/train_agent.py --list-configs       # show all presets
```

## Repo layout

```text
run.py                 # one-command CLI runner
src/
  flappy_bird.py       # game engine + rendering (physics synced with web_models/app.js)
  flappy_bird_env.py   # 4-value normalized state, sparse/shaped reward
  dqn_agent.py         # Gymnasium wrapper, SB3 DQN setup, optional PER-lite buffer
scripts/
  train_agent.py       # training presets and session logging
  evaluate_agent.py    # evaluation + live demo with speed keys 1-6
  export_to_onnx.py    # export SB3 DQN .zip to ONNX for browser inference
  visualize_training.py
  batch_evaluate_sessions.py
  make_demo_video.py
examples/
  quick_start.py       # load shipped model and run a demo/eval
  training_example.py  # train and evaluate using presets
web_models/
  game_demo.html       # desktop browser demo (ONNX Runtime Web)
  flappy_bird_mobile.html
  app.js               # browser game physics + ONNX inference
  flappy_bird_dqn.onnx # ONNX export of models/best_model.zip
models/best_model.zip  # shipped pretrained model
tests/                 # headless smoke tests (pytest tests/ -v)
docs/                  # install / training / technical / API notes
```

## Notes

- Physics constants in `src/flappy_bird.py` and `web_models/app.js` are kept in
  sync for `400x600` canvas dimensions and `y = 554` floor boundary. If you
  change gravity or pipe speed, retrain and re-export ONNX.
- `training_sessions/` and `evaluation_results/` start empty (`.gitkeep`) and
  are populated when you run training or comprehensive evaluation.
- Tested on Windows with Python 3.12, Pygame 2.6.1, Stable-Baselines3 2.7.0, and
  Gymnasium 1.2.0.

## License

MIT, see [LICENSE](LICENSE).
