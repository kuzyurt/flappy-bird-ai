# Installation Guide

Setup instructions for **Flappy Bird AI**.

## Prerequisites

- **Python**: 3.10 or higher (tested with Python 3.10–3.12)
- **Operating System**: Windows, macOS, or Linux
- **RAM**: Minimum 4 GB

## Quick Installation

```bash
git clone https://github.com/kuzyurt/flappy-bird-ai.git
cd flappy-bird-ai

# Create and activate a virtual environment
python -m venv flappy_env
# Windows:
flappy_env\Scripts\activate
# macOS / Linux:
source flappy_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Dependencies

Pinned in [`requirements.txt`](../requirements.txt):

- `pygame==2.6.1` — game engine and rendering
- `numpy>=1.24.3` — numerical arrays and observation vectors
- `stable-baselines3[extra]>=2.7.0` — DQN implementation and PyTorch backend
- `gymnasium>=1.2.0` — RL environment interface
- `matplotlib>=3.10.0` — training and evaluation plots
- `tensorboard>=2.20.0` — training metrics logging
- `imageio>=2.30`, `imageio-ffmpeg>=0.4` — optional, only needed for `scripts/make_demo_video.py`

Optional for tests and ONNX export:

```bash
pip install pytest onnx onnxruntime
```

## Verify Installation

Run the headless smoke tests:

```bash
# Linux/macOS headless:
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python -m pytest tests/ -v

# Or evaluate the shipped model without a window:
python run.py --eval --episodes 5
```

Run the quick-start example or watch the shipped model play:

```bash
python run.py
python examples/quick_start.py --headless
```

Evaluate the pre-trained model explicitly:

```bash
python scripts/evaluate_agent.py models/best_model.zip --quick --episodes 5
```

Serve the ONNX browser demo locally:

```bash
python run.py --web
```

## Troubleshooting

- **`pygame.error: No available video device`**: On headless Linux servers, set `SDL_VIDEODRIVER=dummy` and `SDL_AUDIODRIVER=dummy` (or run under `xvfb-run -a`).
- **CUDA availability**: Check GPU support with `python -c "import torch; print(torch.cuda.is_available())"`. Training and evaluation automatically fall back to CPU when CUDA is unavailable.
- **Browser demo doesn't load the ONNX model**: Open via `python run.py --web` (`http://127.0.0.1:8000/game_demo.html`) rather than `file://`, because browsers block `fetch()` of `.onnx` files over `file://`.
