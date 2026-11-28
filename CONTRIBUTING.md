# Contributing to Flappy Bird AI

Thank you for your interest in contributing to this project!

## Reporting Issues

If you find a bug or have a suggestion for improvement:

1. Check existing [Issues](https://github.com/kuzyurt/flappy-bird-ai/issues)
2. Open a new issue with:
   - Clear description of the problem or suggestion
   - Steps to reproduce (for bugs)
   - Expected vs actual behavior
   - Your environment details (OS, Python version, package versions)

## Contributing Code

1. **Fork and clone the repository**
   ```bash
   git clone https://github.com/kuzyurt/flappy-bird-ai.git
   cd flappy-bird-ai
   ```

2. **Create a new branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Set up your environment**
   ```bash
   pip install -r requirements.txt
   pip install pytest
   ```

4. **Test your changes**
   ```bash
   python -m pytest tests/ -v
   python run.py --eval --episodes 3
   python scripts/train_agent.py --config quick --timesteps 2000
   ```

5. **Commit and open a Pull Request**
   ```bash
   git add .
   git commit -m "Add brief description of your changes"
   git push origin feature/your-feature-name
   ```

## Project Layout

- `src/`: Core game, environment, and DQN agent (`flappy_bird.py`, `flappy_bird_env.py`, `dqn_agent.py`)
- `scripts/`: Training, evaluation, ONNX export, and visualization scripts
- `examples/`: Runnable example scripts
- `web_models/`: Browser demo (`game_demo.html`, `flappy_bird_mobile.html`, `app.js`, ONNX model)
- `tests/`: Smoke tests (`pytest tests/ -v`)
- `docs/`: Technical, installation, training, and API documentation
