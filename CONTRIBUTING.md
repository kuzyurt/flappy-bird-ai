# Contributing to Flappy Bird DQN Agent

Thank you for your interest in contributing to this project! We welcome contributions from the community.

## How to Contribute

### Reporting Issues

If you find a bug or have a suggestion for improvement:

1. Check if the issue already exists in the [Issues](../../issues) section
2. If not, create a new issue with:
   - Clear description of the problem or suggestion
   - Steps to reproduce (for bugs)
   - Expected vs actual behavior
   - Your environment details (OS, Python version, etc.)

### Contributing Code

1. **Fork the repository**
   ```bash
   git clone https://github.com/yourusername/flappy-bird-dqn-agent.git
   cd flappy-bird-dqn-agent
   ```

2. **Create a new branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Set up development environment**
   ```bash
   pip install -r requirements.txt
   ```

4. **Make your changes**
   - Follow the existing code style
   - Add comments for complex logic
   - Update documentation if needed

5. **Test your changes**
   ```bash
   # Run the agent to ensure it still works
   python scripts/evaluate_agent.py models/best_model.zip --live-demo 1
   
   # Test training (short run)
   python scripts/train_agent.py --total-timesteps 1000
   ```

6. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add: brief description of your changes"
   ```

7. **Push and create a Pull Request**
   ```bash
   git push origin feature/your-feature-name
   ```

## Development Guidelines

### Code Style

- Use descriptive variable and function names
- Follow PEP 8 style guidelines
- Add docstrings to functions and classes
- Keep functions focused and small

### Project Structure

- **src/**: Core implementation files
- **scripts/**: Executable scripts for training and evaluation
- **examples/**: Example usage scripts
- **docs/**: Documentation files
- **tests/**: Unit tests (when added)

### Areas for Contribution

We welcome contributions in these areas:

1. **Algorithm Improvements**
   - Hyperparameter tuning
   - Alternative RL algorithms (A3C, PPO, etc.)
   - Network architecture improvements

2. **Environment Enhancements**
   - Additional game features
   - Different difficulty levels
   - Performance optimizations

3. **Documentation**
   - Code comments
   - Tutorial improvements
   - API documentation

4. **Testing**
   - Unit tests
   - Integration tests
   - Performance benchmarks

5. **Visualization**
   - Training progress plots
   - Performance metrics
   - Interactive dashboards

### Commit Message Format

Use clear, descriptive commit messages:

- `Add: new feature or functionality`
- `Fix: bug fixes`
- `Update: improvements to existing features`
- `Docs: documentation changes`
- `Refactor: code restructuring without functionality changes`

## Questions?

If you have questions about contributing, feel free to:

- Open an issue with the "question" label
- Check the [documentation](docs/) for more details
- Look at existing code for examples

Thank you for contributing to make this project better!