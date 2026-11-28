# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-09-22

### Added
- DQN reinforcement learning agent using Stable-Baselines3 (`src/dqn_agent.py`) with optional proportional prioritized replay (`--per`)
- Custom Flappy Bird game and normalized 4-feature environment (`src/flappy_bird.py`, `src/flappy_bird_env.py`) with sparse (`+1` pipe / `-1` death) and legacy shaped rewards
- Pre-trained checkpoint (`models/best_model.zip`) and ONNX browser export (`web_models/flappy_bird_dqn.onnx`)
- Interactive desktop and browser demos (`run.py`, `web_models/game_demo.html`, `web_models/flappy_bird_mobile.html`)
- Training, evaluation, batch evaluation, ONNX export, demo recording, and plotting scripts (`scripts/`)
- Headless smoke tests (`tests/test_env.py`) and GitHub Actions CI (`.github/workflows/ci.yml`)
- Documentation under `docs/` (`INSTALLATION.md`, `TRAINING_GUIDE.md`, `README_TECHNICAL.md`, `API_REFERENCE.md`)
