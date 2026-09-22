"""
Flappy Bird AI Agent Package

This package contains the core components for training and evaluating
a Deep Q-Learning agent on the Flappy Bird game.

Components:
- flappy_bird: Core game implementation
- flappy_bird_env: OpenAI Gym environment wrapper
- dqn_agent: DQN agent implementation using Stable-Baselines3
"""

from .flappy_bird import Game
from .flappy_bird_env import FlappyBirdEnv
from .dqn_agent import FlappyBirdDQNAgent

__version__ = "1.0.0"
__author__ = "Flappy Bird AI Team"

__all__ = [
    "Game",
    "FlappyBirdEnv", 
    "FlappyBirdDQNAgent"
]