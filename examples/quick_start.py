#!/usr/bin/env python3
"""
Quick Start Example - Flappy Bird AI Agent

This script demonstrates how to quickly get started with the Flappy Bird AI agent.
It loads a pre-trained model and runs a demo game.

Usage:
    python examples/quick_start.py
"""

import os
import sys

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

from dqn_agent import FlappyBirdDQNAgent

def main():
    """Quick start demonstration"""
    print("🎮 Flappy Bird AI - Quick Start Demo")
    print("=" * 40)
    
    # Initialize agent
    agent = FlappyBirdDQNAgent()
    
    # Check for available models
    model_paths = [
        "models/best_model.zip",
        "logs/best_model.zip",
        "training_sessions/session_*/models/best_model.zip"
    ]
    
    model_path = None
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if model_path:
        print(f"📁 Loading model: {model_path}")
        agent.load_model(model_path)
        
        print("🚀 Starting demo game...")
        print("Controls:")
        print("  - Press ENTER to start")
        print("  - Press 1-6 to change speed")
        print("  - Press SPACE to pause/resume")
        print("  - Press ESC to quit")
        print()
        
        # Run demo
        rewards, scores = agent.evaluate(num_episodes=1, render=True)
        
        print(f"🏆 Demo completed!")
        print(f"   Score: {scores[0]}")
        print(f"   Reward: {rewards[0]:.2f}")
        
    else:
        print("No trained model found!")
        print("   Train one first with:")
        print("   python scripts/train_agent.py --config quick")
        print()
        print("Starting a short training run instead...")

        # Quick training
        agent.setup_training(total_timesteps=10000)
        agent.train(total_timesteps=10000, save_freq=2000)
        print("Quick training completed!")

        # Save model
        os.makedirs("models", exist_ok=True)
        agent.model.save("models/quick_trained_model")
        print("Model saved to models/quick_trained_model.zip")

if __name__ == "__main__":
    main()