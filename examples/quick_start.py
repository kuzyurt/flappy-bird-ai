#!/usr/bin/env python3
"""
Quick Start Example - Flappy Bird AI Agent

Loads a pre-trained model (or runs a short training pass if none exists) and
runs a quick demonstration or evaluation.

Usage:
    python examples/quick_start.py [--headless] [--episodes 1]
"""

import argparse
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dqn_agent import FlappyBirdDQNAgent


def find_pretrained_model():
    candidates = [
        os.path.join(ROOT, "models", "best_model.zip"),
        os.path.join(ROOT, "logs", "best_model.zip"),
    ]
    candidates.extend(sorted(glob.glob(os.path.join(ROOT, "training_sessions", "session_*", "models", "best_model.zip")), reverse=True))
    return next((p for p in candidates if os.path.exists(p)), None)


def main():
    parser = argparse.ArgumentParser(description="Flappy Bird AI Quick Start")
    parser.add_argument("--headless", action="store_true", help="Run without opening a game window")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step cap per episode")
    args = parser.parse_args()

    print("Flappy Bird AI - Quick Start Demo")
    print("=" * 40)

    agent = FlappyBirdDQNAgent()
    model_path = find_pretrained_model()

    if model_path:
        print(f"Loading model: {os.path.relpath(model_path, ROOT)}")
        agent.load_model(model_path)
        if not args.headless:
            print("Starting desktop demo (press ESC or close window to stop)...")
            agent.play_game(num_games=args.episodes)
        else:
            rewards, scores = agent.evaluate(
                num_episodes=args.episodes, render=False, max_steps=args.max_steps
            )
            print("Demo completed!")
            print(f"   Scores : {scores}")
            print(f"   Rewards: {[round(float(r), 2) for r in rewards]}")
    else:
        print("No trained model found. Starting a short 10k-step training run...")
        session_dir = os.path.join(ROOT, "training_sessions", "quick_start")
        agent = FlappyBirdDQNAgent(
            tensorboard_log=os.path.join(session_dir, "tensorboard_logs"),
            model_dir=os.path.join(session_dir, "models"),
            log_dir=os.path.join(session_dir, "logs"),
        )
        agent.setup_training(total_timesteps=10000)
        agent.train(total_timesteps=10000, save_freq=2000)
        out_path = os.path.join(session_dir, "models", "quick_trained_model.zip")
        agent.save_model(out_path)


if __name__ == "__main__":
    main()
