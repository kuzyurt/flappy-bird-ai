#!/usr/bin/env python3
"""
Training Example - Flappy Bird AI Agent

Demonstrates training with the preset configurations from scripts/train_agent.py
and running a quick evaluation afterward.

Usage:
    python examples/training_example.py [--config CONFIG] [--timesteps N]
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from dqn_agent import FlappyBirdDQNAgent
from train_agent import TRAINING_CONFIGS


def main():
    """Training example with preset configurations."""
    parser = argparse.ArgumentParser(description="Training Example")
    parser.add_argument(
        "--config",
        choices=["quick", "standard", "intensive"],
        default="quick",
        help="Training configuration preset",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Optional override for total training timesteps",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Evaluation episodes to run after training",
    )
    args = parser.parse_args()

    preset = TRAINING_CONFIGS[args.config].copy()
    total_timesteps = args.timesteps if args.timesteps is not None else preset["total_timesteps"]
    save_freq = min(preset["save_freq"], max(100, total_timesteps))

    session_dir = os.path.join(ROOT, "training_sessions", f"example_{args.config}")
    model_dir = os.path.join(session_dir, "models")
    log_dir = os.path.join(session_dir, "logs")
    tb_dir = os.path.join(session_dir, "tensorboard_logs")

    print(f"Flappy Bird AI - Training Example ({args.config})")
    print("=" * 50)
    print(f"Description     : {preset['description']}")
    print(f"Total timesteps : {total_timesteps:,}")
    print(f"Session dir     : {os.path.relpath(session_dir, ROOT)}")
    print()

    agent = FlappyBirdDQNAgent(
        learning_rate=preset["learning_rate"],
        buffer_size=preset["buffer_size"],
        learning_starts=min(preset["learning_starts"], max(50, total_timesteps // 4)),
        batch_size=preset["batch_size"],
        target_update_interval=preset["target_update_interval"],
        exploration_fraction=preset["exploration_fraction"],
        tensorboard_log=tb_dir,
        model_dir=model_dir,
        log_dir=log_dir,
    )

    print("Starting training...")
    print("Tip: Monitor progress with TensorBoard:")
    print(f"   tensorboard --logdir={tb_dir}")
    print()

    agent.train(total_timesteps=total_timesteps, save_freq=save_freq)
    print("Training completed!\n")

    print("Running evaluation...")
    rewards, scores = agent.evaluate(num_episodes=args.episodes, render=False)
    print("Results:")
    print(f"   Average Score  : {sum(scores) / len(scores):.1f}")
    print(f"   Best Score     : {max(scores)}")
    print(f"   Average Reward : {sum(rewards) / len(rewards):.2f}\n")

    saved_path = os.path.join(model_dir, f"{args.config}_trained_model.zip")
    agent.save_model(saved_path)
    print("\nTo watch the trained model play:")
    print(f"   python scripts/evaluate_agent.py {os.path.relpath(saved_path, ROOT)} --live-demo 3")


if __name__ == "__main__":
    main()
