#!/usr/bin/env python3
"""
Training Example - Flappy Bird AI Agent

This script demonstrates different training configurations and
how to monitor training progress.

Usage:
    python examples/training_example.py [--config CONFIG]
"""

import argparse
import os
import sys

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

from dqn_agent import FlappyBirdDQNAgent

def main():
    """Training example with different configurations"""
    parser = argparse.ArgumentParser(description="Training Example")
    parser.add_argument("--config", choices=["quick", "standard", "intensive"], 
                       default="quick", help="Training configuration")
    args = parser.parse_args()
    
    print(f"🎯 Flappy Bird AI - Training Example ({args.config})")
    print("=" * 50)
    
    # Initialize agent
    agent = FlappyBirdDQNAgent()
    
    # Training configurations
    configs = {
        "quick": {
            "timesteps": 10000,
            "description": "Quick training for testing (2-3 minutes)"
        },
        "standard": {
            "timesteps": 100000,
            "description": "Standard training for good performance (20-30 minutes)"
        },
        "intensive": {
            "timesteps": 500000,
            "description": "Intensive training for best performance (1-2 hours)"
        }
    }
    
    config = configs[args.config]
    print(f"📋 Configuration: {config['description']}")
    print(f"🕐 Estimated time: {config['description'].split('(')[1].split(')')[0]}")
    print(f"🔢 Total timesteps: {config['timesteps']:,}")
    print()
    
    # Start training
    print("🚀 Starting training...")
    print("💡 Tip: Monitor progress with TensorBoard:")
    print("   tensorboard --logdir=training_sessions/")
    print()
    
    agent.train(total_timesteps=config["timesteps"], config=args.config)
    
    print("✅ Training completed!")
    print()
    
    # Quick evaluation
    print("🧪 Running quick evaluation...")
    rewards, scores = agent.evaluate(num_episodes=5, render=False)
    
    print(f"📊 Results:")
    print(f"   Average Score: {sum(scores) / len(scores):.1f}")
    print(f"   Best Score: {max(scores)}")
    print(f"   Average Reward: {sum(rewards) / len(rewards):.2f}")
    print()
    
    # Save model
    model_name = f"{args.config}_trained_model.zip"
    os.makedirs("models", exist_ok=True)
    agent.save_model(f"models/{model_name}")
    print(f"💾 Model saved to models/{model_name}")
    
    print()
    print("🎮 To test your trained model:")
    print(f"   python scripts/evaluate_agent.py models/{model_name} --live-demo 3")

if __name__ == "__main__":
    main()