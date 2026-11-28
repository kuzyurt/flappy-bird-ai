"""
Training Script for Flappy Bird DQN Agent

This script provides different training configurations and presets
for training the DQN agent on Flappy Bird with infinite maps.
"""

import argparse
import json
import os
import sys
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))
from dqn_agent import FlappyBirdDQNAgent

# Training configurations
TRAINING_CONFIGS = {
    'quick': {
        'name': 'Quick Training (for testing)',
        'total_timesteps': 10000,
        'learning_rate': 1e-3,
        'buffer_size': 10000,
        'learning_starts': 500,
        'batch_size': 32,
        'target_update_interval': 500,
        'exploration_fraction': 0.3,
        'save_freq': 2000,
        'description': 'Fast training for testing the setup'
    },
    
    'standard': {
        'name': 'Standard Training',
        'total_timesteps': 200000,
        'learning_rate': 1e-4,
        'buffer_size': 100000,
        'learning_starts': 2000,
        'batch_size': 32,
        'target_update_interval': 750,
        'exploration_fraction': 0.2,
        'save_freq': 10000,
        'description': 'Balanced training for good performance'
    },
    
    'intensive': {
        'name': 'Intensive Training',
        'total_timesteps': 500000,
        'learning_rate': 5e-5,
        'buffer_size': 100000,
        'learning_starts': 2000,
        'batch_size': 64,
        'target_update_interval': 2000,
        'exploration_fraction': 0.05,
        'save_freq': 25000,
        'description': 'Long training for maximum performance'
    },
    
    'experimental': {
        'name': 'Experimental Training',
        'total_timesteps': 200000,
        'learning_rate': 2e-4,
        'buffer_size': 75000,
        'learning_starts': 1500,
        'batch_size': 48,
        'target_update_interval': 1500,
        'exploration_fraction': 0.08,
        'exploration_initial_eps': 0.9,
        'exploration_final_eps': 0.01,
        'save_freq': 15000,
        'description': 'Experimental settings for testing new approaches'
    },
    
    'fine_tune': {
        'name': 'Fine-Tuning Training',
        'total_timesteps': 800000,
        'learning_rate': 8e-5,
        'buffer_size': 150000,
        'learning_starts': 1000,
        'batch_size': 32,
        'target_update_interval': 1000,
        'exploration_fraction': 0.02,
        'exploration_initial_eps': 0.3,
        'exploration_final_eps': 0.005,
        'save_freq': 20000,
        'description': 'Optimized for continuing training from existing models'
    },
    
    'advanced_fine_tune': {
        'name': 'Advanced Fine-Tuning',
        'total_timesteps': 2000000,
        'learning_rate': 3e-5,
        'buffer_size': 200000,
        'learning_starts': 500,
        'batch_size': 64,
        'target_update_interval': 1500,
        'exploration_fraction': 0.01,
        'exploration_initial_eps': 0.15,
        'exploration_final_eps': 0.001,
        'save_freq': 50000,
        'description': 'Advanced fine-tuning for mature models with minimal exploration'
    },
    
    'recovery': {
        'name': 'Performance Recovery',
        'total_timesteps': 1000000,
        'learning_rate': 8e-5,
        'buffer_size': 150000,
        'learning_starts': 1000,
        'batch_size': 48,
        'target_update_interval': 1000,
        'exploration_fraction': 0.15,
        'exploration_initial_eps': 0.4,
        'exploration_final_eps': 0.05,
        'save_freq': 25000,
        'description': 'Recovery training to restore stability and consistency after overfitting'
    }
}

def create_training_session_dir():
    """Create a unique directory for this training session"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = f"training_sessions/session_{timestamp}"
    os.makedirs(session_dir, exist_ok=True)
    os.makedirs(f"{session_dir}/models", exist_ok=True)
    os.makedirs(f"{session_dir}/logs", exist_ok=True)
    os.makedirs(f"{session_dir}/plots", exist_ok=True)
    return session_dir

def save_training_config(config, session_dir):
    """Save the training configuration to a JSON file"""
    config_path = os.path.join(session_dir, "training_config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Training configuration saved to: {config_path}")

def plot_training_progress(callback, session_dir, show_plots=False):
    """Create and save training progress plots"""
    if not callback.episode_rewards:
        print("No training data to plot")
        return
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Episode rewards
    ax1.plot(callback.episode_rewards)
    ax1.set_title('Episode Rewards Over Time')
    ax1.set_xlabel('Check Interval')
    ax1.set_ylabel('Mean Reward')
    ax1.grid(True)
    
    # Episode lengths
    ax2.plot(callback.episode_lengths)
    ax2.set_title('Episode Lengths Over Time')
    ax2.set_xlabel('Check Interval')
    ax2.set_ylabel('Mean Episode Length')
    ax2.grid(True)
    
    # Reward trend + Median score trend (if available)
    if len(callback.episode_rewards) > 10:
        window = min(10, len(callback.episode_rewards) // 4)
        moving_avg = np.convolve(callback.episode_rewards, np.ones(window)/window, mode='valid')
        ax3.plot(callback.episode_rewards, alpha=0.3, label='Mean Reward (raw)')
        ax3.plot(range(window-1, len(callback.episode_rewards)), moving_avg, label=f'Mean Reward MA ({window})')
    else:
        ax3.plot(callback.episode_rewards, label='Mean Reward')
    
    # Overlay median score trend if available
    if hasattr(callback, 'median_scores') and callback.median_scores:
        ax3.plot(callback.median_scores, color='tab:green', label='Median Score (eval)')
    ax3.set_title('Training/Eval Trend')
    ax3.set_xlabel('Check Interval')
    ax3.set_ylabel('Value')
    ax3.legend()
    ax3.grid(True)
    
    # Training summary with extended metrics
    stats_lines = [
        f"Training Statistics:\n",
        f"Best Mean Reward: {max(callback.episode_rewards):.2f}",
        f"Final Mean Reward: {callback.episode_rewards[-1]:.2f}",
        f"Avg Mean Reward: {np.mean(callback.episode_rewards):.2f}",
        f"Std Mean Reward: {np.std(callback.episode_rewards):.2f}",
        "",
        f"Best Mean Length: {max(callback.episode_lengths):.0f}",
        f"Final Mean Length: {callback.episode_lengths[-1]:.0f}",
        f"Avg Mean Length: {np.mean(callback.episode_lengths):.0f}",
    ]
    
    if hasattr(callback, 'median_scores') and callback.median_scores:
        stats_lines += [
            "",
            f"Best Median Score: {max(callback.median_scores):.2f}",
            f"Final Median Score: {callback.median_scores[-1]:.2f}",
        ]
    if hasattr(callback, 'early_death_rates') and callback.early_death_rates:
        stats_lines += [
            f"Early Deaths <5 pipes: {callback.early_death_rates[-1]*100:.1f}%",
        ]
    
    stats_text = "\n".join(stats_lines)
    ax4.text(0.1, 0.5, stats_text, transform=ax4.transAxes, fontsize=10,
            verticalalignment='center', fontfamily='monospace')
    ax4.set_title('Training Summary')
    ax4.axis('off')
    
    plt.tight_layout()
    plot_path = os.path.join(session_dir, "plots", "training_progress.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    if show_plots:
        plt.show()
    plt.close(fig)
    print(f"Training plots saved to: {plot_path}")

def train_agent(config_name='standard', custom_config=None, session_dir=None, load_model_path=None, show_plots=False):
    """
    Train the DQN agent with specified configuration
    
    Args:
        config_name (str): Name of predefined config or 'custom'
        custom_config (dict): When provided, this takes precedence over presets
        session_dir (str): Directory for saving training artifacts
        load_model_path (str): Path to existing model to continue training from
    """
    
    # Get configuration - custom_config takes precedence so CLI overrides work
    if custom_config:
        config = custom_config
    elif config_name in TRAINING_CONFIGS:
        config = TRAINING_CONFIGS[config_name].copy()
    else:
        raise ValueError(f"Unknown config: {config_name}. Available: {list(TRAINING_CONFIGS.keys())}")
    
    # Create session directory if not provided
    if session_dir is None:
        session_dir = create_training_session_dir()
    
    print(f"Training Session Directory: {session_dir}")
    print(f"Configuration: {config.get('name', config_name)}")
    print(f"Description: {config.get('description', 'Custom configuration')}")
    if load_model_path:
        print(f"Continuing training from: {load_model_path}")
    print("-" * 60)
    
    # Save configuration
    save_training_config(config, session_dir)
    
    # Extract training parameters
    total_timesteps = config.pop('total_timesteps', 100000)
    save_freq = config.pop('save_freq', 10000)
    name = config.pop('name', '')
    description = config.pop('description', '')
    
    # Keep session outputs isolated inside session_dir so shipped models/best_model.zip is untouched
    config['tensorboard_log'] = os.path.join(session_dir, "tensorboard_logs")
    config['model_dir'] = os.path.join(session_dir, "models")
    config['log_dir'] = os.path.join(session_dir, "logs")
    
    # Create and setup agent
    print("Creating DQN Agent...")
    agent = FlappyBirdDQNAgent(**config)
    
    # Setup training (create envs) BEFORE loading to ensure we can attach env to a loaded model
    print("Setting up training environment...")
    agent.setup_training(total_timesteps)
    
    # Load existing model if provided (after env creation) and attach env to the loaded model
    if load_model_path:
        print(f"Loading existing model from: {load_model_path}")
        agent.load_model(load_model_path)
        try:
            agent.model.set_env(agent.env)
        except Exception as e:
            print(f"Warning: failed to attach env to loaded model: {e}")
        print("Model loaded successfully! Continuing training...")
        
        # Quick sanity-check evaluation to confirm we are NOT starting from scratch
        print("\nSanity-check: evaluating loaded model before training (5 episodes)...")
        pre_rewards, pre_scores = agent.evaluate(num_episodes=5, render=False)
        print(f"Pre-train Avg Score: {np.mean(pre_scores):.2f} ± {np.std(pre_scores):.2f} | Best: {np.max(pre_scores)}")
        print("-" * 60)
    
    # Train the agent
    print(f"Starting training for {total_timesteps:,} timesteps...")
    print(f"Checkpoints will be saved every {save_freq:,} timesteps")
    print("=" * 60)
    
    try:
        callback = agent.train(total_timesteps=total_timesteps, save_freq=save_freq)
        
        # Save final model to session directory
        final_model_path = os.path.join(session_dir, "models", "final_model")
        agent.model.save(final_model_path)
        print(f"Final model saved to: {final_model_path}")
        
        # Create training plots
        print("Creating training progress plots...")
        plot_training_progress(callback, session_dir, show_plots=show_plots)
        
        # Quick evaluation
        print("\nPerforming quick evaluation...")
        rewards, scores = agent.evaluate(num_episodes=5, render=False)
        
        # Save evaluation results
        eval_results = {
            'mean_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards)),
            'mean_score': float(np.mean(scores)),
            'std_score': float(np.std(scores)),
            'best_score': int(np.max(scores))
        }
        
        eval_path = os.path.join(session_dir, "evaluation_results.json")
        with open(eval_path, 'w') as f:
            json.dump(eval_results, f, indent=2)
        
        print(f"Evaluation results saved to: {eval_path}")
        print(f"Average Score: {eval_results['mean_score']:.1f} ± {eval_results['std_score']:.1f}")
        print(f"Best Score: {eval_results['best_score']}")
        
        return agent, session_dir, callback
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user!")
        print(f"Partial results saved in: {session_dir}")
        return None, session_dir, None
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        print(f"Session directory: {session_dir}")
        raise

def main():
    """Main training script with command line interface"""
    parser = argparse.ArgumentParser(description='Train Flappy Bird DQN Agent')
    parser.add_argument('--config', type=str, default='standard',
                       choices=list(TRAINING_CONFIGS.keys()) + ['custom'],
                       help='Training configuration preset')
    parser.add_argument('--timesteps', type=int, help='Override total timesteps')
    parser.add_argument('--lr', type=float, help='Override learning rate')
    parser.add_argument('--load', type=str, help='Path to existing model to continue training from')
    parser.add_argument('--list-configs', action='store_true',
                       help='List available training configurations')
    parser.add_argument('--reward-mode', type=str, choices=['sparse', 'shaped'], default='sparse',
                       help='Reward scheme to use in the environment')
    # PER-lite options
    parser.add_argument('--per', action='store_true', help='Enable Prioritized Experience Replay (lite)')
    parser.add_argument('--per-alpha', type=float, default=None, help='PER alpha (priority exponent). Typical 0.4-0.7')
    parser.add_argument('--per-alpha-end', type=float, default=None, help='Final PER alpha for linear annealing')
    parser.add_argument('--per-alpha-anneal-steps', type=int, default=None, help='Steps over which to anneal alpha')
    parser.add_argument('--per-eps', type=float, default=None, help='Small epsilon added to priorities to avoid zeros')
    
    args = parser.parse_args()
    
    if args.list_configs:
        print("Available Training Configurations:")
        print("=" * 50)
        for name, config in TRAINING_CONFIGS.items():
            print(f"\n{name.upper()}:")
            print(f"  Name: {config['name']}")
            print(f"  Description: {config['description']}")
            print(f"  Timesteps: {config['total_timesteps']:,}")
            print(f"  Learning Rate: {config['learning_rate']}")
            print(f"  Buffer Size: {config['buffer_size']:,}")
        return
    
    # Get base configuration
    if args.config in TRAINING_CONFIGS:
        config = TRAINING_CONFIGS[args.config].copy()
    else:
        # Support 'custom' by falling back to a sane base preset
        print("Using base 'recovery' preset for custom configuration overrides.")
        config = TRAINING_CONFIGS['recovery'].copy()
    
    # Apply overrides
    if args.timesteps:
        config['total_timesteps'] = args.timesteps
    if args.lr:
        config['learning_rate'] = args.lr
    # Pass reward mode through to agent/env
    config['reward_mode'] = args.reward_mode
    
    # PER overrides if enabled
    if args.per:
        config['per_enabled'] = True
        if args.per_alpha is not None:
            config['per_alpha'] = args.per_alpha
        if args.per_alpha_end is not None:
            config['per_alpha_end'] = args.per_alpha_end
        if args.per_alpha_anneal_steps is not None:
            config['per_alpha_anneal_steps'] = args.per_alpha_anneal_steps
        if args.per_eps is not None:
            config['per_eps'] = args.per_eps
    
    # Train the agent
    try:
        agent, session_dir, callback = train_agent(args.config, config, load_model_path=args.load)
        if agent:
            print(f"\nTraining completed successfully!")
            print(f"Results saved in: {session_dir}")
            
            # Ask if user wants to see the agent play
            try:
                play = input("\nWould you like to see the trained agent play? (y/n): ").lower().strip()
                if play == 'y':
                    print("Starting game with trained agent...")
                    agent.play_game(num_games=1)
            except KeyboardInterrupt:
                print("\nExiting...")
    
    except Exception as e:
        print(f"Training failed: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())