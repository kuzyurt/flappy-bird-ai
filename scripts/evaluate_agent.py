"""
Evaluation and Testing Script for Flappy Bird DQN Agent

This script provides comprehensive evaluation tools for testing
the performance of trained DQN agents on Flappy Bird.
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import pygame
from typing import Optional

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))
from dqn_agent import FlappyBirdDQNAgent

class AgentEvaluator:
    """
    Comprehensive evaluation class for DQN agents
    """
    
    def __init__(self, model_path):
        """
        Initialize evaluator with a trained model
        
        Args:
            model_path (str): Path to the trained model
        """
        self.model_path = model_path
        self.agent = FlappyBirdDQNAgent()
        
        try:
            self.agent.load_model(model_path)
            print(f"Model loaded successfully from: {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def quick_evaluation(self, num_episodes=10, render=False, greedy: bool = True, seed: Optional[int] = None):
        """
        Quick evaluation with basic statistics
        """
        print(f"Running quick evaluation ({num_episodes} episodes)...")
        
        # Use greedy flag to control deterministic prediction (deterministic=True => greedy policy)
        rewards, scores = self.agent.evaluate(num_episodes=num_episodes, render=render, seed=seed, greedy=greedy)
        
        results = {
            'num_episodes': num_episodes,
            'rewards': rewards,
            'scores': scores,
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'min_score': np.min(scores),
            'max_score': np.max(scores),
            'median_score': np.median(scores)
        }
        
        return results
    
    def comprehensive_evaluation(self, num_episodes=50, save_results=True, greedy: bool = True, seed: Optional[int] = None):
        """
        Comprehensive evaluation with detailed analysis
        """
        print(f"Running comprehensive evaluation ({num_episodes} episodes)...")
        
        episode_data = []
        
        for episode in range(num_episodes):
            print(f"Episode {episode + 1}/{num_episodes}", end='\r')
            
            # Run single episode with detailed tracking
            env = self.agent.create_environment(render=False)
            if seed is not None:
                obs, _ = env.reset(seed=seed + episode)
            else:
                obs, _ = env.reset()
            
            episode_info = {
                'episode': episode + 1,
                'total_reward': 0,
                'steps': 0,
                'score': 0,
                'actions': [],
                'rewards': []
            }
            
            done = False
            while not done:
                action, _ = self.agent.model.predict(obs, deterministic=greedy)
                obs, reward, done, _, info = env.step(action)
                
                episode_info['total_reward'] += reward
                episode_info['steps'] += 1
                episode_info['actions'].append(int(action))
                episode_info['rewards'].append(float(reward))
                
                if done:
                    episode_info['score'] = info.get('score', 0)
            
            episode_data.append(episode_info)
            env.close()
        
        print()  # New line after progress
        
        # Analyze results
        results = self._analyze_comprehensive_results(episode_data)
        
        if save_results:
            self._save_evaluation_results(results, episode_data)

        return results, episode_data

    def _analyze_comprehensive_results(self, episode_data):
        scores = np.array([e['score'] for e in episode_data], dtype=float)
        rewards = np.array([e['total_reward'] for e in episode_data], dtype=float)
        steps = np.array([e['steps'] for e in episode_data], dtype=float)
        jumps = np.array([sum(e.get('actions', [])) / max(1, len(e.get('actions', []))) * 100.0 for e in episode_data])
        return {
            'summary': {
                'total_episodes': len(episode_data),
                'mean_score': float(np.mean(scores)) if len(scores) else 0.0,
                'std_score': float(np.std(scores)) if len(scores) else 0.0,
                'mean_reward': float(np.mean(rewards)) if len(rewards) else 0.0,
                'mean_steps': float(np.mean(steps)) if len(steps) else 0.0,
            },
            'score_statistics': {
                'min': int(np.min(scores)) if len(scores) else 0,
                'max': int(np.max(scores)) if len(scores) else 0,
                'median': float(np.median(scores)) if len(scores) else 0.0,
                'success_rate': float(np.mean(scores >= 10) * 100.0) if len(scores) else 0.0,
            },
            'action_analysis': {
                'jump_rate': float(np.mean(jumps)) if len(jumps) else 0.0,
            },
        }

    def _save_evaluation_results(self, results, episode_data):
        os.makedirs("evaluation_results", exist_ok=True)
        path = os.path.join("evaluation_results", f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(path, 'w') as f:
            json.dump({'results': results, 'episodes': episode_data}, f, indent=2, default=float)
        print(f"Results saved to {path}")

    def create_evaluation_plots(self, results, episode_data):
        try:
            scores = [e['score'] for e in episode_data]
            plt.figure(figsize=(10, 4))
            plt.subplot(1, 2, 1)
            plt.hist(scores, bins=min(20, max(5, len(set(scores)) if scores else 5)))
            plt.title("Score distribution")
            plt.xlabel("Score")
            plt.subplot(1, 2, 2)
            plt.plot(scores, marker='o')
            plt.title("Score per episode")
            plt.xlabel("Episode")
            os.makedirs("evaluation_results", exist_ok=True)
            out = os.path.join("evaluation_results", f"eval_plot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            plt.tight_layout()
            plt.savefig(out, dpi=150)
            plt.close()
            print(f"Plot saved to {out}")
        except Exception as e:
            print(f"Could not create plots: {e}")

    def benchmark_test(self, duration_minutes=1):
        import time as _time
        end = _time.time() + duration_minutes * 60
        episodes = 0
        scores = []
        while _time.time() < end:
            rewards, sc = self.agent.evaluate(num_episodes=1, render=False)
            scores.append(sc[0])
            episodes += 1
        return {
            'episodes_completed': episodes,
            'average_score': float(np.mean(scores)) if scores else 0.0,
            'best_score': int(np.max(scores)) if scores else 0,
            'episodes_per_minute': episodes / max(1e-6, duration_minutes),
        }
    
    def play_demo_games(self, num_games=3, slow_demo=True, greedy: bool = True, seed: Optional[int] = None):
        """Play demo games with the agent (with rendering and speed controls)"""
        print(f"Playing {num_games} demo games with the trained agent...")
        
        # Speed presets
        speed_presets = {
            'ultra_slow': 0.2,
            'slow': 0.1,
            'normal': 0.05,
            'fast': 0.02,
            'ultra_fast': 0.005,
            'max_speed': 0.001
        }
        
        if slow_demo:
            print("Running in LIVE DEMO mode - normal game speed for better viewing")
            current_speed = 'slow'
        else:
            print("Running in FAST DEMO mode")
            current_speed = 'fast'
        
        sleep_time = speed_presets[current_speed]
        
        print("\n🎮 SPEED CONTROLS:")
        print("  1 = Ultra Slow (0.2s)")
        print("  2 = Slow (0.1s)")  
        print("  3 = Normal (0.05s)")
        print("  4 = Fast (0.02s)")
        print("  5 = Ultra Fast (0.005s)")
        print("  6 = Max Speed (0.001s)")
        print("  ESC = Quit current game")
        print("  SPACE = Pause/Resume")
        print("\nPress these keys during the game to change speed!")
        
        for game in range(num_games):
            print(f"\n--- Demo Game {game + 1} ---")
            print("Watch the game window that will open...")
            input("Press Enter to start the game...")
            
            env = self.agent.create_environment(render=True)
            if seed is not None:
                obs, _ = env.reset(seed=seed + game)
            else:
                obs, _ = env.reset()
            
            total_reward = 0
            steps = 0
            done = False
            paused = False
            start_time = time.time()
            
            print(f"Game {game + 1} started! Watch the agent play...")
            print(f"Current speed: {current_speed} ({sleep_time}s per step)")
            
            # Initialize pygame for keyboard input
            pygame.init()
            
            while not done:
                # Handle keyboard events
                for event in pygame.event.get():
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_1:
                            current_speed = 'ultra_slow'
                            sleep_time = speed_presets[current_speed]
                            print(f"Speed changed to: {current_speed}")
                        elif event.key == pygame.K_2:
                            current_speed = 'slow'
                            sleep_time = speed_presets[current_speed]
                            print(f"Speed changed to: {current_speed}")
                        elif event.key == pygame.K_3:
                            current_speed = 'normal'
                            sleep_time = speed_presets[current_speed]
                            print(f"Speed changed to: {current_speed}")
                        elif event.key == pygame.K_4:
                            current_speed = 'fast'
                            sleep_time = speed_presets[current_speed]
                            print(f"Speed changed to: {current_speed}")
                        elif event.key == pygame.K_5:
                            current_speed = 'ultra_fast'
                            sleep_time = speed_presets[current_speed]
                            print(f"Speed changed to: {current_speed}")
                        elif event.key == pygame.K_6:
                            current_speed = 'max_speed'
                            sleep_time = speed_presets[current_speed]
                            print(f"Speed changed to: {current_speed}")
                        elif event.key == pygame.K_SPACE:
                            paused = not paused
                            if paused:
                                print("⏸️  PAUSED - Press SPACE to resume")
                            else:
                                print("▶️  RESUMED")
                        elif event.key == pygame.K_ESCAPE:
                            print("🛑 Game stopped by user")
                            done = True
                            break
                
                if not paused and not done:
                    # Use greedy flag to control deterministic prediction
                    action, _ = self.agent.model.predict(obs, deterministic=greedy)
                    obs, reward, done, _, info = env.step(action)
                    total_reward += reward
                    steps += 1
                    
                    # Print live stats every 50 steps
                    if steps % 50 == 0:
                        current_score = info.get('score', 0)
                        print(f"  Steps: {steps}, Score: {current_score}, Reward: {total_reward:.1f}, Speed: {current_speed}")
                
                env.render()
                
                if not paused:
                    time.sleep(sleep_time)  # Adjustable speed for better viewing
                else:
                    time.sleep(0.1)  # Small delay when paused
            
            game_time = time.time() - start_time
            score = info.get('score', 0)
            
            print(f"\nGame {game + 1} Results:")
            print(f"  Final Score: {score}")
            print(f"  Total Reward: {total_reward:.2f}")
            print(f"  Steps Survived: {steps}")
            print(f"  Game Duration: {game_time:.1f} seconds")
            
            env.close()
            
            if game < num_games - 1:
                input("Press Enter for next game...")

def main():
    """Main evaluation script with command line interface"""
    parser = argparse.ArgumentParser(description='Evaluate Flappy Bird DQN Agent')
    parser.add_argument('model_path', type=str, help='Path to the trained model')
    parser.add_argument('--quick', action='store_true', help='Run quick evaluation (10 episodes)')
    parser.add_argument('--comprehensive', action='store_true', help='Run comprehensive evaluation (50 episodes)')
    parser.add_argument('--benchmark', type=int, metavar='MINUTES', help='Run benchmark test for specified minutes')
    parser.add_argument('--demo', type=int, metavar='GAMES', default=0, help='Play demo games with rendering (fast mode)')
    parser.add_argument('--live-demo', type=int, metavar='GAMES', default=0, help='Play demo games at normal speed for better viewing')
    parser.add_argument('--episodes', type=int, default=10, help='Number of episodes for evaluation')
    parser.add_argument('--render', action='store_true', help='Render games during evaluation')
    parser.add_argument('--seed', type=int, default=None, help='Seed for reproducible evaluation/demo')
    # Default to greedy=True; allow disabling with --stochastic
    parser.add_argument('--greedy', dest='greedy', action='store_true', default=True, help='Force greedy (deterministic) policy during evaluation/demo')
    parser.add_argument('--stochastic', dest='greedy', action='store_false', help='Disable greedy: allow non-deterministic actions during evaluation/demo')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        return 1
    
    try:
        evaluator = AgentEvaluator(args.model_path)
        
        if args.quick or (not args.comprehensive and not args.benchmark and not args.demo and not args.live_demo):
            # Default to quick evaluation
            results = evaluator.quick_evaluation(num_episodes=args.episodes, render=args.render, greedy=args.greedy, seed=args.seed)
            
            print("\nQuick Evaluation Results:")
            print("=" * 40)
            print(f"Episodes: {results['num_episodes']}")
            print(f"Mean Score: {results['mean_score']:.2f} ± {results['std_score']:.2f}")
            print(f"Best Score: {results['max_score']}")
            print(f"Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        
        if args.comprehensive:
            results, episode_data = evaluator.comprehensive_evaluation(num_episodes=args.episodes, greedy=args.greedy, seed=args.seed)
            
            print("\nComprehensive Evaluation Results:")
            print("=" * 50)
            print(f"Episodes: {results['summary']['total_episodes']}")
            print(f"Mean Score: {results['summary']['mean_score']:.2f} ± {results['summary']['std_score']:.2f}")
            print(f"Best Score: {results['score_statistics']['max']}")
            print(f"Success Rate: {results['score_statistics']['success_rate']:.1f}%")
            print(f"Jump Rate: {results['action_analysis']['jump_rate']:.1f}%")
            
            # Create plots
            evaluator.create_evaluation_plots(results, episode_data)
        
        if args.benchmark:
            results = evaluator.benchmark_test(duration_minutes=args.benchmark)
            
            print(f"\nBenchmark Test Results ({args.benchmark} minutes):")
            print("=" * 50)
            print(f"Episodes Completed: {results['episodes_completed']}")
            print(f"Average Score: {results['average_score']:.2f}")
            print(f"Best Score: {results['best_score']}")
            print(f"Episodes per Minute: {results['episodes_per_minute']:.1f}")
        
        if args.demo > 0:
            evaluator.play_demo_games(num_games=args.demo, slow_demo=False, greedy=args.greedy, seed=args.seed)
        
        if args.live_demo > 0:
            evaluator.play_demo_games(num_games=args.live_demo, slow_demo=True, greedy=args.greedy, seed=args.seed)
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())