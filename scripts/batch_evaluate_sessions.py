"""
Batch Evaluation Script for All Training Sessions

This script executes 10 episodes for each training session in the training_sessions directory
and saves the results as JSON files in each session's directory.
"""

import os
import sys
import json
import glob
import numpy as np
from datetime import datetime
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))
from dqn_agent import FlappyBirdDQNAgent

class BatchSessionEvaluator:
    """
    Batch evaluator for all training sessions
    """
    
    def __init__(self, training_sessions_dir):
        """
        Initialize batch evaluator
        
        Args:
            training_sessions_dir (str): Path to training sessions directory
        """
        self.training_sessions_dir = Path(training_sessions_dir)
        self.results_summary = []
        
    def find_sessions_with_models(self):
        """
        Find all training sessions that have trained models
        
        Returns:
            list: List of session directories with models
        """
        sessions_with_models = []
        
        # Find all session directories
        session_dirs = [d for d in self.training_sessions_dir.iterdir() 
                       if d.is_dir() and d.name.startswith('session_')]
        
        for session_dir in session_dirs:
            model_path = session_dir / 'models' / 'final_model.zip'
            if model_path.exists():
                sessions_with_models.append(session_dir)
                
        return sorted(sessions_with_models)
    
    def evaluate_single_session(self, session_dir, num_episodes=10):
        """
        Evaluate a single training session
        
        Args:
            session_dir (Path): Path to session directory
            num_episodes (int): Number of episodes to evaluate
            
        Returns:
            dict: Evaluation results
        """
        print(f"\nEvaluating session: {session_dir.name}")
        
        # Load model
        model_path = session_dir / 'models' / 'final_model.zip'
        
        try:
            agent = FlappyBirdDQNAgent()
            agent.load_model(str(model_path))
            print(f"✓ Model loaded successfully")
            
            # Run evaluation
            print(f"Running {num_episodes} episodes...")
            rewards, scores = agent.evaluate(num_episodes=num_episodes, render=False)
            
            # Convert to numpy arrays for calculations
            rewards = np.array(rewards)
            scores = np.array(scores)
            
            # Load training config for context
            config_path = session_dir / 'training_config.json'
            training_config = {}
            if config_path.exists():
                with open(config_path, 'r') as f:
                    training_config = json.load(f)
            
            # Prepare results
            results = {
                'session_name': session_dir.name,
                'evaluation_timestamp': datetime.now().isoformat(),
                'model_path': str(model_path),
                'num_episodes': num_episodes,
                'training_config': training_config,
                'episode_results': {
                    'rewards': [float(r) for r in rewards],
                    'scores': [int(s) for s in scores]
                },
                'statistics': {
                    'mean_reward': float(rewards.mean()),
                    'std_reward': float(rewards.std()),
                    'mean_score': float(scores.mean()),
                    'std_score': float(scores.std()),
                    'min_score': int(scores.min()),
                    'max_score': int(scores.max()),
                    'median_score': float(np.median(scores)),
                    'success_rate': float((scores > 0).mean() * 100)  # Percentage of episodes with score > 0
                }
            }
            
            # Save results to session directory
            results_file = session_dir / f'batch_evaluation_10eps_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
            results['results_file_path'] = str(results_file)
            
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
            
            print(f"✓ Results saved to: {results_file}")
            print(f"  Mean Score: {results['statistics']['mean_score']:.2f} ± {results['statistics']['std_score']:.2f}")
            print(f"  Best Score: {results['statistics']['max_score']}")
            print(f"  Success Rate: {results['statistics']['success_rate']:.1f}%")
            
            return results
            
        except Exception as e:
            error_result = {
                'session_name': session_dir.name,
                'evaluation_timestamp': datetime.now().isoformat(),
                'model_path': str(model_path),
                'error': str(e),
                'status': 'failed'
            }
            
            # Save error result
            error_file = session_dir / f'batch_evaluation_error_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
            error_result['results_file_path'] = str(error_file)
            
            with open(error_file, 'w') as f:
                json.dump(error_result, f, indent=2)
            
            print(f"✗ Error evaluating session: {e}")
            print(f"  Error details saved to: {error_file}")
            
            return error_result
    
    def run_batch_evaluation(self, num_episodes=10):
        """
        Run batch evaluation on all sessions with models
        
        Args:
            num_episodes (int): Number of episodes per session
            
        Returns:
            dict: Summary of all evaluations
        """
        print("=" * 60)
        print("BATCH EVALUATION OF ALL TRAINING SESSIONS")
        print("=" * 60)
        
        # Find sessions with models
        sessions = self.find_sessions_with_models()
        print(f"Found {len(sessions)} sessions with trained models")
        
        if not sessions:
            print("No sessions with models found!")
            return {'sessions_evaluated': 0, 'results': []}
        
        # Evaluate each session
        all_results = []
        successful_evaluations = 0
        
        for i, session_dir in enumerate(sessions, 1):
            print(f"\n[{i}/{len(sessions)}] Processing {session_dir.name}")
            
            result = self.evaluate_single_session(session_dir, num_episodes)
            all_results.append(result)
            
            if 'error' not in result:
                successful_evaluations += 1
        
        # Create summary
        summary = {
            'batch_evaluation_timestamp': datetime.now().isoformat(),
            'total_sessions_found': len(sessions),
            'successful_evaluations': successful_evaluations,
            'failed_evaluations': len(sessions) - successful_evaluations,
            'episodes_per_session': num_episodes,
            'results': all_results
        }
        
        # Save summary to main directory
        summary_file = self.training_sessions_dir.parent / f'batch_evaluation_summary_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        summary['summary_file_path'] = str(summary_file)
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Print final summary
        print("\n" + "=" * 60)
        print("BATCH EVALUATION COMPLETE")
        print("=" * 60)
        print(f"Total sessions processed: {len(sessions)}")
        print(f"Successful evaluations: {successful_evaluations}")
        print(f"Failed evaluations: {len(sessions) - successful_evaluations}")
        print(f"Episodes per session: {num_episodes}")
        print(f"Summary saved to: {summary_file}")
        
        if successful_evaluations > 0:
            # Calculate overall statistics
            successful_results = [r for r in all_results if 'error' not in r]
            all_mean_scores = [r['statistics']['mean_score'] for r in successful_results]
            all_max_scores = [r['statistics']['max_score'] for r in successful_results]
            
            print(f"\nOverall Statistics:")
            print(f"  Average mean score across sessions: {sum(all_mean_scores)/len(all_mean_scores):.2f}")
            print(f"  Best score across all sessions: {max(all_max_scores)}")
            print(f"  Best performing session: {successful_results[all_max_scores.index(max(all_max_scores))]['session_name']}")
        
        return summary

def main():
    """Main function with command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Batch evaluate all training sessions')
    parser.add_argument('--sessions-dir', type=str, 
                       default='training_sessions',
                       help='Path to training sessions directory (default: training_sessions)')
    parser.add_argument('--episodes', type=int, default=10,
                       help='Number of episodes per session (default: 10)')
    
    args = parser.parse_args()
    
    # Resolve sessions directory path
    if os.path.isabs(args.sessions_dir):
        sessions_dir = args.sessions_dir
    else:
        # Relative to script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        sessions_dir = os.path.join(os.path.dirname(script_dir), args.sessions_dir)
    
    if not os.path.exists(sessions_dir):
        print(f"Error: Training sessions directory not found: {sessions_dir}")
        return 1
    
    try:
        evaluator = BatchSessionEvaluator(sessions_dir)
        summary = evaluator.run_batch_evaluation(num_episodes=args.episodes)
        
        print(f"\nBatch evaluation completed successfully!")
        print(f"Check individual session directories for detailed results.")
        
        return 0
        
    except Exception as e:
        print(f"Batch evaluation failed: {e}")
        return 1

if __name__ == "__main__":
    exit(main())