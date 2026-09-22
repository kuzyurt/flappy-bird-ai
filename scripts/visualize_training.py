"""
Training Visualization and Analysis Script for Flappy Bird DQN Agent

This script provides comprehensive visualization tools for analyzing
training progress, agent performance, and learning curves.
"""

import argparse
import json
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pandas as pd

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class TrainingVisualizer:
    """
    Comprehensive visualization class for training analysis
    """
    
    def __init__(self, training_dir=None):
        """
        Initialize visualizer
        
        Args:
            training_dir (str): Directory containing training logs and models
        """
        self.training_dir = training_dir or "training_sessions"
        self.training_data = None
        self.evaluation_data = None
    
    def load_training_data(self, session_dir):
        """Load training data from a specific session"""
        try:
            # Load training progress
            progress_file = os.path.join(session_dir, "training_progress.json")
            if os.path.exists(progress_file):
                with open(progress_file, 'r') as f:
                    self.training_data = json.load(f)
                print(f"Loaded training data from: {progress_file}")
            
            # Load evaluation data if available
            eval_files = glob.glob(os.path.join(session_dir, "evaluation_results/*/evaluation_summary.json"))
            if eval_files:
                with open(eval_files[-1], 'r') as f:  # Load most recent evaluation
                    self.evaluation_data = json.load(f)
                print(f"Loaded evaluation data from: {eval_files[-1]}")
            
            return True
        except Exception as e:
            print(f"Error loading training data: {e}")
            return False
    
    def plot_training_curves(self, save_path=None):
        """Plot comprehensive training curves"""
        if not self.training_data:
            print("No training data loaded!")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Training Progress Analysis', fontsize=16, fontweight='bold')
        
        # Extract data
        episodes = self.training_data.get('episodes', [])
        rewards = self.training_data.get('episode_rewards', [])
        scores = self.training_data.get('episode_scores', [])
        lengths = self.training_data.get('episode_lengths', [])
        
        if not episodes:
            print("No episode data found in training data!")
            return
        
        # 1. Episode Rewards
        axes[0, 0].plot(episodes, rewards, alpha=0.6, linewidth=1)
        if len(rewards) > 10:
            # Add moving average
            window = min(100, len(rewards) // 10)
            moving_avg = pd.Series(rewards).rolling(window=window).mean()
            axes[0, 0].plot(episodes, moving_avg, color='red', linewidth=2, label=f'Moving Avg ({window})')
            axes[0, 0].legend()
        axes[0, 0].set_title('Episode Rewards Over Time')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Episode Scores
        axes[0, 1].plot(episodes, scores, alpha=0.6, linewidth=1, color='green')
        if len(scores) > 10:
            window = min(100, len(scores) // 10)
            moving_avg = pd.Series(scores).rolling(window=window).mean()
            axes[0, 1].plot(episodes, moving_avg, color='darkgreen', linewidth=2, label=f'Moving Avg ({window})')
            axes[0, 1].legend()
        axes[0, 1].set_title('Episode Scores Over Time')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Episode Lengths
        axes[0, 2].plot(episodes, lengths, alpha=0.6, linewidth=1, color='orange')
        if len(lengths) > 10:
            window = min(100, len(lengths) // 10)
            moving_avg = pd.Series(lengths).rolling(window=window).mean()
            axes[0, 2].plot(episodes, moving_avg, color='darkorange', linewidth=2, label=f'Moving Avg ({window})')
            axes[0, 2].legend()
        axes[0, 2].set_title('Episode Lengths Over Time')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Steps')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Reward Distribution
        axes[1, 0].hist(rewards, bins=50, alpha=0.7, edgecolor='black')
        axes[1, 0].axvline(np.mean(rewards), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(rewards):.2f}')
        axes[1, 0].axvline(np.median(rewards), color='green', linestyle='--', 
                          label=f'Median: {np.median(rewards):.2f}')
        axes[1, 0].set_title('Reward Distribution')
        axes[1, 0].set_xlabel('Reward')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Score Distribution
        axes[1, 1].hist(scores, bins=30, alpha=0.7, edgecolor='black', color='green')
        axes[1, 1].axvline(np.mean(scores), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(scores):.2f}')
        axes[1, 1].axvline(np.median(scores), color='darkgreen', linestyle='--', 
                          label=f'Median: {np.median(scores):.2f}')
        axes[1, 1].set_title('Score Distribution')
        axes[1, 1].set_xlabel('Score')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Learning Progress (Score vs Episode with trend)
        if len(scores) > 50:
            # Calculate trend line
            z = np.polyfit(episodes, scores, 1)
            p = np.poly1d(z)
            axes[1, 2].plot(episodes, scores, alpha=0.4, linewidth=1, color='blue')
            axes[1, 2].plot(episodes, p(episodes), "r--", linewidth=2, 
                           label=f'Trend: {z[0]:.4f}x + {z[1]:.2f}')
            
            # Add performance milestones
            milestones = [5, 10, 20, 30]
            for milestone in milestones:
                if max(scores) >= milestone:
                    first_achievement = next((i for i, s in enumerate(scores) if s >= milestone), None)
                    if first_achievement:
                        axes[1, 2].axhline(y=milestone, color='gray', linestyle=':', alpha=0.7)
                        axes[1, 2].axvline(x=episodes[first_achievement], color='gray', linestyle=':', alpha=0.7)
            
            axes[1, 2].legend()
        else:
            axes[1, 2].plot(episodes, scores, alpha=0.7, linewidth=2, color='blue')
        
        axes[1, 2].set_title('Learning Progress (Score Trend)')
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('Score')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training curves saved to: {save_path}")
        
        plt.show()
    
    def plot_performance_analysis(self, save_path=None):
        """Plot detailed performance analysis"""
        if not self.training_data:
            print("No training data loaded!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Performance Analysis', fontsize=16, fontweight='bold')
        
        rewards = self.training_data.get('episode_rewards', [])
        scores = self.training_data.get('episode_scores', [])
        lengths = self.training_data.get('episode_lengths', [])
        
        # 1. Reward vs Score correlation
        axes[0, 0].scatter(scores, rewards, alpha=0.6)
        if len(scores) > 1 and len(rewards) > 1:
            correlation = np.corrcoef(scores, rewards)[0, 1]
            axes[0, 0].set_title(f'Reward vs Score (r={correlation:.3f})')
        else:
            axes[0, 0].set_title('Reward vs Score')
        axes[0, 0].set_xlabel('Score')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Score vs Episode Length
        axes[0, 1].scatter(lengths, scores, alpha=0.6, color='green')
        if len(lengths) > 1 and len(scores) > 1:
            correlation = np.corrcoef(lengths, scores)[0, 1]
            axes[0, 1].set_title(f'Score vs Episode Length (r={correlation:.3f})')
        else:
            axes[0, 1].set_title('Score vs Episode Length')
        axes[0, 1].set_xlabel('Episode Length (Steps)')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Performance over training phases
        if len(scores) > 100:
            # Divide training into phases
            phase_size = len(scores) // 4
            phases = ['Early', 'Mid-Early', 'Mid-Late', 'Late']
            phase_scores = []
            
            for i in range(4):
                start_idx = i * phase_size
                end_idx = (i + 1) * phase_size if i < 3 else len(scores)
                phase_scores.append(scores[start_idx:end_idx])
            
            axes[1, 0].boxplot(phase_scores, labels=phases)
            axes[1, 0].set_title('Performance by Training Phase')
            axes[1, 0].set_ylabel('Score')
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, 'Insufficient data\nfor phase analysis\n(need >100 episodes)', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Performance by Training Phase')
        
        # 4. Success rate over time
        if len(scores) > 20:
            window_size = max(20, len(scores) // 20)
            success_rates = []
            windows = []
            
            for i in range(window_size, len(scores) + 1, window_size // 2):
                window_scores = scores[i-window_size:i]
                success_rate = sum(1 for s in window_scores if s > 0) / len(window_scores) * 100
                success_rates.append(success_rate)
                windows.append(i)
            
            axes[1, 1].plot(windows, success_rates, marker='o', linewidth=2)
            axes[1, 1].set_title(f'Success Rate Over Time (window={window_size})')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Success Rate (%)')
            axes[1, 1].set_ylim(0, 100)
            axes[1, 1].grid(True, alpha=0.3)
        else:
            overall_success = sum(1 for s in scores if s > 0) / len(scores) * 100 if scores else 0
            axes[1, 1].bar(['Overall'], [overall_success])
            axes[1, 1].set_title('Overall Success Rate')
            axes[1, 1].set_ylabel('Success Rate (%)')
            axes[1, 1].set_ylim(0, 100)
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Performance analysis saved to: {save_path}")
        
        plt.show()
    
    def create_training_summary(self, save_path=None):
        """Create a comprehensive training summary report"""
        if not self.training_data:
            print("No training data loaded!")
            return
        
        rewards = self.training_data.get('episode_rewards', [])
        scores = self.training_data.get('episode_scores', [])
        lengths = self.training_data.get('episode_lengths', [])
        
        # Calculate statistics
        stats = {
            'total_episodes': len(rewards),
            'total_training_steps': sum(lengths),
            'mean_reward': np.mean(rewards) if rewards else 0,
            'std_reward': np.std(rewards) if rewards else 0,
            'mean_score': np.mean(scores) if scores else 0,
            'std_score': np.std(scores) if scores else 0,
            'best_score': max(scores) if scores else 0,
            'mean_episode_length': np.mean(lengths) if lengths else 0,
            'success_rate': sum(1 for s in scores if s > 0) / len(scores) * 100 if scores else 0
        }
        
        # Performance tiers
        tiers = {
            'beginner': sum(1 for s in scores if s < 5),
            'intermediate': sum(1 for s in scores if 5 <= s < 15),
            'advanced': sum(1 for s in scores if 15 <= s < 30),
            'expert': sum(1 for s in scores if s >= 30)
        }
        
        # Learning progress
        if len(scores) > 50:
            early_scores = scores[:len(scores)//4]
            late_scores = scores[-len(scores)//4:]
            improvement = np.mean(late_scores) - np.mean(early_scores)
        else:
            improvement = 0
        
        # Create summary plot
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Training Summary Report', fontsize=16, fontweight='bold')
        
        # 1. Key metrics
        metrics_text = f"""Training Summary:
        
Total Episodes: {stats['total_episodes']:,}
Total Training Steps: {stats['total_training_steps']:,}

Performance Metrics:
Mean Score: {stats['mean_score']:.2f} ± {stats['std_score']:.2f}
Best Score: {stats['best_score']}
Success Rate: {stats['success_rate']:.1f}%

Episode Statistics:
Mean Length: {stats['mean_episode_length']:.1f} steps
Mean Reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}

Learning Progress:
Improvement: {improvement:.2f} points
(Late vs Early performance)"""
        
        ax1.text(0.05, 0.95, metrics_text, transform=ax1.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace')
        ax1.set_title('Key Metrics')
        ax1.axis('off')
        
        # 2. Performance distribution
        tier_names = list(tiers.keys())
        tier_counts = list(tiers.values())
        colors = ['red', 'orange', 'lightgreen', 'green']
        
        ax2.pie(tier_counts, labels=tier_names, autopct='%1.1f%%', colors=colors)
        ax2.set_title('Performance Distribution')
        
        # 3. Score progression
        if len(scores) > 10:
            window = min(50, len(scores) // 5)
            moving_avg = pd.Series(scores).rolling(window=window).mean()
            ax3.plot(scores, alpha=0.3, label='Raw Scores')
            ax3.plot(moving_avg, linewidth=2, label=f'Moving Average ({window})')
            ax3.legend()
        else:
            ax3.plot(scores, linewidth=2)
        ax3.set_title('Score Progression')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Score')
        ax3.grid(True, alpha=0.3)
        
        # 4. Training efficiency
        if len(scores) > 20:
            # Calculate cumulative best score
            cumulative_best = []
            current_best = 0
            for score in scores:
                if score > current_best:
                    current_best = score
                cumulative_best.append(current_best)
            
            ax4.plot(cumulative_best, linewidth=2, color='green')
            ax4.set_title('Learning Efficiency (Cumulative Best Score)')
            ax4.set_xlabel('Episode')
            ax4.set_ylabel('Best Score Achieved')
            ax4.grid(True, alpha=0.3)
        else:
            ax4.bar(['Current Best'], [stats['best_score']])
            ax4.set_title('Best Score Achieved')
            ax4.set_ylabel('Score')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training summary saved to: {save_path}")
        
        plt.show()
        
        return stats
    
    def compare_training_sessions(self, session_dirs, save_path=None):
        """Compare multiple training sessions"""
        session_data = {}
        
        for session_dir in session_dirs:
            session_name = os.path.basename(session_dir)
            try:
                progress_file = os.path.join(session_dir, "training_progress.json")
                with open(progress_file, 'r') as f:
                    session_data[session_name] = json.load(f)
            except Exception as e:
                print(f"Could not load session {session_name}: {e}")
        
        if not session_data:
            print("No valid training sessions found!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Sessions Comparison', fontsize=16, fontweight='bold')
        
        # 1. Score progression comparison
        for session_name, data in session_data.items():
            scores = data.get('episode_scores', [])
            if scores:
                episodes = range(len(scores))
                axes[0, 0].plot(episodes, scores, alpha=0.7, label=session_name)
        
        axes[0, 0].set_title('Score Progression Comparison')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Performance statistics comparison
        session_names = []
        mean_scores = []
        best_scores = []
        
        for session_name, data in session_data.items():
            scores = data.get('episode_scores', [])
            if scores:
                session_names.append(session_name)
                mean_scores.append(np.mean(scores))
                best_scores.append(max(scores))
        
        x = np.arange(len(session_names))
        width = 0.35
        
        axes[0, 1].bar(x - width/2, mean_scores, width, label='Mean Score', alpha=0.7)
        axes[0, 1].bar(x + width/2, best_scores, width, label='Best Score', alpha=0.7)
        axes[0, 1].set_title('Performance Comparison')
        axes[0, 1].set_xlabel('Training Session')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(session_names, rotation=45)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Learning efficiency comparison
        for session_name, data in session_data.items():
            scores = data.get('episode_scores', [])
            if scores and len(scores) > 10:
                # Calculate moving average
                window = min(50, len(scores) // 5)
                moving_avg = pd.Series(scores).rolling(window=window).mean()
                axes[1, 0].plot(moving_avg, label=session_name, linewidth=2)
        
        axes[1, 0].set_title('Learning Curves (Smoothed)')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Score (Moving Average)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Training summary table
        summary_text = "Training Sessions Summary:\n\n"
        for session_name, data in session_data.items():
            scores = data.get('episode_scores', [])
            rewards = data.get('episode_rewards', [])
            if scores:
                summary_text += f"{session_name}:\n"
                summary_text += f"  Episodes: {len(scores)}\n"
                summary_text += f"  Mean Score: {np.mean(scores):.2f}\n"
                summary_text += f"  Best Score: {max(scores)}\n"
                summary_text += f"  Success Rate: {sum(1 for s in scores if s > 0) / len(scores) * 100:.1f}%\n\n"
        
        axes[1, 1].text(0.05, 0.95, summary_text, transform=axes[1, 1].transAxes, 
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        axes[1, 1].set_title('Session Statistics')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Session comparison saved to: {save_path}")
        
        plt.show()
    
    def list_available_sessions(self):
        """List all available training sessions"""
        if not os.path.exists(self.training_dir):
            print(f"Training directory not found: {self.training_dir}")
            return []
        
        sessions = []
        for item in os.listdir(self.training_dir):
            session_path = os.path.join(self.training_dir, item)
            if os.path.isdir(session_path):
                progress_file = os.path.join(session_path, "training_progress.json")
                if os.path.exists(progress_file):
                    sessions.append(session_path)
        
        print(f"Found {len(sessions)} training sessions:")
        for i, session in enumerate(sessions, 1):
            print(f"  {i}. {os.path.basename(session)}")
        
        return sessions

def main():
    """Main visualization script with command line interface"""
    parser = argparse.ArgumentParser(description='Visualize Flappy Bird DQN Training')
    parser.add_argument('--session', type=str, help='Specific training session directory')
    parser.add_argument('--list', action='store_true', help='List available training sessions')
    parser.add_argument('--compare', nargs='+', help='Compare multiple training sessions')
    parser.add_argument('--curves', action='store_true', help='Plot training curves')
    parser.add_argument('--analysis', action='store_true', help='Plot performance analysis')
    parser.add_argument('--summary', action='store_true', help='Create training summary')
    parser.add_argument('--all', action='store_true', help='Generate all visualizations')
    parser.add_argument('--save', type=str, help='Directory to save plots')
    
    args = parser.parse_args()
    
    visualizer = TrainingVisualizer()
    
    if args.list:
        visualizer.list_available_sessions()
        return
    
    if args.compare:
        session_dirs = args.compare
        save_path = os.path.join(args.save, "session_comparison.png") if args.save else None
        visualizer.compare_training_sessions(session_dirs, save_path)
        return
    
    # Load specific session or find the latest one
    if args.session:
        session_dir = args.session
    else:
        sessions = visualizer.list_available_sessions()
        if not sessions:
            print("No training sessions found!")
            return
        session_dir = sessions[-1]  # Use latest session
        print(f"Using latest session: {os.path.basename(session_dir)}")
    
    if not visualizer.load_training_data(session_dir):
        print("Failed to load training data!")
        return
    
    # Create save directory if specified
    if args.save:
        os.makedirs(args.save, exist_ok=True)
    
    # Generate requested visualizations
    if args.curves or args.all:
        save_path = os.path.join(args.save, "training_curves.png") if args.save else None
        visualizer.plot_training_curves(save_path)
    
    if args.analysis or args.all:
        save_path = os.path.join(args.save, "performance_analysis.png") if args.save else None
        visualizer.plot_performance_analysis(save_path)
    
    if args.summary or args.all:
        save_path = os.path.join(args.save, "training_summary.png") if args.save else None
        stats = visualizer.create_training_summary(save_path)
        
        # Print summary statistics
        print("\nTraining Summary Statistics:")
        print("=" * 40)
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"{key.replace('_', ' ').title()}: {value:.2f}")
            else:
                print(f"{key.replace('_', ' ').title()}: {value}")

if __name__ == "__main__":
    main()