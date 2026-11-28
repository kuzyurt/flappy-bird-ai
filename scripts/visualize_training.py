"""
Training Visualization and Analysis Script for Flappy Bird DQN Agent

Analyzes training sessions produced by scripts/train_agent.py and evaluations
from scripts/evaluate_agent.py using NumPy and Matplotlib (no seaborn/pandas required).
"""

import argparse
import csv
import glob
import json
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt


def _moving_average(values, window):
    """Compute trailing moving average with NaN padding for the initial window-1 points."""
    arr = np.asarray(values, dtype=float)
    if window <= 1 or len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=float) / window
    valid = np.convolve(arr, kernel, mode="valid")
    pad = np.full(window - 1, np.nan)
    return np.concatenate([pad, valid])


def _set_boxplot_labels(ax, data, labels):
    """Compatible boxplot labeling across Matplotlib <3.9 and >=3.9."""
    try:
        return ax.boxplot(data, tick_labels=labels)
    except TypeError:
        return ax.boxplot(data, labels=labels)


class TrainingVisualizer:
    """Comprehensive visualization class for training analysis."""

    def __init__(self, training_dir=None):
        self.training_dir = training_dir or "training_sessions"
        self.training_data = None
        self.evaluation_data = None

    def load_training_data(self, session_dir):
        """Load training data from a session directory (monitor.csv or training_progress.json)."""
        try:
            self.training_data = None
            self.evaluation_data = None

            progress_file = os.path.join(session_dir, "training_progress.json")
            if os.path.exists(progress_file):
                with open(progress_file, "r", encoding="utf-8") as f:
                    self.training_data = json.load(f)
                print(f"Loaded training data from: {progress_file}")

            monitor_file = os.path.join(session_dir, "logs", "monitor.csv")
            if self.training_data is None and os.path.exists(monitor_file):
                rewards, lengths, scores = [], [], []
                with open(monitor_file, "r", encoding="utf-8") as f:
                    lines = [ln for ln in f if not ln.startswith("#")]
                reader = csv.DictReader(lines)
                for row in reader:
                    rewards.append(float(row["r"]))
                    lengths.append(int(float(row["l"])))
                    scores.append(int(float(row.get("score", 0))))
                self.training_data = {
                    "episodes": list(range(1, len(rewards) + 1)),
                    "episode_rewards": rewards,
                    "episode_lengths": lengths,
                    "episode_scores": scores,
                }
                print(f"Loaded monitor log from: {monitor_file}")

            eval_candidates = []
            for pattern in (
                os.path.join(session_dir, "evaluation_results.json"),
                os.path.join(session_dir, "evaluation_results", "*", "evaluation_summary.json"),
                os.path.join(session_dir, "batch_evaluation_*.json"),
            ):
                eval_candidates.extend(sorted(glob.glob(pattern)))
            if eval_candidates:
                with open(eval_candidates[-1], "r", encoding="utf-8") as f:
                    self.evaluation_data = json.load(f)
                print(f"Loaded evaluation data from: {eval_candidates[-1]}")

            return self.training_data is not None
        except Exception as e:
            print(f"Error loading training data: {e}")
            return False

    def _finish_figure(self, fig, save_path=None, show=True):
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Plot saved to: {save_path}")
        if show and matplotlib.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)

    def plot_training_curves(self, save_path=None, show=True):
        """Plot comprehensive training curves."""
        if not self.training_data:
            print("No training data loaded!")
            return

        episodes = self.training_data.get("episodes", [])
        rewards = self.training_data.get("episode_rewards", [])
        scores = self.training_data.get("episode_scores", [])
        lengths = self.training_data.get("episode_lengths", [])

        if not episodes:
            print("No episode data found in training data!")
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle("Training Progress Analysis", fontsize=16, fontweight="bold")

        # 1. Episode Rewards
        axes[0, 0].plot(episodes, rewards, alpha=0.6, linewidth=1)
        if len(rewards) > 10:
            window = max(2, min(100, len(rewards) // 10))
            axes[0, 0].plot(episodes, _moving_average(rewards, window), color="red", linewidth=2, label=f"Moving Avg ({window})")
            axes[0, 0].legend()
        axes[0, 0].set_title("Episode Rewards Over Time")
        axes[0, 0].set_xlabel("Episode")
        axes[0, 0].set_ylabel("Reward")
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Episode Scores
        axes[0, 1].plot(episodes, scores, alpha=0.6, linewidth=1, color="green")
        if len(scores) > 10:
            window = max(2, min(100, len(scores) // 10))
            axes[0, 1].plot(episodes, _moving_average(scores, window), color="darkgreen", linewidth=2, label=f"Moving Avg ({window})")
            axes[0, 1].legend()
        axes[0, 1].set_title("Episode Scores Over Time")
        axes[0, 1].set_xlabel("Episode")
        axes[0, 1].set_ylabel("Score")
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Episode Lengths
        axes[0, 2].plot(episodes, lengths, alpha=0.6, linewidth=1, color="orange")
        if len(lengths) > 10:
            window = max(2, min(100, len(lengths) // 10))
            axes[0, 2].plot(episodes, _moving_average(lengths, window), color="darkorange", linewidth=2, label=f"Moving Avg ({window})")
            axes[0, 2].legend()
        axes[0, 2].set_title("Episode Lengths Over Time")
        axes[0, 2].set_xlabel("Episode")
        axes[0, 2].set_ylabel("Steps")
        axes[0, 2].grid(True, alpha=0.3)

        # 4. Reward Distribution
        axes[1, 0].hist(rewards, bins=min(50, max(5, len(rewards))), alpha=0.7, edgecolor="black")
        axes[1, 0].axvline(np.mean(rewards), color="red", linestyle="--", label=f"Mean: {np.mean(rewards):.2f}")
        axes[1, 0].axvline(np.median(rewards), color="green", linestyle="--", label=f"Median: {np.median(rewards):.2f}")
        axes[1, 0].set_title("Reward Distribution")
        axes[1, 0].set_xlabel("Reward")
        axes[1, 0].set_ylabel("Frequency")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 5. Score Distribution
        axes[1, 1].hist(scores, bins=min(30, max(5, len(set(scores)) or 5)), alpha=0.7, edgecolor="black", color="green")
        axes[1, 1].axvline(np.mean(scores), color="red", linestyle="--", label=f"Mean: {np.mean(scores):.2f}")
        axes[1, 1].axvline(np.median(scores), color="darkgreen", linestyle="--", label=f"Median: {np.median(scores):.2f}")
        axes[1, 1].set_title("Score Distribution")
        axes[1, 1].set_xlabel("Score")
        axes[1, 1].set_ylabel("Frequency")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        # 6. Learning Progress (Score vs Episode with trend)
        if len(scores) > 50:
            z = np.polyfit(episodes, scores, 1)
            p = np.poly1d(z)
            axes[1, 2].plot(episodes, scores, alpha=0.4, linewidth=1, color="blue")
            axes[1, 2].plot(episodes, p(episodes), "r--", linewidth=2, label=f"Trend: {z[0]:.4f}x + {z[1]:.2f}")
            for milestone in (5, 10, 20, 30):
                if max(scores) >= milestone:
                    first = next((i for i, s in enumerate(scores) if s >= milestone), None)
                    if first is not None:
                        axes[1, 2].axhline(y=milestone, color="gray", linestyle=":", alpha=0.7)
                        axes[1, 2].axvline(x=episodes[first], color="gray", linestyle=":", alpha=0.7)
            axes[1, 2].legend()
        else:
            axes[1, 2].plot(episodes, scores, alpha=0.7, linewidth=2, color="blue")

        axes[1, 2].set_title("Learning Progress (Score Trend)")
        axes[1, 2].set_xlabel("Episode")
        axes[1, 2].set_ylabel("Score")
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        self._finish_figure(fig, save_path=save_path, show=show)

    def plot_performance_analysis(self, save_path=None, show=True):
        """Plot detailed performance analysis."""
        if not self.training_data:
            print("No training data loaded!")
            return

        rewards = self.training_data.get("episode_rewards", [])
        scores = self.training_data.get("episode_scores", [])
        lengths = self.training_data.get("episode_lengths", [])

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle("Performance Analysis", fontsize=16, fontweight="bold")

        # 1. Reward vs Score correlation
        axes[0, 0].scatter(scores, rewards, alpha=0.6)
        if len(scores) > 1 and np.std(scores) > 0 and np.std(rewards) > 0:
            correlation = np.corrcoef(scores, rewards)[0, 1]
            axes[0, 0].set_title(f"Reward vs Score (r={correlation:.3f})")
        else:
            axes[0, 0].set_title("Reward vs Score")
        axes[0, 0].set_xlabel("Score")
        axes[0, 0].set_ylabel("Reward")
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Score vs Episode Length
        axes[0, 1].scatter(lengths, scores, alpha=0.6, color="green")
        if len(lengths) > 1 and np.std(lengths) > 0 and np.std(scores) > 0:
            correlation = np.corrcoef(lengths, scores)[0, 1]
            axes[0, 1].set_title(f"Score vs Episode Length (r={correlation:.3f})")
        else:
            axes[0, 1].set_title("Score vs Episode Length")
        axes[0, 1].set_xlabel("Episode Length (Steps)")
        axes[0, 1].set_ylabel("Score")
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Performance over training phases
        if len(scores) > 100:
            phase_size = len(scores) // 4
            phases = ["Early", "Mid-Early", "Mid-Late", "Late"]
            phase_scores = [
                scores[i * phase_size : ((i + 1) * phase_size if i < 3 else len(scores))]
                for i in range(4)
            ]
            _set_boxplot_labels(axes[1, 0], phase_scores, phases)
            axes[1, 0].set_title("Performance by Training Phase")
            axes[1, 0].set_ylabel("Score")
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, "Insufficient data\nfor phase analysis\n(need >100 episodes)",
                            ha="center", va="center", transform=axes[1, 0].transAxes)
            axes[1, 0].set_title("Performance by Training Phase")

        # 4. Success rate over time
        if len(scores) > 20:
            window_size = max(20, len(scores) // 20)
            success_rates, windows = [], []
            step = max(1, window_size // 2)
            for i in range(window_size, len(scores) + 1, step):
                window_scores = scores[i - window_size : i]
                success_rates.append(sum(1 for s in window_scores if s > 0) / len(window_scores) * 100)
                windows.append(i)
            axes[1, 1].plot(windows, success_rates, marker="o", linewidth=2)
            axes[1, 1].set_title(f"Success Rate Over Time (window={window_size})")
            axes[1, 1].set_xlabel("Episode")
        else:
            overall_success = sum(1 for s in scores if s > 0) / len(scores) * 100 if scores else 0
            axes[1, 1].bar(["Overall"], [overall_success])
            axes[1, 1].set_title("Overall Success Rate")
        axes[1, 1].set_ylabel("Success Rate (%)")
        axes[1, 1].set_ylim(0, 100)
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        self._finish_figure(fig, save_path=save_path, show=show)

    def create_training_summary(self, save_path=None, show=True):
        """Create a comprehensive training summary report."""
        if not self.training_data:
            print("No training data loaded!")
            return {}

        rewards = self.training_data.get("episode_rewards", [])
        scores = self.training_data.get("episode_scores", [])
        lengths = self.training_data.get("episode_lengths", [])

        stats = {
            "total_episodes": len(rewards),
            "total_training_steps": sum(lengths),
            "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
            "std_reward": float(np.std(rewards)) if rewards else 0.0,
            "mean_score": float(np.mean(scores)) if scores else 0.0,
            "std_score": float(np.std(scores)) if scores else 0.0,
            "best_score": int(max(scores)) if scores else 0,
            "mean_episode_length": float(np.mean(lengths)) if lengths else 0.0,
            "success_rate": sum(1 for s in scores if s > 0) / len(scores) * 100 if scores else 0.0,
        }

        tiers = {
            "beginner": sum(1 for s in scores if s < 5),
            "intermediate": sum(1 for s in scores if 5 <= s < 15),
            "advanced": sum(1 for s in scores if 15 <= s < 30),
            "expert": sum(1 for s in scores if s >= 30),
        }

        improvement = (
            float(np.mean(scores[-len(scores) // 4 :]) - np.mean(scores[: len(scores) // 4]))
            if len(scores) > 50
            else 0.0
        )

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle("Training Summary Report", fontsize=16, fontweight="bold")

        metrics_text = (
            f"Training Summary:\n\n"
            f"Total Episodes: {stats['total_episodes']:,}\n"
            f"Total Training Steps: {stats['total_training_steps']:,}\n\n"
            f"Performance Metrics:\n"
            f"Mean Score: {stats['mean_score']:.2f} +/- {stats['std_score']:.2f}\n"
            f"Best Score: {stats['best_score']}\n"
            f"Success Rate: {stats['success_rate']:.1f}%\n\n"
            f"Episode Statistics:\n"
            f"Mean Length: {stats['mean_episode_length']:.1f} steps\n"
            f"Mean Reward: {stats['mean_reward']:.2f} +/- {stats['std_reward']:.2f}\n\n"
            f"Learning Progress:\n"
            f"Improvement: {improvement:.2f} points\n"
            f"(Late vs Early performance)"
        )
        ax1.text(0.05, 0.95, metrics_text, transform=ax1.transAxes, fontsize=11,
                 verticalalignment="top", fontfamily="monospace")
        ax1.set_title("Key Metrics")
        ax1.axis("off")

        non_zero = [(k, v) for k, v in tiers.items() if v > 0]
        if non_zero:
            tier_colors = {"beginner": "red", "intermediate": "orange", "advanced": "lightgreen", "expert": "green"}
            ax2.pie([v for _, v in non_zero], labels=[k for k, _ in non_zero],
                    autopct="%1.1f%%", colors=[tier_colors[k] for k, _ in non_zero])
        else:
            ax2.text(0.5, 0.5, "No episodes", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("Performance Distribution")

        if len(scores) > 10:
            window = max(2, min(50, len(scores) // 5))
            ax3.plot(scores, alpha=0.3, label="Raw Scores")
            ax3.plot(_moving_average(scores, window), linewidth=2, label=f"Moving Average ({window})")
            ax3.legend()
        else:
            ax3.plot(scores, linewidth=2)
        ax3.set_title("Score Progression")
        ax3.set_xlabel("Episode")
        ax3.set_ylabel("Score")
        ax3.grid(True, alpha=0.3)

        if len(scores) > 20:
            cumulative_best = []
            current_best = 0
            for score in scores:
                current_best = max(current_best, score)
                cumulative_best.append(current_best)
            ax4.plot(cumulative_best, linewidth=2, color="green")
            ax4.set_title("Learning Efficiency (Cumulative Best Score)")
            ax4.set_xlabel("Episode")
            ax4.set_ylabel("Best Score Achieved")
            ax4.grid(True, alpha=0.3)
        else:
            ax4.bar(["Current Best"], [stats["best_score"]])
            ax4.set_title("Best Score Achieved")
            ax4.set_ylabel("Score")

        plt.tight_layout()
        self._finish_figure(fig, save_path=save_path, show=show)
        return stats

    def compare_training_sessions(self, session_dirs, save_path=None, show=True):
        """Compare multiple training sessions."""
        session_data = {}
        for session_dir in session_dirs:
            session_name = os.path.basename(os.path.normpath(session_dir))
            if self.load_training_data(session_dir) and self.training_data:
                session_data[session_name] = self.training_data

        if not session_data:
            print("No valid training sessions found!")
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle("Training Sessions Comparison", fontsize=16, fontweight="bold")

        session_names, mean_scores, best_scores = [], [], []
        summary_text = "Training Sessions Summary:\n\n"

        for session_name, data in session_data.items():
            scores = data.get("episode_scores", [])
            if not scores:
                continue
            episodes = range(len(scores))
            axes[0, 0].plot(episodes, scores, alpha=0.7, label=session_name)
            session_names.append(session_name)
            mean_scores.append(np.mean(scores))
            best_scores.append(max(scores))
            if len(scores) > 10:
                window = max(2, min(50, len(scores) // 5))
                axes[1, 0].plot(_moving_average(scores, window), label=session_name, linewidth=2)
            summary_text += (
                f"{session_name}:\n"
                f"  Episodes: {len(scores)}\n"
                f"  Mean Score: {np.mean(scores):.2f}\n"
                f"  Best Score: {max(scores)}\n"
                f"  Success Rate: {sum(1 for s in scores if s > 0) / len(scores) * 100:.1f}%\n\n"
            )

        axes[0, 0].set_title("Score Progression Comparison")
        axes[0, 0].set_xlabel("Episode")
        axes[0, 0].set_ylabel("Score")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        x = np.arange(len(session_names))
        width = 0.35
        axes[0, 1].bar(x - width / 2, mean_scores, width, label="Mean Score", alpha=0.7)
        axes[0, 1].bar(x + width / 2, best_scores, width, label="Best Score", alpha=0.7)
        axes[0, 1].set_title("Performance Comparison")
        axes[0, 1].set_xlabel("Training Session")
        axes[0, 1].set_ylabel("Score")
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(session_names, rotation=45)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].set_title("Learning Curves (Smoothed)")
        axes[1, 0].set_xlabel("Episode")
        axes[1, 0].set_ylabel("Score (Moving Average)")
        if session_names:
            axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].text(0.05, 0.95, summary_text, transform=axes[1, 1].transAxes,
                        fontsize=10, verticalalignment="top", fontfamily="monospace")
        axes[1, 1].set_title("Session Statistics")
        axes[1, 1].axis("off")

        plt.tight_layout()
        self._finish_figure(fig, save_path=save_path, show=show)

    def list_available_sessions(self):
        """List all available training sessions."""
        if not os.path.exists(self.training_dir):
            print(f"Training directory not found: {self.training_dir}")
            return []

        sessions = []
        for item in sorted(os.listdir(self.training_dir)):
            session_path = os.path.join(self.training_dir, item)
            if not os.path.isdir(session_path):
                continue
            has_data = any(
                os.path.exists(p)
                for p in (
                    os.path.join(session_path, "training_progress.json"),
                    os.path.join(session_path, "logs", "monitor.csv"),
                    os.path.join(session_path, "training_config.json"),
                )
            )
            if has_data:
                sessions.append(session_path)

        print(f"Found {len(sessions)} training sessions:")
        for i, session in enumerate(sessions, 1):
            print(f"  {i}. {os.path.basename(session)}")
        return sessions


def main():
    parser = argparse.ArgumentParser(description="Visualize Flappy Bird DQN Training")
    parser.add_argument("--session", type=str, help="Specific training session directory")
    parser.add_argument("--list", action="store_true", help="List available training sessions")
    parser.add_argument("--compare", nargs="+", help="Compare multiple training sessions")
    parser.add_argument("--curves", action="store_true", help="Plot training curves")
    parser.add_argument("--analysis", action="store_true", help="Plot performance analysis")
    parser.add_argument("--summary", action="store_true", help="Create training summary")
    parser.add_argument("--all", action="store_true", help="Generate all visualizations")
    parser.add_argument("--save", type=str, help="Directory to save plots")
    parser.add_argument("--no-show", action="store_true", help="Do not open interactive plot windows")
    args = parser.parse_args()

    show = not args.no_show
    visualizer = TrainingVisualizer()

    if args.list:
        visualizer.list_available_sessions()
        return

    if args.compare:
        save_path = os.path.join(args.save, "session_comparison.png") if args.save else None
        if args.save:
            os.makedirs(args.save, exist_ok=True)
        visualizer.compare_training_sessions(args.compare, save_path, show=show)
        return

    if args.session:
        session_dir = args.session
    else:
        sessions = visualizer.list_available_sessions()
        if not sessions:
            print("No training sessions found!")
            return
        session_dir = sessions[-1]
        print(f"Using latest session: {os.path.basename(session_dir)}")

    if not visualizer.load_training_data(session_dir):
        print("Failed to load training data!")
        return

    if args.save:
        os.makedirs(args.save, exist_ok=True)

    run_default = not (args.curves or args.analysis or args.summary or args.all)

    if args.curves or args.all or run_default:
        save_path = os.path.join(args.save, "training_curves.png") if args.save else None
        visualizer.plot_training_curves(save_path, show=show)

    if args.analysis or args.all:
        save_path = os.path.join(args.save, "performance_analysis.png") if args.save else None
        visualizer.plot_performance_analysis(save_path, show=show)

    if args.summary or args.all:
        save_path = os.path.join(args.save, "training_summary.png") if args.save else None
        stats = visualizer.create_training_summary(save_path, show=show)
        print("\nTraining Summary Statistics:")
        print("=" * 40)
        for key, value in stats.items():
            label = key.replace("_", " ").title()
            print(f"{label}: {value:.2f}" if isinstance(value, float) else f"{label}: {value}")


if __name__ == "__main__":
    main()
