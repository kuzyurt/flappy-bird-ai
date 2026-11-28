"""
Deep Q-Network (DQN) Agent for Flappy Bird

This module implements a DQN agent using Stable Baselines3 to train
on the Flappy Bird environment with infinite auto-generated maps.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.buffers import ReplayBuffer, ReplayBufferSamples
import gymnasium as gym
from gymnasium import spaces
import torch
from typing import Optional

try:
    from flappy_bird_env import FlappyBirdEnv
except ImportError:
    from src.flappy_bird_env import FlappyBirdEnv

# Allow `DQN.load("models/best_model.zip")` even when imported as `src.dqn_agent`
sys.modules.setdefault("dqn_agent", sys.modules[__name__])

class FlappyBirdGymEnv(gym.Env):
    """
    Gymnasium-compatible wrapper for FlappyBirdEnv
    """
    
    def __init__(self, render_mode=None, reward_mode: str = 'sparse'):
        super().__init__()
        
        self.flappy_env = FlappyBirdEnv(render=(render_mode == 'human'), reward_mode=reward_mode)
        
        # Define action and observation space
        self.action_space = spaces.Discrete(2)  # 0: no action, 1: jump
        
        # State space: [bird_y_norm, bird_velocity_norm, horizontal_distance_norm, vertical_distance_norm]
        self.observation_space = spaces.Box(
            low=np.array([0.0, -1.0, 0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        self.render_mode = render_mode
        self.reward_mode = reward_mode
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        state = self.flappy_env.reset()
        return state.astype(np.float32), {}
    
    def step(self, action):
        state, reward, done, info = self.flappy_env.step(action)
        return state.astype(np.float32), reward, done, False, info
    
    def render(self):
        if self.render_mode == 'human':
            return self.flappy_env.render()
    
    def close(self):
        self.flappy_env.close()

class TrainingCallback(BaseCallback):
    """
    Custom callback for monitoring training progress
    """
    
    def __init__(self, check_freq: int, log_dir: str, verbose=1, early_stop_reward: float | None = None,
                 lr_reduce_trigger: float | None = None, lr_reduction_factor: float = 0.5,
                 make_eval_env=None, eval_episodes: int = 10):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, 'best_model')
        self.save_path_median = os.path.join(log_dir, 'best_model_median')
        self.best_mean_reward = -np.inf
        self.best_median_score = -np.inf
        
        # Early stopping / LR scheduling params
        self.early_stop_reward = early_stop_reward
        self.lr_reduce_trigger = lr_reduce_trigger
        self.lr_reduction_factor = lr_reduction_factor
        self.lr_reduced = False
        
        # For plotting
        self.episode_rewards = []
        self.episode_lengths = []
        self.scores = []
        self.median_scores = []
        self.early_death_rates = []  # % episodes with score < 5
        
        # Eval env factory
        self.make_eval_env = make_eval_env
        self.eval_episodes = eval_episodes
        
    def _init_callback(self) -> None:
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)
        if self.save_path_median is not None:
            os.makedirs(self.save_path_median, exist_ok=True)
    
    def _run_quick_eval(self):
        """Run a quick greedy evaluation to compute median score and early-death rate."""
        if self.make_eval_env is None:
            return None
        try:
            env = self.make_eval_env()
            scores = []
            for i in range(self.eval_episodes):
                obs, _ = env.reset()
                done = False
                score = 0
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, done, _, info = env.step(action)
                    if done:
                        score = info.get('score', 0)
                scores.append(score)
            env.close()
            scores = np.array(scores)
            median_score = float(np.median(scores))
            early_rate = float(np.mean(scores < 5))
            return median_score, early_rate
        except Exception as e:
            if self.verbose > 0:
                print(f"Quick eval failed: {e}")
            return None

    def _per_priority_refresh(self, max_samples: int = 2048, eps: float = 1e-6):
        """If a PER-like buffer is used, refresh its priorities using TD-errors on a random subset.
        This provides adaptive prioritization even though SB3's DQN does not natively update PER weights.
        """
        buf = getattr(self.model, 'replay_buffer', None)
        if buf is None or not hasattr(buf, 'set_priorities'):
            return
        try:
            # Determine current buffer size
            current_size = buf.buffer_size if getattr(buf, 'full', False) else buf.pos
            if current_size is None or current_size <= 0:
                return
            # Require a minimal fill before computing TD errors
            if current_size < max(1000, getattr(self.model, 'batch_size', 64) * 10):
                return
            # Sample random indices uniformly for TD-error refresh
            k = min(max_samples, current_size)
            indices = np.random.randint(0, current_size, size=k)
            # Use internal sampler to fetch tensors on correct device
            samples: ReplayBufferSamples = buf._get_samples(indices)
            with torch.no_grad():
                # Q(s,a)
                q_values = self.model.policy.q_net(samples.observations)
                if samples.actions.dtype != torch.long:
                    actions_idx = samples.actions.long()
                else:
                    actions_idx = samples.actions
                q_sa = q_values.gather(1, actions_idx).squeeze(1)
                # max_a' Q_target(s', a')
                next_q_values = self.model.policy.q_net_target(samples.next_observations)
                next_q_max = next_q_values.max(dim=1)[0]
                # y = r + gamma * (1 - done) * maxQ'
                dones = samples.dones.float().squeeze(1)
                rewards = samples.rewards.squeeze(1)
                targets = rewards + (1.0 - dones) * self.model.gamma * next_q_max
                td_errors = (targets - q_sa).abs().detach().cpu().numpy()
            # Update priorities (ensure non-zero)
            buf.set_priorities(indices, td_errors + eps)
        except Exception as e:
            if self.verbose > 0:
                print(f"PER priority refresh failed: {e}")

    def _per_alpha_anneal(self):
        """If PER buffer supports alpha annealing, update alpha based on current timesteps."""
        buf = getattr(self.model, 'replay_buffer', None)
        if buf is None or not hasattr(buf, 'update_alpha'):
            return
        try:
            buf.update_alpha(self.num_timesteps)
        except Exception as e:
            if self.verbose > 0:
                print(f"PER alpha anneal failed: {e}")
    
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # Get training statistics
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep_info['r'] for ep_info in self.model.ep_info_buffer])
                mean_length = np.mean([ep_info['l'] for ep_info in self.model.ep_info_buffer])
                
                self.episode_rewards.append(mean_reward)
                self.episode_lengths.append(mean_length)
                
                if self.verbose > 0:
                    print(f"Num timesteps: {self.num_timesteps}")
                    print(f"Mean reward: {mean_reward:.2f}, Mean length: {mean_length:.2f}")
                
                # Save best model by mean reward
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    if self.verbose > 0:
                        print(f"New best mean reward: {self.best_mean_reward:.2f}")
                        print(f"Saving model to {self.save_path}")
                    self.model.save(self.save_path)
                    
                    # Optional learning-rate scheduling once performance threshold hit
                    if (self.lr_reduce_trigger is not None and not self.lr_reduced and
                            self.best_mean_reward >= self.lr_reduce_trigger):
                        if self.verbose > 0:
                            print("Performance plateau reached — reducing learning rate.")
                        try:
                            for param_group in self.model.policy.optimizer.param_groups:
                                param_group['lr'] *= self.lr_reduction_factor
                            self.lr_reduced = True
                        except Exception as e:
                            if self.verbose > 0:
                                print(f"Could not reduce learning rate: {e}")
            
            # Quick evaluation for median score and early-death rate
            eval_stats = self._run_quick_eval()
            if eval_stats is not None:
                median_score, early_rate = eval_stats
                self.median_scores.append(median_score)
                self.early_death_rates.append(early_rate)
                if self.verbose > 0:
                    print(f"[Eval] Median score: {median_score:.2f} | Early deaths (<5 pipes): {early_rate*100:.1f}%")
                if median_score > self.best_median_score:
                    self.best_median_score = median_score
                    if self.verbose > 0:
                        print(f"New best median score: {self.best_median_score:.2f}")
                        print(f"Saving model to {self.save_path_median}")
                    self.model.save(self.save_path_median)
            
            # Refresh PER priorities if enabled
            self._per_priority_refresh()
            # Anneal PER alpha if configured
            self._per_alpha_anneal()
            
            # Early stopping check (after updating best_mean_reward)
            if self.early_stop_reward is not None and self.best_mean_reward >= self.early_stop_reward:
                if self.verbose > 0:
                    print(f"Early stopping triggered. Target mean reward {self.early_stop_reward} reached.")
                return False  # Returning False stops training
        
        return True

class PrioritizedReplayBufferSimple(ReplayBuffer):
    """
    A simple proportional prioritized replay buffer compatible with SB3's ReplayBuffer API.
    Note: SB3's DQN does not natively support PER (no IS weights or priority updates in the algo),
    so we implement prioritized sampling and expose a set_priorities method. Priorities are
    periodically refreshed from a callback using TD-errors.
    """
    def __init__(self, *args,
                 alpha: float = 0.6,
                 alpha_end: float | None = None,
                 alpha_anneal_steps: int | None = None,
                 eps: float = 1e-6,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha_start = float(alpha)
        self.alpha_end = float(alpha_end) if alpha_end is not None else self.alpha_start
        self.alpha_anneal_steps = int(alpha_anneal_steps) if alpha_anneal_steps else 0
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.priorities = np.zeros((self.buffer_size,), dtype=np.float32)
        self.max_priority = 1.0
    
    def update_alpha(self, current_step: int):
        if self.alpha_anneal_steps and self.alpha_anneal_steps > 0:
            frac = min(1.0, max(0.0, current_step / float(self.alpha_anneal_steps)))
            self.alpha = self.alpha_start + (self.alpha_end - self.alpha_start) * frac
    
    def add(self, *args, **kwargs) -> None:
        # Record index before super() advances the pointer
        idx = self.pos
        super().add(*args, **kwargs)
        # Set new transition with max priority to guarantee at least one sampling
        self.priorities[idx] = max(self.max_priority, self.eps)
    
    def _current_size(self) -> int:
        return self.buffer_size if self.full else self.pos
    
    def sample(self, batch_size: int, env: Optional[DummyVecEnv] = None) -> ReplayBufferSamples:
        size = self._current_size()
        if size == 0:
            # Fallback to parent implementation (will error appropriately)
            return super().sample(batch_size, env)
        # Compute sampling probabilities
        scaled = np.power(self.priorities[:size] + self.eps, self.alpha)
        prob = scaled / np.sum(scaled)
        # Sample indices according to priorities
        indices = np.random.choice(size, size=batch_size, replace=(size < batch_size), p=prob)
        return self._get_samples(indices, env)
    
    def set_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        priorities = np.asarray(priorities).astype(np.float32)
        indices = np.asarray(indices).astype(np.int64)
        valid_mask = (indices >= 0) & (indices < self.buffer_size)
        if not np.any(valid_mask):
            return
        self.priorities[indices[valid_mask]] = np.maximum(priorities[valid_mask], self.eps)
        self.max_priority = max(self.max_priority, float(np.max(priorities[valid_mask])))

class FlappyBirdDQNAgent:
    """
    DQN Agent for Flappy Bird with training and evaluation capabilities
    """
    
    def __init__(self, 
                 learning_rate=1e-4,
                 buffer_size=200000,
                 learning_starts=1000,
                 batch_size=64,
                 tau=1.0,
                 gamma=0.99,
                 train_freq=4,
                 gradient_steps=1,
                 target_update_interval=1000,
                 exploration_fraction=0.3,
                 exploration_initial_eps=1.0,
                 exploration_final_eps=0.05,
                 max_grad_norm=10,
                 tensorboard_log="./tensorboard_logs/",
                 verbose=1,
                 reward_mode: str = 'sparse',
                 # PER-lite controls
                 per_enabled: bool = False,
                 per_alpha: float = 0.6,
                 per_alpha_end: float | None = None,
                 per_alpha_anneal_steps: int | None = None,
                 per_eps: float = 1e-6,
                 model_dir: str = "models",
                 log_dir: str = "logs",
                 ):
        """
        Initialize the DQN agent with hyperparameters
        """
        
        self.hyperparams = {
            'learning_rate': learning_rate,
            'buffer_size': buffer_size,
            'learning_starts': learning_starts,
            'batch_size': batch_size,
            'tau': tau,
            'gamma': gamma,
            'train_freq': train_freq,
            'gradient_steps': gradient_steps,
            'target_update_interval': target_update_interval,
            'exploration_fraction': exploration_fraction,
            'exploration_initial_eps': exploration_initial_eps,
            'exploration_final_eps': exploration_final_eps,
            'max_grad_norm': max_grad_norm,
            'tensorboard_log': tensorboard_log,
            'verbose': verbose,
            'device': 'cuda' if torch.cuda.is_available() else 'auto'
        }
        
        # Enable PER-lite prioritized sampling if requested
        if per_enabled:
            rb_kwargs = dict(alpha=per_alpha, eps=per_eps)
            if per_alpha_end is not None:
                rb_kwargs['alpha_end'] = per_alpha_end
            if per_alpha_anneal_steps is not None and per_alpha_anneal_steps > 0:
                rb_kwargs['alpha_anneal_steps'] = int(per_alpha_anneal_steps)
            self.hyperparams['replay_buffer_class'] = PrioritizedReplayBufferSimple
            self.hyperparams['replay_buffer_kwargs'] = rb_kwargs
        
        self.reward_mode = reward_mode
        self.model_dir = model_dir
        self.log_dir = log_dir
        
        self.model = None
        self.env = None
        self.eval_env = None
        
        # Create directories
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        if tensorboard_log:
            os.makedirs(tensorboard_log, exist_ok=True)
    
    def create_environment(self, render=False):
        """Create and return the training environment"""
        return FlappyBirdGymEnv(render_mode='human' if render else None, reward_mode=self.reward_mode)
    
    def setup_training(self, total_timesteps=100000):
        """
        Set up the training environment and model
        """
        # Create training environment
        self.env = DummyVecEnv([lambda: Monitor(self.create_environment(render=False), self.log_dir, info_keywords=("score",))])
        
        # Create evaluation environment
        self.eval_env = DummyVecEnv([lambda: self.create_environment(render=False)])
        
        # Create or attach DQN model
        if self.model is None:
            # Fresh model with current hyperparameters
            self.model = DQN(
                "MlpPolicy",
                self.env,
                **self.hyperparams
            )
        else:
            # Continue training from a loaded checkpoint: attach env instead of overwriting the model
            try:
                self.model.set_env(self.env)
            except Exception:
                # Fallback: if set_env is unavailable for any reason, recreate model (last resort)
                self.model = DQN(
                    "MlpPolicy",
                    self.env,
                    **self.hyperparams
                )
            # Ensure tensorboard log path is respected when resuming
            try:
                if hasattr(self.model, 'tensorboard_log'):
                    self.model.tensorboard_log = self.hyperparams.get('tensorboard_log', getattr(self.model, 'tensorboard_log', None))
            except Exception:
                pass
        
        print("DQN Agent setup complete!")
        print(f"Action space: {self.env.action_space}")
        print(f"Observation space: {self.env.observation_space}")
        print(f"Total timesteps for training: {total_timesteps}")
        
        return self.model
    
    def train(self, total_timesteps=100000, save_freq=10000,
              early_stop_reward: float | None = None,
              lr_reduce_trigger: float | None = None,
              lr_reduction_factor: float = 0.5):
        """
        Train the DQN agent
        """
        if self.model is None:
            self.setup_training(total_timesteps)
        
        # Create callbacks
        callback = TrainingCallback(
            check_freq=save_freq,
            log_dir=self.log_dir,
            verbose=1,
            early_stop_reward=early_stop_reward,
            lr_reduce_trigger=lr_reduce_trigger,
            lr_reduction_factor=lr_reduction_factor,
            make_eval_env=lambda: self.create_environment(render=False),
            eval_episodes=10,
        )
        
        eval_callback = EvalCallback(
            self.eval_env,
            best_model_save_path=self.model_dir,
            log_path=self.log_dir,
            eval_freq=save_freq,
            deterministic=True,
            render=False,
            verbose=1
        )
        
        print(f"Starting training for {total_timesteps} timesteps...")
        
        # Train the model
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=[callback, eval_callback],
            progress_bar=True
        )
        
        # Save final model
        final_path = os.path.join(self.model_dir, "final_dqn_flappy_bird")
        self.model.save(final_path)
        print(f"Training completed! Model saved to {final_path}")
        
        return callback

    def save_model(self, save_path: str) -> None:
        """Save the current trained model to save_path."""
        if self.model is None:
            raise RuntimeError("No model to save. Train or load a model first.")
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.model.save(save_path)
        print(f"Model saved to {save_path}")
    
    def load_model(self, model_path, override_hyperparams=True):
        """Load a pre-trained model, optionally overriding hyperparameters for resume"""
        custom_objects = None
        if override_hyperparams and self.hyperparams:
            # Only include keys that SB3 can safely override on load
            allowed_keys = [
                'learning_rate', 'buffer_size', 'learning_starts', 'batch_size',
                'tau', 'gamma', 'train_freq', 'gradient_steps',
                'target_update_interval', 'exploration_fraction',
                'exploration_initial_eps', 'exploration_final_eps',
                'max_grad_norm', 'verbose'
            ]
            custom_objects = {k: self.hyperparams[k] for k in allowed_keys if k in self.hyperparams}
        
        self.model = DQN.load(model_path, custom_objects=custom_objects)
        print(f"Model loaded from {model_path}")
    
    def evaluate(self, num_episodes: int = 10, render: bool = False, seed: Optional[int] = None, greedy: bool = True, max_steps: Optional[int] = None):
        """Evaluate the trained model for a number of episodes.
        Args:
            num_episodes: number of episodes to run
            render: whether to render the environment
            seed: base seed for reproducibility (each episode uses seed+episode)
            greedy: if True, use deterministic (greedy) policy for prediction
            max_steps: optional per-episode step cap to prevent unbounded rollouts
        Returns:
            rewards (list[float]), scores (list[int])
        """
        env = self.create_environment(render=render)
        rewards = []
        scores = []
        for episode in range(num_episodes):
            if seed is not None:
                obs, _ = env.reset(seed=seed + episode)
            else:
                obs, _ = env.reset()
            done = False
            total_reward = 0.0
            score = 0
            steps = 0
            while not done:
                action, _ = self.model.predict(obs, deterministic=greedy)
                obs, reward, done, _, info = env.step(action)
                total_reward += reward
                steps += 1
                if done or (max_steps is not None and steps >= max_steps):
                    score = info.get('score', 0)
                    break
            rewards.append(total_reward)
            scores.append(score)
        env.close()
        return rewards, scores
    
    def play_game(self, num_games=1):
        """
        Play the game with the trained agent (with rendering)
        """
        if self.model is None:
            print("No model loaded! Please train or load a model first.")
            return
        
        for game in range(num_games):
            print(f"\nStarting Game {game + 1}...")
            env = self.create_environment(render=True)
            
            obs, _ = env.reset()
            done = False
            total_reward = 0
            steps = 0
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, _, info = env.step(action)
                total_reward += reward
                steps += 1
                
                env.render()
            
            print(f"Game {game + 1} finished!")
            print(f"Final Score: {info.get('score', 0)}")
            print(f"Total Reward: {total_reward:.2f}")
            print(f"Steps Survived: {steps}")
            
            env.close()

if __name__ == "__main__":
    # Example usage
    print("Flappy Bird DQN Agent")
    print("====================")
    
    # Create agent
    agent = FlappyBirdDQNAgent(
        learning_rate=1e-4,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=32,
        verbose=1
    )
    
    # Train the agent
    print("Starting training...")
    callback = agent.train(total_timesteps=50000, save_freq=5000)
    
    # Evaluate the agent
    print("\nEvaluating trained agent...")
    agent.evaluate(num_episodes=5, render=False)
    
    # Play a game with rendering
    print("\nPlaying game with trained agent...")
    agent.play_game(num_games=1)