"""
Flappy Bird Environment for Reinforcement Learning

This module provides a wrapper around the Flappy Bird game to create
an environment suitable for training reinforcement learning agents.
"""

import numpy as np
import pygame
try:
    from flappy_bird import Game, SCREEN_WIDTH, SCREEN_HEIGHT
except ImportError:  # support `python -m` / package imports
    from src.flappy_bird import Game, SCREEN_WIDTH, SCREEN_HEIGHT

class FlappyBirdEnv:
    """
    Flappy Bird Environment for RL training
    
    This class wraps the Flappy Bird game to provide a standard RL interface
    with state representation, action space, and reward calculation.
    """
    
    def __init__(self, render=False, reward_mode: str = "sparse"):
        """
        Initialize the Flappy Bird environment
        
        Args:
            render (bool): Whether to render the game visually
        """
        self.render_mode = render
        self.reward_mode = reward_mode  # 'sparse' (default) or 'shaped'
        self.game = None
        # Tracking variables for reward shaping
        self._last_score = 0
        # Approximate game frames per second used by the game loop
        self._fps = 60.0
        # Track user quit requests from the window so we can end the episode gracefully
        self._quit_requested = False
        self.reset()
    
    def reset(self):
        """
        Reset the environment to initial state
        
        Returns:
            np.array: Initial state representation
        """
        if self.game:
            self.game.reset_game()
        else:
            self.game = Game()
        
        # Reset reward shaping trackers
        self._last_score = 0
        # Reset quit request
        self._quit_requested = False
        
        return self.get_state()
    
    def step(self, action):
        """
        Execute one step in the environment
        
        Args:
            action (int): 0 for no action, 1 for jump
            
        Returns:
            tuple: (next_state, reward, done, info)
        """
        # Execute action
        if action == 1:
            self.game.bird.jump()
        
        # Update game state
        self.game.update_game()
        
        # If user requested to close the window, mark game as over gracefully
        if self._quit_requested:
            self.game.game_over = True
        
        # Get new state
        next_state = self.get_state()
        
        # Calculate reward
        reward = self.calculate_reward()
        
        # Check if episode is done
        done = self.game.game_over
        
        # Additional info
        info = {
            'score': self.game.score,
            'bird_y': self.game.bird.y,
            'bird_velocity': self.game.bird.velocity
        }
        # Propagate quit info
        if self._quit_requested:
            info['quit'] = True
        
        return next_state, reward, done, info
    
    def get_state(self):
        """
        Get current state representation for RL agent
        
        Returns:
            np.array: State vector containing relevant game information
        """
        if not self.game:
            return np.zeros(4)  # Default state
        
        bird = self.game.bird
        
        # Find the next pipe
        next_pipe = None
        for pipe in self.game.pipes:
            if pipe.x + pipe.width > bird.x:
                next_pipe = pipe
                break
        
        if next_pipe is None:
            # No pipes ahead, use default values
            horizontal_distance = SCREEN_WIDTH
            vertical_distance = 0
            gap_y = SCREEN_HEIGHT // 2
        else:
            horizontal_distance = next_pipe.x - bird.x
            # Use actual gap center: top pipe height + half of gap size
            try:
                gap_center = next_pipe.height + (next_pipe.gap_size / 2.0)
            except AttributeError:
                # Fallback if attribute not present for any reason
                gap_center = next_pipe.height + 75  # assume default ~150 gap
            gap_y = gap_center
            vertical_distance = bird.y - gap_y
        
        # Normalize state values
        state = np.array([
            bird.y / SCREEN_HEIGHT,                    # Bird Y position (0-1)
            bird.velocity / 10.0,                      # Bird velocity (-1 to 1 approx)
            horizontal_distance / SCREEN_WIDTH,        # Distance to next pipe (0-1)
            vertical_distance / SCREEN_HEIGHT          # Vertical distance to gap (-1 to 1)
        ])
        
        return state
    
    def calculate_reward(self):
        """
        Calculate reward for current state
        
        Returns:
            float: Reward value
        """
        if not self.game:
            return 0.0
        
        # Sparse reward scheme (default): +1 per pipe, -1 on death, 0 otherwise
        if getattr(self, 'reward_mode', 'sparse') == 'sparse':
            reward = 0.0
            if self.game.score > self._last_score:
                reward += 1.0
            self._last_score = self.game.score
            if self.game.game_over:
                reward -= 1.0
            return reward
        
        # Shaped reward scheme (legacy): small survival reward, +10 per pipe, -10 on death
        reward = 0.0
        
        # +0.1 reward per second alive (approximate 60 frames per second)
        reward += 0.1 / self._fps
        
        # +10 for each pipe passed (score increment)
        if self.game.score > self._last_score:
            reward += 10.0
        self._last_score = self.game.score
        
        # -10 on game over
        if self.game.game_over:
            reward -= 10.0
        
        return reward
    
    def render(self):
        """
        Render the game (if render mode is enabled)
        """
        if self.render_mode and self.game:
            # Pump and handle pygame events to keep window responsive
            cont = self.game.handle_events()
            if not cont:
                # Mark quit request; step() will end the episode gracefully
                self._quit_requested = True
            self.game.draw()
    
    def close(self):
        """
        Close the environment and clean up resources
        """
        if self.game:
            # Properly quit pygame to release the window and resources
            try:
                pygame.quit()
            except Exception:
                pass

# Example usage and testing
if __name__ == "__main__":
    # Test the environment
    env = FlappyBirdEnv(render=True)
    
    print("Testing Flappy Bird Environment...")
    print("State shape:", env.get_state().shape)
    
    # Run a few random steps
    for i in range(10):
        action = np.random.choice([0, 1])  # Random action
        state, reward, done, info = env.step(action)
        print(f"Step {i}: Action={action}, Reward={reward:.2f}, Done={done}, Score={info['score']}")
        
        if done:
            print("Episode finished!")
            env.reset()
            break
    
    env.close()
    print("Environment test completed!")