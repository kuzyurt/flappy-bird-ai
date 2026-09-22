import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))


def test_state_shape():
    from flappy_bird_env import FlappyBirdEnv

    env = FlappyBirdEnv(render=False)
    state = env.reset()
    assert state.shape == (4,)
    env.close()


def test_step_runs():
    from flappy_bird_env import FlappyBirdEnv

    env = FlappyBirdEnv(render=False)
    env.reset()
    total = 0.0
    for _ in range(50):
        state, reward, done, info = env.step(0)
        total += reward
        if done:
            break
    assert state.shape == (4,)
    assert "score" in info
    env.close()


def test_pretrained_model_loads():
    from dqn_agent import FlappyBirdDQNAgent

    candidates = ["models/best_model.zip", "logs/best_model.zip"]
    path = next((p for p in candidates if os.path.exists(p)), None)
    assert path is not None, "expected a shipped pretrained model"
    agent = FlappyBirdDQNAgent()
    agent.load_model(path)
    rewards, scores = agent.evaluate(num_episodes=2, render=False)
    assert len(scores) == 2
