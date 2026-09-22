# 🎯 Training Guide

> **Complete guide to training your own Flappy Bird AI agent**

## 📋 Table of Contents

- [Quick Start Training](#quick-start-training)
- [Training Configurations](#training-configurations)
- [Understanding the Process](#understanding-the-process)
- [Monitoring Progress](#monitoring-progress)
- [Optimizing Performance](#optimizing-performance)
- [Troubleshooting](#troubleshooting)

## 🚀 Quick Start Training

### Beginner Training (5 minutes)
```bash
# Quick training for testing
python scripts/train_agent.py --config quick

# Or use the example
python examples/training_example.py --config quick
```

### Standard Training (30 minutes)
```bash
# Balanced training for good performance
python scripts/train_agent.py --config standard

# With custom timesteps
python scripts/train_agent.py --timesteps 100000
```

### Expert Training (2+ hours)
```bash
# Intensive training for best results
python scripts/train_agent.py --config intensive
```

## ⚙️ Training Configurations

### Configuration Overview

| Config | Timesteps | Time | Expected Score | Use Case |
|--------|-----------|------|----------------|----------|
| **Quick** | 10K | 5 min | 1-5 | Testing, debugging |
| **Standard** | 100K | 30 min | 5-15 | Good performance |
| **Intensive** | 500K+ | 2+ hours | 15-30+ | Best results |

### Detailed Configuration Parameters

#### Quick Configuration
```python
{
    "total_timesteps": 10000,
    "learning_rate": 1e-3,
    "buffer_size": 10000,
    "batch_size": 32,
    "target_update_interval": 500,
    "learning_starts": 100
}
```
- **Purpose**: Fast testing and debugging
- **Expected Results**: Basic survival skills
- **Best For**: Verifying setup, quick experiments

#### Standard Configuration
```python
{
    "total_timesteps": 100000,
    "learning_rate": 3e-4,
    "buffer_size": 50000,
    "batch_size": 64,
    "target_update_interval": 1000,
    "learning_starts": 500
}
```
- **Purpose**: Balanced training time vs performance
- **Expected Results**: Consistent pipe navigation
- **Best For**: Most users, good baseline performance

#### Intensive Configuration
```python
{
    "total_timesteps": 500000,
    "learning_rate": 3e-5,
    "buffer_size": 200000,
    "batch_size": 64,
    "target_update_interval": 1500,
    "learning_starts": 500
}
```
- **Purpose**: Maximum performance
- **Expected Results**: Expert-level play
- **Best For**: Research, competitions, best possible results

## 🧠 Understanding the Process

### Learning Phases

#### Phase 1: Random Exploration (0-1K steps)
- **Behavior**: Completely random actions
- **Score**: Usually 0 (immediate crashes)
- **Learning**: Building experience buffer
- **Duration**: First few minutes

#### Phase 2: Basic Survival (1K-10K steps)
- **Behavior**: Learns to avoid immediate crashes
- **Score**: 0-3 pipes
- **Learning**: Basic action-consequence relationships
- **Duration**: 5-15 minutes

#### Phase 3: Pipe Navigation (10K-100K steps)
- **Behavior**: Develops timing for pipe gaps
- **Score**: 3-10 pipes consistently
- **Learning**: Spatial reasoning and timing
- **Duration**: 15-60 minutes

#### Phase 4: Expert Play (100K+ steps)
- **Behavior**: Consistent high scores
- **Score**: 10-30+ pipes regularly
- **Learning**: Advanced strategies and optimization
- **Duration**: 1+ hours

### Key Learning Concepts

#### Experience Replay
- **What**: Stores past experiences for learning
- **Why**: Breaks correlation between consecutive samples
- **Impact**: More stable and efficient learning

#### Target Network
- **What**: Separate network for calculating targets
- **Why**: Reduces moving target problem
- **Impact**: More stable training

#### Epsilon-Greedy Exploration
- **What**: Balance between exploration and exploitation
- **Why**: Ensures agent discovers new strategies
- **Impact**: Better long-term performance

## 📊 Monitoring Progress

### Real-time Monitoring

#### TensorBoard (Recommended)
```bash
# Start TensorBoard
tensorboard --logdir=training_sessions/

# Open browser to http://localhost:6006
```

**Key Metrics to Watch:**
- **Episode Reward**: Should generally increase
- **Episode Length**: Longer episodes = better survival
- **Loss**: Should decrease and stabilize
- **Q-Values**: Should increase as agent improves

#### Console Output
```
Episode 100: Score=2, Reward=15.3, Avg=1.2
Episode 200: Score=5, Reward=45.1, Avg=2.8
Episode 300: Score=8, Reward=78.2, Avg=4.1
```

### Training Session Structure
```
training_sessions/session_YYYYMMDD_HHMMSS/
├── models/
│   ├── best_model.zip        # Best performing model
│   ├── rl_model_50000.zip    # Checkpoint at 50K steps
│   └── final_model.zip       # Final model
├── logs/
│   ├── evaluations.npz       # Evaluation results
│   └── monitor.csv           # Episode statistics
├── plots/
│   └── training_progress.png # Progress visualization
├── tensorboard_logs/         # TensorBoard data
└── training_config.json      # Configuration used
```

## 🔧 Optimizing Performance

### Hardware Optimization

#### CPU Training
- **Pros**: Works on any system
- **Cons**: Slower training
- **Tips**: Use smaller batch sizes, reduce buffer size

#### GPU Training
- **Pros**: 2-5x faster training
- **Cons**: Requires NVIDIA GPU with CUDA
- **Setup**: Install PyTorch with CUDA support

```bash
# Check GPU availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### Hyperparameter Tuning

#### Learning Rate
- **Too High**: Unstable learning, oscillating performance
- **Too Low**: Very slow learning
- **Sweet Spot**: 1e-4 to 1e-3 for most cases

#### Buffer Size
- **Too Small**: Limited experience diversity
- **Too Large**: Memory issues, slower updates
- **Sweet Spot**: 50K-200K for most cases

#### Batch Size
- **Too Small**: Noisy gradients, unstable learning
- **Too Large**: Memory issues, slower convergence
- **Sweet Spot**: 32-128 for most cases

### Custom Training
```python
# Example custom training script
from src.dqn_agent import FlappyBirdDQNAgent

agent = FlappyBirdDQNAgent()

# Custom hyperparameters
custom_config = {
    "total_timesteps": 200000,
    "learning_rate": 5e-4,
    "buffer_size": 100000,
    "batch_size": 64,
    "target_update_interval": 1200,
    "learning_starts": 1000
}

agent.train(config=custom_config)
```

## 🐛 Troubleshooting

### Common Training Issues

#### 1. No Learning Progress
**Symptoms**: Score stays at 0, no improvement
**Causes**: 
- Learning rate too high/low
- Insufficient exploration
- Reward function issues

**Solutions**:
```bash
# Try different learning rate
python scripts/train_agent.py --learning-rate 1e-4

# Increase exploration
python scripts/train_agent.py --exploration-fraction 0.2
```

#### 2. Unstable Training
**Symptoms**: Performance oscillates wildly
**Causes**:
- Learning rate too high
- Batch size too small
- Target update too frequent

**Solutions**:
```bash
# Reduce learning rate
python scripts/train_agent.py --learning-rate 1e-5

# Increase target update interval
python scripts/train_agent.py --target-update 2000
```

#### 3. Memory Issues
**Symptoms**: Out of memory errors
**Causes**:
- Buffer size too large
- Batch size too large

**Solutions**:
```bash
# Reduce buffer size
python scripts/train_agent.py --buffer-size 25000

# Reduce batch size
python scripts/train_agent.py --batch-size 32
```

#### 4. Slow Training
**Symptoms**: Very slow progress
**Causes**:
- CPU-only training
- Large buffer/batch sizes
- Inefficient environment

**Solutions**:
- Use GPU if available
- Reduce buffer/batch sizes
- Use vectorized environments (advanced)

### Performance Expectations

#### Realistic Expectations
- **Quick (10K)**: Score 0-3, basic survival
- **Standard (100K)**: Score 5-15, consistent navigation
- **Intensive (500K+)**: Score 15-30+, expert play

#### Warning Signs
- **No improvement after 50K steps**: Check hyperparameters
- **Sudden performance drop**: Possible overfitting
- **Extremely high scores early**: Possible bug in reward function

## 📈 Advanced Training Techniques

### Curriculum Learning
Start with easier versions and gradually increase difficulty:
```python
# Phase 1: Slower pipes
env_config = {"pipe_speed": 2}

# Phase 2: Normal speed
env_config = {"pipe_speed": 3}

# Phase 3: Faster pipes
env_config = {"pipe_speed": 4}
```

### Transfer Learning
Use pre-trained models as starting points:
```python
# Load pre-trained model
agent.load_model("models/pretrained_model.zip")

# Continue training
agent.train(total_timesteps=50000)
```

### Ensemble Methods
Train multiple models and combine predictions:
```python
# Train multiple models with different seeds
for seed in [42, 123, 456]:
    agent = FlappyBirdDQNAgent(seed=seed)
    agent.train(total_timesteps=100000)
    agent.save_model(f"models/model_seed_{seed}.zip")
```

## 💡 Tips for Success

1. **Start Small**: Begin with quick training to verify setup
2. **Monitor Progress**: Use TensorBoard for real-time monitoring
3. **Be Patient**: Good performance takes time to develop
4. **Experiment**: Try different hyperparameters
5. **Save Frequently**: Use checkpoints to avoid losing progress
6. **Evaluate Regularly**: Test models during training
7. **Document Changes**: Keep track of what works

## 📞 Getting Help

If training isn't working as expected:

1. **Check this guide** for common solutions
2. **Review TensorBoard logs** for insights
3. **Compare with baseline configs** to identify issues
4. **Ask for help** on GitHub with:
   - Training configuration used
   - TensorBoard screenshots
   - Console output
   - System specifications

---

**Happy training! 🎯**