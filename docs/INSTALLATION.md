# 🛠️ Installation Guide

> **Complete setup instructions for the Flappy Bird AI Agent**

## 📋 Prerequisites

### System Requirements
- **Python**: 3.8 or higher
- **Operating System**: Windows, macOS, or Linux
- **RAM**: Minimum 4GB (8GB recommended)
- **Storage**: 500MB free space

### Hardware Recommendations
- **CPU**: Multi-core processor for faster training
- **GPU**: NVIDIA GPU with CUDA support (optional, for accelerated training)
- **Display**: For watching live demos

## 🚀 Quick Installation

### Option 1: Clone Repository
```bash
# Clone the repository
git clone https://github.com/your-username/flappy-bird-ai.git
cd flappy-bird-ai

# Create virtual environment (recommended)
python -m venv flappy_env

# Activate virtual environment
# On Windows:
flappy_env\Scripts\activate
# On macOS/Linux:
source flappy_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Download ZIP
1. Download the project ZIP file from GitHub
2. Extract to your desired location
3. Open terminal/command prompt in the project folder
4. Follow the virtual environment and dependency installation steps above

## 📦 Dependencies

### Core Dependencies
```
stable-baselines3>=2.0.0    # Reinforcement learning framework
gymnasium>=0.28.0           # Environment interface
pygame>=2.1.0               # Game engine
numpy>=1.21.0               # Numerical computing
matplotlib>=3.5.0           # Plotting and visualization
```

### Optional Dependencies
```
tensorboard>=2.10.0         # Training visualization
jupyter>=1.0.0              # Notebook support (for analysis)
pytest>=7.0.0               # Testing framework
```

## 🔧 Detailed Setup

### Step 1: Python Installation
If you don't have Python installed:

**Windows:**
1. Download Python from [python.org](https://python.org)
2. Run installer and check "Add Python to PATH"
3. Verify: `python --version`

**macOS:**
```bash
# Using Homebrew (recommended)
brew install python

# Or download from python.org
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv
```

### Step 2: Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv flappy_env

# Activate it
# Windows:
flappy_env\Scripts\activate
# macOS/Linux:
source flappy_env/bin/activate

# Verify activation (should show virtual env name)
which python  # macOS/Linux
where python   # Windows
```

### Step 3: Install Dependencies
```bash
# Upgrade pip first
pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt

# Verify installation
python -c "import stable_baselines3; print('✅ SB3 installed')"
python -c "import pygame; print('✅ Pygame installed')"
```

## 🧪 Verify Installation

### Quick Test
```bash
# Test the environment
python -c "
import sys
sys.path.append('src')
from flappy_bird_env import FlappyBirdEnv
env = FlappyBirdEnv()
print('✅ Environment created successfully')
"

# Test a quick training run
python examples/quick_start.py
```

### Run Pre-trained Model
```bash
# If you have a pre-trained model
python scripts/evaluate_agent.py logs/best_model.zip --quick
```

## 🐛 Troubleshooting

### Common Issues

#### 1. Import Errors
```bash
# Error: ModuleNotFoundError: No module named 'stable_baselines3'
# Solution: Make sure virtual environment is activated and dependencies installed
pip install -r requirements.txt
```

#### 2. Pygame Issues
```bash
# Error: pygame.error: No available video device
# Solution: For headless systems, set SDL_VIDEODRIVER
export SDL_VIDEODRIVER=dummy  # Linux/macOS
set SDL_VIDEODRIVER=dummy     # Windows
```

#### 3. CUDA/GPU Issues
```bash
# Check if CUDA is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# If CUDA not available, training will use CPU (slower but works)
```

#### 4. Permission Errors
```bash
# On Linux/macOS, you might need:
chmod +x scripts/*.py
chmod +x examples/*.py
```

### Platform-Specific Issues

#### Windows
- **Path Issues**: Use forward slashes or raw strings in Python
- **Long Path Names**: Enable long path support in Windows settings
- **Antivirus**: Whitelist the project folder if needed

#### macOS
- **Homebrew**: Install Homebrew first for easier package management
- **Xcode Tools**: `xcode-select --install` if compilation errors occur

#### Linux
- **Display**: Install `xvfb` for headless systems: `sudo apt install xvfb`
- **Audio**: Install `pulseaudio` if audio issues: `sudo apt install pulseaudio`

## 🔄 Updating

### Update Dependencies
```bash
# Activate virtual environment first
pip install --upgrade -r requirements.txt
```

### Update Project
```bash
# If using git
git pull origin main

# If downloaded ZIP, download new version and replace files
```

## 🧹 Uninstallation

### Remove Virtual Environment
```bash
# Deactivate first
deactivate

# Remove virtual environment folder
rm -rf flappy_env  # Linux/macOS
rmdir /s flappy_env  # Windows
```

### Remove Project
```bash
# Simply delete the project folder
rm -rf flappy-bird-ai  # Linux/macOS
rmdir /s flappy-bird-ai  # Windows
```

## 💡 Tips for Success

1. **Always use virtual environments** to avoid dependency conflicts
2. **Keep dependencies updated** for latest features and bug fixes
3. **Check system requirements** before installation
4. **Test installation** with the quick start example
5. **Read error messages carefully** - they usually contain the solution

## 📞 Getting Help

If you encounter issues:

1. **Check this guide** for common solutions
2. **Search existing issues** on GitHub
3. **Create a new issue** with:
   - Your operating system
   - Python version (`python --version`)
   - Error message (full traceback)
   - Steps to reproduce

## ✅ Installation Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment created and activated
- [ ] Dependencies installed successfully
- [ ] Quick test passed
- [ ] Example script runs without errors
- [ ] Ready to train and evaluate models!

---

**Happy coding! 🚀**