#!/usr/bin/env python3
"""Flappy Bird AI - one command to run everything.

Usage:
    python run.py              watch the trained AI play (desktop window)
    python run.py --play       play yourself with SPACE
    python run.py --web        open the browser demo (no install besides python)
    python run.py --eval       quick score check, no window
    python run.py --train-quick  10k-step smoke training
"""
import argparse
import functools
import os
import sys
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

MODEL_CANDIDATES = [
    os.path.join(ROOT, "models", "best_model.zip"),
    os.path.join(ROOT, "logs", "best_model.zip"),
]


def find_model():
    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def cmd_demo(args):
    from dqn_agent import FlappyBirdDQNAgent

    model_path = find_model()
    if not model_path:
        print("No pretrained model found. Run: python run.py --train-quick")
        sys.exit(1)
    print(f"Loading {os.path.relpath(model_path, ROOT)} ...")
    agent = FlappyBirdDQNAgent()
    agent.load_model(model_path)
    print("Watch the AI play. Close the window or press ESC to stop.")
    agent.play_game(num_games=args.games)


def cmd_play(_args):
    from flappy_bird import Game

    print("SPACE = flap, ESC = quit. Have fun.")
    Game().run()


def cmd_eval(args):
    from dqn_agent import FlappyBirdDQNAgent

    model_path = find_model()
    if not model_path:
        print("No pretrained model found.")
        sys.exit(1)
    agent = FlappyBirdDQNAgent()
    agent.load_model(model_path)
    rewards, scores = agent.evaluate(num_episodes=args.episodes, render=False)
    import numpy as np

    print(f"Episodes : {len(scores)}")
    print(f"Scores   : {scores}")
    print(f"Mean     : {np.mean(scores):.1f} +/- {np.std(scores):.1f}")
    print(f"Best     : {max(scores)}")


def cmd_web(args):
    web_dir = os.path.join(ROOT, "web_models")
    entry = os.path.join(web_dir, "game_demo.html")
    if not os.path.exists(entry):
        print("web_models/game_demo.html not found.")
        sys.exit(1)
    handler = functools.partial(SimpleHTTPRequestHandler, directory=web_dir)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/game_demo.html"
    print(f"Serving browser demo at {url}")
    print("Press Ctrl+C to stop.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


def cmd_train_quick(_args):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from train_agent import train_agent, TRAINING_CONFIGS

    config = TRAINING_CONFIGS["quick"].copy()
    print("Running a short 10k-step training run to verify the setup ...")
    agent, session_dir, _cb = train_agent("quick", config)
    if agent:
        print(f"Done. Check {session_dir}")


def main():
    parser = argparse.ArgumentParser(description="Flappy Bird AI - one command runner")
    parser.add_argument("--play", action="store_true", help="play yourself (SPACE)")
    parser.add_argument("--web", action="store_true", help="serve the browser demo")
    parser.add_argument("--eval", action="store_true", help="quick headless evaluation")
    parser.add_argument("--train-quick", action="store_true", help="short smoke training")
    parser.add_argument("--games", type=int, default=3, help="demo games to watch")
    parser.add_argument("--episodes", type=int, default=10, help="eval episodes")
    parser.add_argument("--port", type=int, default=8000, help="web server port")
    args = parser.parse_args()

    if args.web:
        return cmd_web(args)
    if args.play:
        return cmd_play(args)
    if args.eval:
        return cmd_eval(args)
    if args.train_quick:
        return cmd_train_quick(args)
    return cmd_demo(args)


if __name__ == "__main__":
    main()
