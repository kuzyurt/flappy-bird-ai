#!/usr/bin/env python3
"""Build demo.mp4 + preview.gif: browser demo clip + desktop gameplay clip."""
import functools
import os
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
TMP = os.path.join(ROOT, "evaluation_results", "demo_tmp")
os.makedirs(TMP, exist_ok=True)

WEB_CLIP = os.path.join(TMP, "web_clip.mp4")
GAME_CLIP = os.path.join(TMP, "game_clip.mp4")
DEMO_MP4 = os.path.join(ROOT, "demo.mp4")
PREVIEW_GIF = os.path.join(ROOT, "preview.gif")


def record_web_clip():
    from playwright.sync_api import sync_playwright

    web_dir = os.path.join(ROOT, "web_models")
    handler = functools.partial(SimpleHTTPRequestHandler, directory=web_dir)
    server = ThreadingHTTPServer(("127.0.0.1", 8123), handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
            context = browser.new_context(viewport={"width": 1280, "height": 800},
                                          record_video_dir=TMP, record_video_size={"width": 1280, "height": 800})
            page = context.new_page()
            page.goto("http://127.0.0.1:8123/game_demo.html")
            page.wait_for_timeout(2500)
            # start AI demo if button present
            for sel in ["#btnStart", "button:has-text('Start AI')", "button:has-text('Start')"]:
                try:
                    page.click(sel, timeout=1500)
                    break
                except Exception:
                    continue
            page.wait_for_timeout(9000)
            context.close()
            browser.close()
        # playwright saves video as .webm; find newest video file and convert
        vids = [os.path.join(TMP, f) for f in os.listdir(TMP) if f.endswith((".webm", ".mp4"))]
        vids.sort(key=os.path.getmtime)
        if not vids:
            print("web clip: no recording found, skipping")
            return False
        src = vids[-1]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", WEB_CLIP], check=True)
        return True
    finally:
        server.shutdown()


def record_game_clip(seconds=15, fps=30):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import numpy as np
    import pygame
    import imageio.v2 as imageio

    from dqn_agent import FlappyBirdDQNAgent

    model_path = os.path.join(ROOT, "models", "best_model.zip")
    agent = FlappyBirdDQNAgent()
    agent.load_model(model_path)
    env = agent.create_environment(render=False)
    # init pygame display (dummy) through the env's game
    env.reset()
    game = env.flappy_env.game
    frames = []
    obs, _ = env.reset()
    done = False
    total_frames = seconds * fps
    step_every = 2  # game runs at 60fps logic, capture at 30fps
    tick = 0
    while len(frames) < total_frames:
        action, _ = agent.model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(int(action))
        tick += 1
        # keep window responsive under dummy driver
        game.draw()
        if tick % step_every == 0:
            arr = pygame.surfarray.array3d(game.screen)  # (W, H, 3)
            frames.append(arr.swapaxes(0, 1).copy())  # -> (H, W, 3)
        if done:
            obs, _ = env.reset()
    env.close()
    imageio.mimsave(GAME_CLIP, frames, fps=fps, codec="libx264", quality=8)
    return True


def build_final():
    have_web = os.path.exists(WEB_CLIP)
    have_game = os.path.exists(GAME_CLIP)
    if have_web and have_game:
        # normalize both to 1280x720 then concat
        filt = ("[0:v]scale=1280:720:force_original_aspect_ratio=decrease,"
                "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1[v0];"
                "[1:v]scale=1280:720:force_original_aspect_ratio=decrease,"
                "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1[v1];"
                "[v0][v1]concat=n=2:v=1:a=0[v]")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                        "-i", WEB_CLIP, "-i", GAME_CLIP,
                        "-filter_complex", filt, "-map", "[v]",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", DEMO_MP4], check=True)
    elif have_game:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", GAME_CLIP,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", DEMO_MP4], check=True)
    else:
        raise RuntimeError("no clips recorded")
    # preview gif: first 6s of game clip, 400px wide
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                    "-t", "6", "-i", GAME_CLIP,
                    "-vf", "fps=12,scale=400:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
                    PREVIEW_GIF], check=True)
    print(f"wrote {DEMO_MP4} ({os.path.getsize(DEMO_MP4)//1024} KB)")
    print(f"wrote {PREVIEW_GIF} ({os.path.getsize(PREVIEW_GIF)//1024} KB)")


if __name__ == "__main__":
    print("recording browser demo ...")
    try:
        record_web_clip()
    except Exception as e:
        print(f"web clip failed (continuing with game only): {e}")
    print("recording desktop gameplay ...")
    record_game_clip()
    print("assembling demo.mp4 + preview.gif ...")
    build_final()
    print("done")
