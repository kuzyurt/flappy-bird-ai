"""
Export a Stable-Baselines3 DQN model to ONNX for in-browser inference.

Usage:
    python scripts/export_to_onnx.py <sb3_model_path> <onnx_output_path>

Example:
    python scripts/export_to_onnx.py models/best_model.zip web_models/flappy_bird_dqn.onnx

This script wraps the SB3 DQN policy so the exported ONNX takes an
observation vector of shape [batch, 4] and returns Q-values of shape [batch, 2].
"""

import argparse
import os

import torch
from stable_baselines3 import DQN

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))


class QNetworkWrapper(torch.nn.Module):
    """Small wrapper around SB3's DQN policy to export a clean ONNX graph."""

    def __init__(self, policy: torch.nn.Module):
        super().__init__()
        self.policy = policy
        self.q_net = policy.q_net
        # Some SB3 policies may not define a features_extractor (None)
        self.features_extractor = getattr(policy, "features_extractor", None)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dtype != torch.float32:
            obs = obs.float()
        if self.features_extractor is not None:
            # Use policy API if extractor exists
            features = self.policy.extract_features(obs, self.features_extractor)
        else:
            # No extractor: observations are already flat features
            features = obs
        q_values = self.q_net(features)
        return q_values


def export_to_onnx(sb3_model_path: str, onnx_output_path: str) -> None:
    # Load SB3 DQN model on CPU
    model = DQN.load(sb3_model_path, device="cpu")
    policy = model.policy
    policy.eval()

    wrapper = QNetworkWrapper(policy).eval()

    # Observation shape: 4 features as defined in FlappyBirdEnv.get_state()
    dummy_obs = torch.zeros(1, 4, dtype=torch.float32)

    os.makedirs(os.path.dirname(onnx_output_path), exist_ok=True)

    torch.onnx.export(
        wrapper,
        dummy_obs,
        onnx_output_path,
        input_names=["obs"],
        output_names=["q_values"],
        dynamic_axes={
            "obs": {0: "batch"},
            "q_values": {0: "batch"},
        },
        opset_version=12,
    )
    print(f"Exported ONNX model to: {onnx_output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sb3_model_path", type=str, help="Path to SB3 DQN .zip model file")
    parser.add_argument(
        "onnx_output_path", type=str, help="Path to save ONNX model (e.g., web_models/flappy_bird_dqn.onnx)"
    )
    args = parser.parse_args()

    export_to_onnx(args.sb3_model_path, args.onnx_output_path)