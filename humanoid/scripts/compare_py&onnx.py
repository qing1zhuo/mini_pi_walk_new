"""Compare TorchScript and ONNX policies exported by the PPO trainer."""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


def compare_pt_and_onnx_models(pt_model_path, onnx_model_path):
    model = torch.jit.load(str(pt_model_path), map_location="cpu").eval()
    session = ort.InferenceSession(str(onnx_model_path), providers=["CPUExecutionProvider"])
    observation = session.get_inputs()[0]
    inputs = torch.randn(1, observation.shape[-1], generator=torch.Generator().manual_seed(5))
    with torch.inference_mode():
        expected = model(inputs).numpy()
    actual = session.run(None, {observation.name: inputs.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5, equal_nan=False)
    print(f"Maximum absolute difference: {np.max(np.abs(actual - expected)):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    compare_pt_and_onnx_models(directory / "policy_torch.pt", directory / "policy_onnx.onnx")
