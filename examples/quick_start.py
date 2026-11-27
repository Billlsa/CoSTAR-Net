"""Minimal shape check for CoSTAR-Net."""

import torch

from costar_net import build_costar_net


def main() -> None:
    model = build_costar_net(in_channels=16, num_classes=4)
    model.eval()

    sample = torch.randn(1, 16, 128, 128)
    with torch.inference_mode():
        output = model(sample)

    for name, tensor in output.items():
        print(f"{name}: {tuple(tensor.shape)}")


if __name__ == "__main__":
    main()

