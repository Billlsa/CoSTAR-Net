# ReFHiS-Net

ReFHiS-Net is a reliability-aware foreground-gated segmentation network for
medical hyperspectral images. The architecture combines a convolutional context
encoder, a structural Transformer encoder, sparse cross-attention integration,
and an explicit foreground-background pathway.

![ReFHiS-Net architecture](assets/model_architecture.jpg)

## Core components

- Dual encoders for local texture and long-range tissue structure
- Sparse Cross-Attention Integration Module (SCIAM)
- Multi-scale pixel decoder
- Foreground-background head with probability-level fusion
- Configurable spectral channels and output classes

## Environment

```bash
python -m pip install -r requirements.txt
```

## Quick start

```python
import torch

from refhis_net import build_refhis_net

model = build_refhis_net(in_channels=16, num_classes=4)
sample = torch.randn(1, 16, 128, 128)

with torch.inference_mode():
    output = model(sample)

print(output["log_probs"].shape)
```

The input tensor follows the shape `(batch, spectral_channels, height, width)`.
The model returns class logits, foreground-background logits, fused log
probabilities, and decoder features.

Run the included shape check from the repository root:

```bash
python -m examples.quick_start
```

## Project structure

```text
ReFHiS-Net/
|-- assets/
|   `-- model_architecture.jpg
|-- refhis_net/
|   |-- __init__.py
|   `-- model.py
|-- examples/
|   |-- __init__.py
|   `-- quick_start.py
|-- LICENSE
|-- README.md
`-- requirements.txt
```

## License

This repository is available under the ReFHiS-Net Research Use License. See
[LICENSE](LICENSE) for the applicable terms.

## Contact

For technical questions and permission requests, contact `sdutg2024@163.com`.

