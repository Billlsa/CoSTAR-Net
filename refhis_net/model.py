"""Core PyTorch architecture for ReFHiS-Net."""

from __future__ import annotations

import math
from typing import Dict, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvNormAct(nn.Sequential):
    """Convolution followed by group normalization and GELU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
    ) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(x + self.block(x))


class DownBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            ConvNormAct(in_channels, out_channels, stride=2),
            ResidualBlock(out_channels),
        )


class ContextEncoder(nn.Module):
    """Convolutional pyramid for local spectral-spatial context."""

    def __init__(self, in_channels: int, widths: Sequence[int]) -> None:
        super().__init__()
        self.stem = ConvNormAct(in_channels, widths[0])
        self.stages = nn.ModuleList(
            [DownBlock(widths[i], widths[i + 1]) for i in range(len(widths) - 1)]
        )

    def forward(self, x: Tensor) -> list[Tensor]:
        features = [self.stem(x)]
        for stage in self.stages:
            features.append(stage(features[-1]))
        return features


class TransformerBlock(nn.Module):
    def __init__(self, channels: int, heads: int, expansion: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            channels, heads, dropout=0.0, batch_first=True
        )
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, expansion * channels),
            nn.GELU(),
            nn.Linear(expansion * channels, channels),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        normalized = self.norm1(tokens)
        attended, _ = self.attention(
            normalized, normalized, normalized, need_weights=False
        )
        tokens = tokens + attended
        return tokens + self.mlp(self.norm2(tokens))


class StructuralEncoder(nn.Module):
    """Feature pyramid with Transformer refinement at the coarsest scale."""

    def __init__(
        self,
        in_channels: int,
        widths: Sequence[int],
        depth: int,
        heads: int,
    ) -> None:
        super().__init__()
        self.stem = ConvNormAct(in_channels, widths[0])
        self.stages = nn.ModuleList(
            [DownBlock(widths[i], widths[i + 1]) for i in range(len(widths) - 1)]
        )
        self.position = nn.Conv2d(
            widths[-1], widths[-1], 3, padding=1, groups=widths[-1]
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(widths[-1], heads) for _ in range(depth)]
        )

    def forward(self, x: Tensor) -> list[Tensor]:
        features = [self.stem(x)]
        for stage in self.stages:
            features.append(stage(features[-1]))

        top = features[-1]
        positioned = top + self.position(top)
        batch, channels, height, width = positioned.shape
        tokens = positioned.flatten(2).transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens)
        features[-1] = tokens.transpose(1, 2).reshape(
            batch, channels, height, width
        )
        return features


class FeatureTokenizer(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.position = nn.Conv2d(
            embed_dim, embed_dim, 3, padding=1, groups=embed_dim
        )

    def forward(self, x: Tensor) -> tuple[Tensor, tuple[int, int]]:
        x = self.projection(x)
        x = x + self.position(x)
        height, width = x.shape[-2:]
        return x.flatten(2).transpose(1, 2), (height, width)


class TopKSparseCrossAttention(nn.Module):
    """Cross-attention retaining the strongest keys for each query."""

    def __init__(self, channels: int, heads: int, top_k: int) -> None:
        super().__init__()
        if channels % heads != 0:
            raise ValueError("channels must be divisible by heads")
        if top_k < 1:
            raise ValueError("top_k must be positive")

        self.heads = heads
        self.top_k = top_k
        self.head_dim = channels // heads
        self.query = nn.Linear(channels, channels, bias=False)
        self.key = nn.Linear(channels, channels, bias=False)
        self.value = nn.Linear(channels, channels, bias=False)
        self.output = nn.Linear(channels, channels, bias=False)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, length, channels = x.shape
        return x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, queries: Tensor, context: Tensor) -> Tensor:
        query = self._split_heads(self.query(queries))
        key = self._split_heads(self.key(context))
        value = self._split_heads(self.value(context))

        scores = torch.matmul(query, key.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        retained = min(self.top_k, scores.shape[-1])
        if retained < scores.shape[-1]:
            values, indices = torch.topk(scores, retained, dim=-1)
            sparse_scores = torch.full_like(scores, float("-inf"))
            sparse_scores.scatter_(-1, indices, values)
            scores = sparse_scores

        attention = scores.softmax(dim=-1)
        output = torch.matmul(attention, value)
        output = output.transpose(1, 2).contiguous()
        output = output.reshape(queries.shape[0], queries.shape[1], -1)
        return self.output(output)


class SCIAM(nn.Module):
    """Sparse Cross-Attention Integration Module."""

    def __init__(
        self,
        context_channels: int,
        structure_channels: int,
        embed_dim: int,
        heads: int,
        top_k: int,
        patch_size: int,
    ) -> None:
        super().__init__()
        self.context_tokens = FeatureTokenizer(
            context_channels, embed_dim, patch_size
        )
        self.structure_tokens = FeatureTokenizer(
            structure_channels, embed_dim, patch_size
        )
        self.structure_queries = TopKSparseCrossAttention(embed_dim, heads, top_k)
        self.context_queries = TopKSparseCrossAttention(embed_dim, heads, top_k)
        self.context_projection = nn.Linear(embed_dim, embed_dim)
        self.structure_projection = nn.Linear(embed_dim, embed_dim)
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * embed_dim, embed_dim, 1, bias=False),
            nn.GroupNorm(_group_count(embed_dim), embed_dim),
            nn.GELU(),
        )

    @staticmethod
    def _fold(tokens: Tensor, size: tuple[int, int]) -> Tensor:
        batch, _, channels = tokens.shape
        return tokens.transpose(1, 2).reshape(batch, channels, *size)

    def forward(self, context: Tensor, structure: Tensor) -> Tensor:
        context_tokens, context_size = self.context_tokens(context)
        structure_tokens, structure_size = self.structure_tokens(structure)

        refined_structure = self.structure_queries(
            structure_tokens, context_tokens
        )
        refined_context = self.context_queries(context_tokens, structure_tokens)

        context_map = self._fold(
            self.context_projection(refined_context), context_size
        )
        structure_map = self._fold(
            self.structure_projection(refined_structure), structure_size
        )
        if structure_size != context_size:
            structure_map = F.interpolate(
                structure_map,
                size=context_size,
                mode="bilinear",
                align_corners=False,
            )
        return self.fusion(torch.cat([context_map, structure_map], dim=1))


class PixelDecoder(nn.Module):
    def __init__(
        self, widths: Sequence[int], decoder_channels: int, num_classes: int
    ) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(
            [ConvNormAct(channels, decoder_channels, kernel_size=1) for channels in widths]
        )
        self.classifier = nn.Conv2d(decoder_channels, num_classes, 1)

    def forward(
        self, features: Sequence[Tensor], interaction: Tensor
    ) -> tuple[Tensor, Tensor]:
        decoded = self.lateral[-1](features[-1])
        for index in range(len(features) - 2, -1, -1):
            decoded = F.interpolate(
                decoded,
                size=features[index].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            decoded = decoded + self.lateral[index](features[index])

        interaction = F.interpolate(
            interaction,
            size=decoded.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        decoded = decoded + interaction
        return self.classifier(decoded), decoded


class ForegroundBackgroundHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvNormAct(in_channels, hidden_channels),
            ResidualBlock(hidden_channels),
            ConvNormAct(hidden_channels, hidden_channels),
        )
        self.classifier = nn.Conv2d(hidden_channels, 2, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.features(x))


def fuse_foreground_probabilities(
    class_logits: Tensor,
    foreground_logits: Tensor,
    background_index: int,
) -> Tensor:
    """Fuse multiclass and foreground-background probabilities."""
    class_probability = class_logits.softmax(dim=1)
    binary_probability = foreground_logits.softmax(dim=1)
    background_probability = binary_probability[:, :1]
    foreground_probability = binary_probability[:, 1:]

    fused = class_probability * foreground_probability
    fused = fused.clone()
    fused[:, background_index : background_index + 1] = background_probability
    fused = fused / fused.sum(dim=1, keepdim=True).clamp_min(1e-7)
    return fused.clamp_min(1e-7).log()


class ReFHiSNet(nn.Module):
    """Reliability-aware foreground-gated dual-encoder segmentation model."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        background_index: int | None = None,
        widths: Sequence[int] = (32, 64, 128, 256),
        decoder_channels: int = 128,
        transformer_depth: int = 2,
        attention_heads: int = 4,
        top_k: int = 32,
        interaction_patch: int = 1,
    ) -> None:
        super().__init__()
        if len(widths) != 4:
            raise ValueError("widths must contain four pyramid stages")
        if background_index is None:
            background_index = num_classes - 1
        if not 0 <= background_index < num_classes:
            raise ValueError("background_index is outside the class range")

        self.background_index = background_index
        self.input_projection = ConvNormAct(
            in_channels, widths[0], kernel_size=1
        )
        self.context_encoder = ContextEncoder(widths[0], widths)
        self.structural_encoder = StructuralEncoder(
            widths[0], widths, transformer_depth, attention_heads
        )
        self.sciam = SCIAM(
            widths[-1],
            widths[-1],
            decoder_channels,
            attention_heads,
            top_k,
            interaction_patch,
        )
        self.decoder = PixelDecoder(widths, decoder_channels, num_classes)
        self.foreground_head = ForegroundBackgroundHead(
            widths[0], widths[0]
        )

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        projected = self.input_projection(x)
        foreground_logits = self.foreground_head(projected)
        context_features = self.context_encoder(projected)
        structure_features = self.structural_encoder(projected)
        interaction = self.sciam(
            context_features[-1], structure_features[-1]
        )
        class_logits, decoder_features = self.decoder(
            context_features, interaction
        )
        log_probabilities = fuse_foreground_probabilities(
            class_logits, foreground_logits, self.background_index
        )
        return {
            "class_logits": class_logits,
            "foreground_logits": foreground_logits,
            "log_probs": log_probabilities,
            "features": decoder_features,
        }


def build_refhis_net(
    in_channels: int,
    num_classes: int,
    background_index: int | None = None,
) -> ReFHiSNet:
    """Build the standard repository configuration."""
    return ReFHiSNet(
        in_channels=in_channels,
        num_classes=num_classes,
        background_index=background_index,
    )

