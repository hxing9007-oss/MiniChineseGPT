"""LayerNorm、GELU、前馈网络与 Pre-LN Transformer Block。"""
import math

import torch
from torch import nn

from attention import CausalSelfAttention
from config import ModelConfig


class LayerNorm(nn.Module):
    def __init__(self, width, eps):
        """同一个词的 D 个特征先标准化，再用可学习的缩放和偏移调整。"""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, x):
        """只沿最后一维求均值方差；FP32 统计减轻 FP16 数值误差。"""
        z = x.float()
        mean = z.mean(dim=-1, keepdim=True)
        variance = (z - mean).square().mean(dim=-1, keepdim=True)
        normalized = (z - mean) * torch.rsqrt(variance + self.eps)
        return (normalized * self.weight.float() + self.bias.float()).to(x.dtype)


class GELU(nn.Module):
    def forward(self, x):
        """平滑地保留较大的正信号；这里直接写出 GELU 的常用近似公式。"""
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) *
                                         (x + 0.044715 * x.pow(3))))


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        """每个位置独立做 D → D_FF → D 的非线性变换。"""
        super().__init__()
        self.up = nn.Linear(cfg.d_model, cfg.d_ff)
        self.activation = GELU()
        self.down = nn.Linear(cfg.d_ff, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        """(B,T,D) → (B,T,D_FF) → (B,T,D)，不混合不同词的位置。"""
        return self.dropout(self.down(self.activation(self.up(x))))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        """先注意力交换上下文信息，再由前馈网络加工每个词的特征。"""
        super().__init__()
        self.norm1 = LayerNorm(cfg.d_model, cfg.layernorm_eps)
        self.attention = CausalSelfAttention(cfg)
        self.norm2 = LayerNorm(cfg.d_model, cfg.layernorm_eps)
        self.ffn = FeedForward(cfg)

    def forward(self, x):
        """残差 x + 新信息保留原有特征，也让梯度更容易传回前面的层。"""
        x = x + self.attention(self.norm1(x))
        return x + self.ffn(self.norm2(x))


if __name__ == "__main__":
    cfg = ModelConfig()
    print("Block 输出：", TransformerBlock(cfg)(torch.randn(1, 4, cfg.d_model)).shape)
