"""手写多头因果自注意力；优先调用 PyTorch 高效注意力内核。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        """把 D 维向量分成 H 个头，各个头分别学习关注哪些词。"""
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout_p = cfg.dropout
        self.use_sdpa = cfg.use_sdpa and hasattr(F, "scaled_dot_product_attention")
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.residual_dropout = nn.Dropout(cfg.dropout)
        # True 表示未来位置：第 t 个词只能看自己和前面的词。
        self.register_buffer("future_mask", torch.ones(cfg.max_seq_len, cfg.max_seq_len,
                                                      dtype=torch.bool).triu(1), persistent=False)

    def forward(self, x):
        """Q 是问题，K 是可匹配的标签，V 是匹配成功后要收集的信息。"""
        b, t, d = x.shape
        # (B,T,D) → (B,T,3D) → 三个 (B,H,T,D/H)。
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [a.reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2)
                   for a in (q, k, v)]
        if self.use_sdpa:
            # is_causal=True 防止训练时偷看答案；推理时 dropout 必须归零。
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout_p if self.training else 0.0)
        else:
            # (B,H,T,T)：每个查询与每个历史位置的相关性。
            scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(self.future_mask[:t, :t], float("-inf"))
            weights = F.softmax(scores.float(), dim=-1).to(q.dtype)
            y = self.attn_dropout(weights) @ v
        # (B,H,T,D/H) → (B,T,D)，把多个头重新拼起来。
        y = y.transpose(1, 2).contiguous().reshape(b, t, d)
        return self.residual_dropout(self.proj(y))


if __name__ == "__main__":
    cfg = ModelConfig()
    print("Attention 输出：", CausalSelfAttention(cfg)(torch.randn(1, 4, cfg.d_model)).shape)
