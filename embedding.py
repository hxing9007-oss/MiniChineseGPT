"""Token ID → 词向量；再加上词在句子里的位置向量。"""
import torch
from torch import nn

from config import ModelConfig


class GPTEmbedding(nn.Module):
    def __init__(self, cfg: ModelConfig):
        """每个 ID 对应一行可训练的向量，初始向量是随机的。"""
        super().__init__()
        self.token = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.max_seq_len = cfg.max_seq_len

    def forward(self, token_ids):
        """(B,T) 的整数 ID 查表后得到 (B,T,D)，位置向量广播到每个样本。"""
        if token_ids.ndim != 2 or not 1 <= token_ids.shape[1] <= self.max_seq_len:
            raise ValueError(f"输入必须为 (batch, 1..{self.max_seq_len})")
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        return self.dropout(self.token(token_ids) + self.position(positions))


if __name__ == "__main__":
    cfg = ModelConfig()
    print("Embedding 输出：", GPTEmbedding(cfg)(torch.zeros(1, 4, dtype=torch.long)).shape)
