"""完全随机初始化的 Decoder-only GPT，不使用任何预训练模型。"""
import torch
from torch import nn
from torch.nn import functional as F

from config import IGNORE_INDEX, ModelConfig
from embedding import GPTEmbedding
from transformer import LayerNorm, TransformerBlock


class MiniChineseGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        """Embedding → 多层 Transformer → 词表打分，不使用现成 GPT 模型。"""
        super().__init__()
        self.cfg = cfg
        self.embedding = GPTEmbedding(cfg)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = LayerNorm(cfg.d_model, cfg.layernorm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._initialize)
        if cfg.tie_embeddings:
            # 输入查表和输出打分共用同一块参数，节省显存及参数量。
            self.lm_head.weight = self.embedding.token.weight

    def _initialize(self, module):
        """从零初始化权重；所有知识都必须通过之后的训练获得。"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids, targets=None):
        """输入 (B,T)，输出 logits (B,T,V) 及可选的下一词交叉熵 Loss。

        logits 是每个词的原始分数；不是概率。targets 必须是输入向右错开
        一个位置的真实 ID，例如输入 [今天,天气]，目标 [天气,很好]。
        SFT 在构造标签时把问题和补齐位置设为 IGNORE_INDEX，仍保留问题作为上下文。
        """
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets 维度必须与 input_ids 相同")
            # (B,T,V) → (B*T,V)，要求正确下一个词的分数尽可能大。
            loss = F.cross_entropy(logits.float().reshape(-1, self.cfg.vocab_size),
                                   targets.reshape(-1), ignore_index=IGNORE_INDEX)
        return logits, loss

    def parameter_count(self):
        """parameters() 会去重，绑定的词嵌入不会被重复计算。"""
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    model = MiniChineseGPT(ModelConfig())
    with torch.no_grad():
        logits, _ = model(torch.zeros(1, 8, dtype=torch.long))
    print(f"默认参数量：{model.parameter_count():,}；logits：{tuple(logits.shape)}")
