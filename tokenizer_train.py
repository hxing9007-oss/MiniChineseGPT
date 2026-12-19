"""使用 tokenizers 从零学习 Byte-level BPE，仅使用训练划分。"""
import json

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

import config as C
from prepare_data import ensure_clean_split, sha256_file


def load_tokenizer(check_training_data=False, path=None):
    """只读取本项目训练生成的词表，并检查特殊 token 及可选语料指纹。"""
    from pathlib import Path
    path = Path(path or C.TOKENIZER_PATH)
    if not path.exists():
        raise FileNotFoundError("请先运行 tokenizer_train.py，从零训练词表")
    tokenizer = Tokenizer.from_file(str(path))
    if any(tokenizer.token_to_id(word) is None for word in C.SPECIAL_TOKENS):
        raise ValueError("Tokenizer 缺少必要的特殊 Token")
    if check_training_data:
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if meta["train_sha256"] != sha256_file(C.CLEAN_DIR / "train.txt"):
            raise ValueError("训练语料改变，请重新运行 tokenizer_train.py")
    return tokenizer


def train_tokenizer():
    """BPE 从字节开始学习常见组合；所有汉字均可回退到 UTF-8 字节编码。"""
    split = ensure_clean_split()
    tokenizer = Tokenizer(models.BPE(unk_token=C.UNK_TOKEN))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=C.VOCAB_SIZE,
                                  min_frequency=C.TOKENIZER_MIN_FREQUENCY,
                                  special_tokens=list(C.SPECIAL_TOKENS),
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=True)
    # 只传训练集；验证集不得参与词表学习。
    tokenizer.train([str(C.CLEAN_DIR / "train.txt")], trainer)
    C.TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(C.TOKENIZER_PATH))
    actual = tokenizer.get_vocab_size()
    meta = {"train_sha256": split["train_sha256"], "vocab_size": actual,
            "target_vocab_size": C.VOCAB_SIZE, "tokenizer_sha256": sha256_file(C.TOKENIZER_PATH)}
    C.TOKENIZER_PATH.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"目标词表 {C.VOCAB_SIZE}，实际词表 {actual}。模型训练将自动使用实际大小。")
    if actual < C.VOCAB_SIZE:
        print("语料较少或词频不足，词表未达到目标；请增加不同的真实文本。")
    test_tokenizer(tokenizer)
    return tokenizer


def test_tokenizer(tokenizer=None):
    """显示真实训练得到的 ID，并验证中文、空格、英文及表情的往返一致性。"""
    tokenizer = tokenizer or load_tokenizer()
    for text in (C.TOKENIZER_TEST_TEXT, "中文 空格\nEnglish 123 🙂 稀有字𠮷"):
        ids = tokenizer.encode(text).ids
        restored = tokenizer.decode(ids)
        if restored != text:
            raise AssertionError(f"Tokenizer 往返失败：{text!r} → {restored!r}")
        print("输入：", text, "\n真实 Token ID：", ids, "\n解码：", restored)


if __name__ == "__main__":
    C.setup_console()
    from gui_common import project_lock
    with project_lock():
        train_tokenizer()
