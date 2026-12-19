"""单轮中文指令微调。固定底座词表，每条问答独占一个因果序列。"""

import hashlib
import json
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path

import config as C
from prepare_data import sha256_file

TEMPLATE = "zh_qa_v1"
TOKEN_DTYPE = "<u4"
INDEX_DTYPE = "<u8"  # 每条记录依次存放起始偏移、提示长度、含 EOS 的总长度。


def task_of(state):
    """旧版保存点没有任务字段，仍按原文续写加载。"""
    task = state.get("task", (state.get("data_meta") or {}).get("task", "pretrain"))
    if task not in ("pretrain", "sft"):
        raise ValueError("未知的模型训练任务")
    if task == "sft" and state.get("prompt_template") != TEMPLATE:
        raise ValueError("此问答模型的提示模板与当前版本不兼容")
    return task


def _field(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须是非空字符串")
    value = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if any(marker in value for marker in C.SPECIAL_TOKENS):
        raise ValueError(f"{field} 含有保留的特殊 Token，请去掉这些标记")
    return value


def format_prompt(instruction):
    """训练和推理共用同一模板。保留最终冒号作为预测首个答案 token 的位置。"""
    return "问：" + _field(instruction, "instruction") + "\n答："


def read_pairs(files):
    """逐行解析 UTF-8 JSONL 或以一个制表符分隔的 TXT，错误定位到文件和行。"""
    for path in files:
        if path.suffix.lower() not in (".jsonl", ".txt"):
            raise ValueError("问答文件仅支持 JSONL 或 TXT")
        with path.open("rb") as stream:
            for lineno, raw in enumerate(stream, 1):
                try:
                    line = raw.decode(C.TEXT_ENCODING).rstrip("\r\n")
                    if not line.strip():
                        continue
                    if path.suffix.lower() == ".jsonl":
                        item = json.loads(line)
                        if not isinstance(item, dict):
                            raise ValueError("每行应是含 instruction 和 response 的 JSON 对象")
                        question = _field(item.get("instruction"), "instruction")
                        if item.get("input") not in (None, ""):
                            question += "\n" + _field(item["input"], "input")
                        answer = _field(item.get("response"), "response")
                    else:
                        if "\t" not in line:
                            raise ValueError("TXT 每行需要用 Tab 键分隔问题和回答")
                        question, answer = line.split("\t", 1)
                        question = _field(question, "instruction")
                        answer = _field(answer, "response")
                    yield path.name, lineno, question, answer
                except (ValueError, UnicodeError) as exc:
                    raise ValueError(f"{path.name} 第 {lineno} 行：{exc}") from exc


def encode_pair(tokenizer, instruction, response, max_length):
    """分开编码，避免 BPE 合并跨过监督边界。训练输入不含末尾 EOS。"""
    prefix = tokenizer.encode(format_prompt(instruction)).ids
    answer = tokenizer.encode(_field(response, "response")).ids
    if not prefix or not answer:
        raise ValueError("分词后问题或回答为空")
    length = len(prefix) + len(answer)
    if length > max_length:
        raise ValueError(f"问答需要 {length} 个输入 Token，超过底座上限 {max_length}，请缩短或拆分该条")
    return prefix + answer + [tokenizer.token_to_id(C.EOS_TOKEN)], len(prefix)


def _group_key(question, seed):
    # 只在去重和划分时归一化，避免把同一问题的不同答案分到验证集。
    key = " ".join(unicodedata.normalize("NFKC", question).split()).casefold()
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def _write_split(db, cache, split, cutoff):
    import numpy as np

    data_file = cache / f"{split}.bin"
    index_file = cache / f"{split}.idx"
    comparison = "<=" if split == "val" else ">"
    cursor = db.execute(
        f"SELECT prefix, tokens FROM pairs WHERE question {comparison} ? ORDER BY question, answer",
        (cutoff,),
    )
    size = count = supervised = longest = 0
    with data_file.open("wb") as data, index_file.open("wb") as index:
        for prefix, blob in cursor:
            length = len(blob) // np.dtype(TOKEN_DTYPE).itemsize
            index.write(np.asarray([size, prefix, length], dtype=INDEX_DTYPE).tobytes())
            data.write(blob)
            size += length
            count += 1
            supervised += length - prefix
            longest = max(longest, length - 1)
    return dict(
        samples=count,
        tokens=size,
        supervised_tokens=supervised,
        max_length=longest,
        sha256=sha256_file(data_file),
        index_sha256=sha256_file(index_file),
    )


def build_cache(folder, files, max_length, *, seed=None, val_fraction=None):
    """只在未发布的临时快照中构建缓存。词表直接来自底座，绝不重新训练。"""
    import numpy as np

    from gui_common import atomic_json
    from tokenizer_train import load_tokenizer

    seed = C.SEED if seed is None else seed
    fraction = C.VALIDATION_FRACTION if val_fraction is None else val_fraction
    if not 0 < fraction < 1:
        raise ValueError("验证集比例必须在 0 和 1 之间")
    token_path = folder / "tokenizer.json"
    tokenizer = load_tokenizer(path=token_path)
    cache = folder / "cache"
    cache.mkdir()
    database = cache / "split.sqlite"
    duplicates = 0
    with closing(sqlite3.connect(database)) as db:
        db.execute(
            "CREATE TABLE pairs (question TEXT, answer TEXT, prefix INTEGER, tokens BLOB, "
            "PRIMARY KEY(question, answer)) WITHOUT ROWID"
        )
        for name, line, question, answer in read_pairs(files):
            try:
                ids, prefix = encode_pair(tokenizer, question, answer, max_length)
            except ValueError as exc:
                raise ValueError(f"{name} 第 {line} 行：{exc}") from exc
            key = _group_key(question, seed)
            answer_hash = hashlib.sha256(answer.encode("utf-8")).hexdigest()
            result = db.execute(
                "INSERT OR IGNORE INTO pairs VALUES (?,?,?,?)",
                (key, answer_hash, prefix, np.asarray(ids, dtype=TOKEN_DTYPE).tobytes()),
            )
            duplicates += int(result.rowcount == 0)
        questions = db.execute("SELECT COUNT(DISTINCT question) FROM pairs").fetchone()[0]
        if questions < 2:
            raise ValueError("问答微调至少需要两个不同的问题，才能分别用于训练和验证")
        validation = max(1, min(questions - 1, round(questions * fraction)))
        cutoff = db.execute(
            "SELECT DISTINCT question FROM pairs ORDER BY question LIMIT 1 OFFSET ?", (validation - 1,)
        ).fetchone()[0]
        splits = {s: _write_split(db, cache, s, cutoff) for s in ("train", "val")}
    database.unlink()
    meta = dict(
        task="sft",
        prompt_template=TEMPLATE,
        demo=False,
        seed=seed,
        validation_fraction=fraction,
        questions=questions,
        duplicates=duplicates,
        vocab_size=tokenizer.get_vocab_size(),
        tokenizer_sha256=sha256_file(token_path),
        pad_id=tokenizer.token_to_id(C.PAD_TOKEN),
        eos_id=tokenizer.token_to_id(C.EOS_TOKEN),
        max_length=max(item["max_length"] for item in splits.values()),
        splits=splits,
        files=[[p.name, sha256_file(p)] for p in files],
    )
    atomic_json(cache / "meta.json", meta)
    return meta


def load_sft_meta(folder, tokenizer_path=None):
    """恢复或评估前复核原始问答、底座词表和两份二进制缓存。"""
    from gui_common import read_json

    folder = Path(folder)
    cache = folder / "cache"
    meta = read_json(cache / "meta.json", {})
    if task_of(meta) != "sft" or set(meta.get("splits", ())) != {"train", "val"}:
        raise ValueError("问答数据缓存缺失或格式不正确，请重新导入")
    for path in {folder / "tokenizer.json", Path(tokenizer_path or folder / "tokenizer.json")}:
        if sha256_file(path) != meta["tokenizer_sha256"]:
            raise ValueError("问答集与底座的 Tokenizer 不匹配，请选择原底座或重新导入")
    raw = sorted(
        p for p in (folder / "raw").iterdir() if p.is_file() and p.suffix.lower() in (".jsonl", ".txt")
    )
    if [[p.name, sha256_file(p)] for p in raw] != meta["files"]:
        raise ValueError("问答快照中的原始文件已发生变化，请重新导入")
    for split, item in meta["splits"].items():
        data_file, index_file = cache / f"{split}.bin", cache / f"{split}.idx"
        if (
            item["samples"] < 1
            or item["supervised_tokens"] < 1
            or data_file.stat().st_size != item["tokens"] * 4
            or index_file.stat().st_size != item["samples"] * 3 * 8
            or sha256_file(data_file) != item["sha256"]
            or sha256_file(index_file) != item["index_sha256"]
        ):
            raise ValueError(f"问答 {split} 缓存损坏，请重新导入")
    return meta


class SFTDataset:
    """内存映射变长问答。每行独立，右侧补齐不会被前面的有效位置看到。"""

    def __init__(self, split, meta, cache_dir=None):
        import numpy as np

        if split not in ("train", "val") or task_of(meta) != "sft":
            raise ValueError("请使用问答训练集或验证集")
        cache = Path(cache_dir or C.CACHE_DIR)
        self.tokens = np.memmap(cache / f"{split}.bin", mode="r", dtype=TOKEN_DTYPE)
        self.index = np.memmap(cache / f"{split}.idx", mode="r", dtype=INDEX_DTYPE).reshape(-1, 3)
        self.pad_id = meta["pad_id"]

    def collate(self, rows, device):
        import torch

        width = max(int(self.index[i, 2]) for i in rows) - 1
        x = torch.full((len(rows), width), self.pad_id, dtype=torch.long)
        y = torch.full_like(x, C.IGNORE_INDEX)
        for b, i in enumerate(rows):
            start, prefix, length = map(int, self.index[i])
            ids = torch.from_numpy(self.tokens[start : start + length].astype("int64"))
            x[b, : length - 1] = ids[:-1]
            # y 已经左移一位。最后一个提示 token 预测第一个回答 token。
            y[b, prefix - 1 : length - 1] = ids[prefix:]
        return x.to(device), y.to(device)

    def accumulation_batches(self, batch_size, steps, rng, device):
        """预选索引，按整次更新的有效答案 Token 数归一化，逐批构造张量。"""
        groups = [[rng.randrange(len(self.index)) for _ in range(batch_size)] for _ in range(steps)]
        counts = [sum(int(self.index[i, 2]) - int(self.index[i, 1]) for i in rows) for rows in groups]
        total = sum(counts)
        for rows, count in zip(groups, counts):
            x, y = self.collate(rows, device)
            yield x, y, count / total

    def iter_batches(self, batch_size, max_batches, device):
        for n, start in enumerate(range(0, len(self.index), batch_size)):
            if max_batches is not None and n >= max_batches:
                break
            yield self.collate(range(start, min(start + batch_size, len(self.index))), device)


def main():
    """可选命令行入口，与桌面窗口共享数据快照、实验目录、训练进程和停止机制。"""
    import argparse
    import subprocess

    from gui_backend import Manager, inspect_checkpoint, sft_base_info
    from gui_common import resume_options, train_options
    from gui_datasets import safe_name

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base", type=Path, help="新建微调使用的已训练底座 .pt")
    source.add_argument("--resume", type=Path, help="恢复未完成的问答微调 .pt")
    parser.add_argument("--data", type=Path, nargs="+", help="一个或多个 JSONL 或 TXT 问答文件")
    parser.add_argument("--name", default="问答模型", help="实验名称")
    parser.add_argument("--steps", type=int, help="总更新步数")
    parser.add_argument("--lr", type=float, help="最大学习率")
    args = parser.parse_args()
    if args.base and not args.data:
        parser.error("新建微调时需要 --data")
    if args.resume and (args.data or args.steps is not None or args.lr is not None):
        parser.error("续训自动沿用原数据与训练参数，不可指定 --data、--steps 或 --lr")
    manager = Manager()
    name = safe_name(args.name)
    if args.resume:
        checkpoint = args.resume.resolve()
        info = inspect_checkpoint(checkpoint)
        if info["task"] != "sft":
            parser.error("--resume 只能恢复问答微调，若要用预训练模型开始微调请使用 --base")
        manager.start("train", resume_options(info), checkpoint=checkpoint, experiment_name=name)
    else:
        base = args.base.resolve()
        info = sft_base_info(base)
        options = dict(C.SFT_DEFAULTS)
        options["SEQ_LENGTH"] = min(C.MAX_SEQ_LEN, info["model_config"]["max_seq_len"])
        if args.steps is not None:
            options.update(
                MAX_STEPS=args.steps, WARMUP_STEPS=min(options["WARMUP_STEPS"], max(0, args.steps - 1))
            )
        if args.lr is not None:
            options.update(LEARNING_RATE=args.lr, MIN_LEARNING_RATE=args.lr / 10)
        options = train_options(options)
        data = manager.create_sft_dataset(args.data, base, name, seed=options["SEED"])
        print("问答集已创建：", data["path"])
        manager.start("train", options, dataset=data["path"], experiment_name=name, base_checkpoint=base)
    print("后台训练日志：", manager.job / "output.log", "（Ctrl+C 请求安全停止）", flush=True)
    with (manager.job / "output.log").open(encoding="utf-8", errors="replace") as log:
        while manager.process.poll() is None:
            try:
                print(log.read(), end="", flush=True)
                manager.process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                continue
            except KeyboardInterrupt:
                print(manager.stop_training(), flush=True)
        print(log.read(), end="")
    state = manager.status()
    if state.get("state") not in ("stopped", "completed"):
        raise SystemExit(state.get("error", "工作进程未正常结束，请检查训练日志"))
    print("最新保存点：", state["latest_checkpoint"])
    if Path(state["best_checkpoint"]).is_file():
        print("最佳保存点：", state["best_checkpoint"])


if __name__ == "__main__":
    C.setup_console()
    main()
