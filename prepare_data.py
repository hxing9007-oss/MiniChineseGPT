"""流式清洗、磁盘去重、先划分文档，再编码为内存映射 token 文件。"""
import hashlib
import json
import re
import sqlite3
import unicodedata
from contextlib import closing

import config as C


def sha256_file(path):
    """逐块计算指纹，恢复训练时防止悄悄更换 Tokenizer 或语料。"""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_text(text):
    """去掉控制字符并统一空白；不把不同文章重复拼成伪造的数据集。"""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch in "\n\t" or
                   not unicodedata.category(ch).startswith("C"))
    return re.sub(r"\s+", " ", text).strip()


def make_demo():
    """写入少量不同主题的原创教学文本；只能验证流程，不能代表训练质量。"""
    demo = C.DATA_DIR / "demo" / "original.txt"
    if demo.exists():
        return demo
    demo.parent.mkdir(parents=True, exist_ok=True)
    paragraphs = (
        "清晨的阳光穿过窗帘，落在书桌上的笔记本旁。小林打开窗户，听见远处传来鸟鸣，决定先读一页书再开始工作。",
        "今天的天气很好，街角的花店摆出了新鲜的向日葵。店主给花瓶换水，又把一张手写的营业时间贴在门口。",
        "学习需要耐心。遇到看不懂的公式时，可以先算一个很小的例子，再把每一步的结果写在纸上，观察数字如何变化。",
        "小猫走进院子，发现落叶下面藏着一只蜗牛。它蹲下来观察了很久，最后打了个哈欠，回到木椅下面晒太阳。",
        "图书馆的管理员把归还的书按编号放回书架。一个孩子想找有关星星的故事，她带他走向靠窗的自然科学区。",
        "做饭时，阿宁先把番茄切块，再把鸡蛋打散。锅里的油热了以后，他放入鸡蛋，听见轻轻的滋啦声。",
        "雨水沿着屋檐滴下来，积在石板路的小坑里。放学的孩子撑着蓝色雨伞，绕过水洼，朝公交车站走去。",
        "周末的公园里，有人跑步，有人下棋。湖边的柳树被风吹动，水面上留下了一圈又一圈细小的波纹。",
        "计算机把文字转换成整数编号。模型先查表得到向量，再结合前面的词，计算下一个词可能出现的分数。",
        "训练模型像反复订正练习。预测与答案差得越多，损失通常越大；梯度告诉参数应该向哪个方向做小幅调整。",
        "河边修起了一座木桥。工人先测量河岸之间的距离，再检查桥墩是否牢固，最后安装栏杆，方便行人安全通过。",
        "爷爷喜欢在晚饭后讲年轻时旅行的故事。他记得山路上的雾，也记得陌生人递来的一杯热茶。",
        "茶叶在热水中慢慢舒展开来。小周把茶杯放在桌角，继续整理当天的观察记录，窗外的天空逐渐暗了。",
        "种子需要合适的温度、水分和空气。小朋友每天给花盆拍一张照片，一周后发现泥土里冒出了绿色的小芽。",
        "列车驶过田野，车窗外的村庄渐渐远去。旅客翻开地图，找到下一座城市的位置，开始计划下午的步行路线。",
        "科学实验要记录真实结果。即使测量值不符合预期，也应该检查仪器、重复测量，并说明可能的误差来源。",
        "面包师在天亮之前揉好面团。等面团发酵完成，他把它们分成小块，送进烤箱，街道很快飘起麦香。",
        "朋友之间的约定需要认真对待。如果临时不能赴约，及时说明原因，比让对方一直等候更合适。",
        "秋天到了，山坡上的树叶变成红色和金色。摄影师背着相机沿小路上山，在转弯处看见了一片开阔的云海。",
        "编写程序时，先让最小的功能正确运行，再逐步增加新的部分。每次改动后检查结果，可以更快找到问题。",
        "夜晚的天文台很安静。研究员调整望远镜的方向，把观测到的星光保存下来，准备与前一天的数据比较。",
        "菜市场里，摊主告诉顾客哪种青菜适合清炒。顾客挑好食材后，把零钱收进钱包，提着篮子回家。",
        "团队讨论设计方案时，每个人先解释自己的理由。大家把问题写在白板上，一项一项确认需要解决的地方。",
        "海风带来淡淡的咸味，渔船停在港口。岸上的灯一盏接一盏亮起，等待归来的人沿着防波堤散步。",
        "数学中的平均数可以帮助描述一组数据，但不能说明所有细节。观察最大值和最小值，往往还能发现有趣的差异。",
        "母亲把旧照片装进相册，在每一页下面写上日期。多年以后，这些简短的文字帮助家人记起当时发生的事情。",
        "春天的第一场雨结束后，土壤散发出清新的气味。农人检查田埂，把堵住水沟的树枝捡了出来。",
        "城市里的博物馆展出古老的陶器。讲解员指着器皿上的纹路，介绍人们如何把日常生活的观察变成装饰。",
        "运动结束后应当慢慢放松。小陈沿着操场走了一圈，喝了几口水，再回到教室整理书包。",
        "判断模型有没有进步，需要查看没有参与训练的验证数据。只记住训练文本，并不意味着它能理解新的句子。",
        "山村的邮递员骑车穿过狭窄的街巷。他把包裹交到收件人手上，又核对了一遍下一封信的门牌号。",
        "冬夜里，厨房的窗户蒙上一层薄雾。汤锅轻轻冒着热气，一家人围坐桌旁，分享今天遇见的小事。",
    )
    demo.write_text("\n".join(paragraphs) + "\n", encoding="utf-8")
    return demo


def raw_files():
    """优先使用用户真实语料；没有语料时才提供明确标记的教学样例。"""
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in C.RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in (".txt", ".jsonl"))
    if files:
        return files, False
    if not C.ALLOW_CREATE_DEMO:
        raise FileNotFoundError(f"请将 TXT / JSONL 放到 {C.RAW_DIR}")
    print("警告：data/raw/ 为空，使用原创教学样例；不能用于衡量中文生成质量。")
    return [make_demo()], True


def iter_documents(files, stats):
    """每行 TXT / JSONL 为一个文档；长文档截断，内存中只保留当前文档。"""
    for path in files:
        with path.open("r", encoding=C.TEXT_ENCODING, errors="strict") as stream:
            for lineno, line in enumerate(stream, 1):
                stats["lines"] += 1
                if path.suffix.lower() == ".jsonl":
                    try:
                        item = json.loads(line)
                        if (isinstance(item, dict) and "instruction" in item and "response" in item
                                and not any(isinstance(item.get(k), str) for k in C.TEXT_FIELDS)):
                            raise ValueError(f"{path.name} 第 {lineno} 行是指令问答。请从预训练集移除该文件，"
                                             "到「模型训练 → 问答微调 SFT」中单独导入")
                        line = next((item[k] for k in C.TEXT_FIELDS if isinstance(item, dict)
                                     and isinstance(item.get(k), str)), "")
                    except json.JSONDecodeError:
                        stats["invalid_json"] += 1
                        continue
                text = clean_text(line)
                if len(text) < C.MIN_TEXT_CHARS:
                    stats["empty_or_short"] += 1
                    continue
                if len(text) > C.MAX_DOCUMENT_CHARS:
                    stats["truncated"] += 1
                    text = text[:C.MAX_DOCUMENT_CHARS]
                yield text


def ensure_clean_split(force=False):
    """SQLite 去重避免大型 set 占满内存；相同文档不会出现在两个集合中。"""
    files, demo = raw_files()
    signature = {"files": [[str(p.relative_to(C.ROOT)), sha256_file(p)] for p in files],
                 "seed": C.SEED, "val_fraction": C.VALIDATION_FRACTION,
                 "min_chars": C.MIN_TEXT_CHARS, "max_chars": C.MAX_DOCUMENT_CHARS,
                 "fields": list(C.TEXT_FIELDS), "clean_version": 2, "demo": demo}
    C.CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = C.CLEAN_DIR / "split_meta.json"
    train_path, val_path = C.CLEAN_DIR / "train.txt", C.CLEAN_DIR / "val.txt"
    if not force and meta_path.exists() and train_path.exists() and val_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing["signature"] == signature:
            return existing
    if not 0 < C.VALIDATION_FRACTION < 1:
        raise ValueError("VALIDATION_FRACTION 必须在 (0,1) 之间")
    database = C.CLEAN_DIR / "dedup.sqlite"
    stats = dict(lines=0, invalid_json=0, empty_or_short=0, duplicates=0, truncated=0)
    # sqlite3 自带的 with 只提交事务，不会关闭连接；Windows 删除文件前必须关闭。
    with closing(sqlite3.connect(database)) as db:
        db.execute("DROP TABLE IF EXISTS docs")
        db.execute("CREATE TABLE docs (hash TEXT PRIMARY KEY, text TEXT, validation INTEGER)")
        for text in iter_documents(files, stats):
            key = hashlib.sha256(text.encode("utf-8")).hexdigest()
            fraction = int(hashlib.sha256(f"{C.SEED}:{key}".encode()).hexdigest()[:16], 16) / 2**64
            cursor = db.execute("INSERT OR IGNORE INTO docs VALUES (?, ?, ?)",
                                (key, text, int(fraction < C.VALIDATION_FRACTION)))
            if cursor.rowcount == 0:
                stats["duplicates"] += 1
        count = db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        if count < 2:
            raise ValueError("至少需要两条不同的有效文档，才能划分训练和验证集")
        val_count = db.execute("SELECT COUNT(*) FROM docs WHERE validation=1").fetchone()[0]
        # 小集合也保持接近配置的比例；用稳定 hash 顺序补足/减少文档。
        target_val_count = max(1, min(count - 1, round(count * C.VALIDATION_FRACTION)))
        if val_count != target_val_count:
            new_flag = int(val_count < target_val_count)
            db.execute("UPDATE docs SET validation=? WHERE hash IN "
                       "(SELECT hash FROM docs WHERE validation=? ORDER BY hash LIMIT ?)",
                       (new_flag, 1 - new_flag, abs(target_val_count - val_count)))
        counts = {}
        for label, flag, target in (("train", 0, train_path), ("val", 1, val_path)):
            counts[label] = 0
            with target.open("w", encoding="utf-8", newline="\n") as out:
                for (text,) in db.execute("SELECT text FROM docs WHERE validation=? ORDER BY hash", (flag,)):
                    out.write(text + "\n")
                    counts[label] += 1
        db.commit()
    database.unlink(missing_ok=True)
    meta = {"signature": signature, "documents": counts, "stats": stats,
            "train_sha256": sha256_file(train_path), "val_sha256": sha256_file(val_path)}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("清洗/划分：", counts, stats)
    return meta


def prepare_data():
    """编码自己的训练词表，保存连续 token 流；每篇文档最后补 EOS。"""
    import numpy as np
    from tokenizer_train import load_tokenizer

    split = ensure_clean_split()
    tokenizer = load_tokenizer(check_training_data=True)
    eos = tokenizer.token_to_id(C.EOS_TOKEN)
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for label in ("train", "val"):
        total = 0
        target = C.CACHE_DIR / f"{label}.bin"
        temporary = target.with_suffix(".tmp")
        with (C.CLEAN_DIR / f"{label}.txt").open(encoding="utf-8") as source, temporary.open("wb") as out:
            for text in source:
                ids = tokenizer.encode(text.rstrip("\n")).ids + [eos]
                np.asarray(ids, dtype=C.TOKEN_DTYPE).tofile(out)
                total += len(ids)
        if total <= C.SEQ_LENGTH:
            temporary.unlink(missing_ok=True)
            raise ValueError(f"{label} 仅 {total} tokens，需要大于 SEQ_LENGTH={C.SEQ_LENGTH}；请增加不同语料或减小序列长度")
        temporary.replace(target)
        sizes[label] = {"tokens": total, "sha256": sha256_file(target)}
    meta = {"vocab_size": tokenizer.get_vocab_size(), "tokenizer_sha256": sha256_file(C.TOKENIZER_PATH),
            "dtype": C.TOKEN_DTYPE, "splits": sizes, "demo": split["signature"]["demo"],
            "clean_train_sha256": split["train_sha256"], "clean_val_sha256": split["val_sha256"]}
    (C.CACHE_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("编码完成：", sizes, "；实际词表：", meta["vocab_size"])
    return meta


class TokenDataset:
    def __init__(self, split, seq_length, verify=True):
        """磁盘映射只读取当前小批次；x/y 错开一个 token，不做重复 padding。"""
        import numpy as np
        self.np = np
        self.seq_length = seq_length
        self.meta = load_cache_meta(verify=verify)
        if split not in self.meta["splits"]:
            raise ValueError("数据集只能是 train 或 val")
        self.tokens = np.memmap(C.CACHE_DIR / f"{split}.bin", dtype=self.meta["dtype"], mode="r")
        if len(self.tokens) <= seq_length:
            raise ValueError("Token 数不足一个序列，请增加语料或减小 SEQ_LENGTH")

    def batch(self, batch_size, rng, device):
        """返回两个 (B,T) 的 long 张量；只复制 B*(T+1) 个整数。"""
        import torch
        starts = [rng.randrange(len(self.tokens) - self.seq_length) for _ in range(batch_size)]
        chunks = self.np.stack([self.tokens[i:i + self.seq_length + 1] for i in starts]).astype("int64")
        x = torch.from_numpy(chunks[:, :-1].copy()).to(device)
        y = torch.from_numpy(chunks[:, 1:].copy()).to(device)
        return x, y

    def iter_batches(self, batch_size, max_batches, device):
        """验证按顺序覆盖不重叠片段；尾段也参与，Loss 按实际 token 数加权。"""
        import torch
        for number, first in enumerate(range(0, len(self.tokens) - 1, batch_size * self.seq_length)):
            if max_batches is not None and number >= max_batches:
                break
            starts = list(range(first, min(first + batch_size * self.seq_length,
                                           len(self.tokens) - 1), self.seq_length))
            # 最后长度不同的片段单独处理，避免引入 padding 标签。
            full = [i for i in starts if i + self.seq_length < len(self.tokens)]
            if full:
                chunks = self.np.stack([self.tokens[i:i + self.seq_length + 1] for i in full]).astype("int64")
                yield torch.from_numpy(chunks[:, :-1].copy()).to(device), torch.from_numpy(chunks[:, 1:].copy()).to(device)
            for i in starts[len(full):]:
                chunk = self.np.array(self.tokens[i:], dtype="int64")
                if len(chunk) > 1:
                    yield torch.from_numpy(chunk[:-1].copy()).unsqueeze(0).to(device), torch.from_numpy(chunk[1:].copy()).unsqueeze(0).to(device)


def load_cache_meta(verify=True, cache_dir=None, tokenizer_path=None, clean_dir=None):
    """确认 Tokenizer、缓存、当前清洗划分属于同一批数据。"""
    cache_dir = cache_dir or C.CACHE_DIR
    tokenizer_path = tokenizer_path or C.TOKENIZER_PATH
    clean_dir = clean_dir or C.CLEAN_DIR
    target = cache_dir / "meta.json"
    if not target.exists():
        raise FileNotFoundError("请先运行 tokenizer_train.py，再运行 prepare_data.py")
    meta = json.loads(target.read_text(encoding="utf-8"))
    if sha256_file(tokenizer_path) != meta["tokenizer_sha256"]:
        raise ValueError("Tokenizer 已改变，请重新运行 prepare_data.py")
    split_meta = json.loads((clean_dir / "split_meta.json").read_text(encoding="utf-8"))
    if any(meta[f"clean_{label}_sha256"] != split_meta[f"{label}_sha256"] for label in ("train", "val")):
        raise ValueError("语料划分已改变，请重新训练 Tokenizer 并编码")
    if verify:
        import numpy as np
        for label, item in meta["splits"].items():
            path = cache_dir / f"{label}.bin"
            if (path.stat().st_size != item["tokens"] * np.dtype(meta["dtype"]).itemsize
                    or sha256_file(path) != item["sha256"]):
                raise ValueError(f"{label} 缓存损坏，请重新运行 prepare_data.py")
    return meta


if __name__ == "__main__":
    C.setup_console()
    from gui_common import project_lock
    with project_lock():
        prepare_data()
