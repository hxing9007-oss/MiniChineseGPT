"""图形窗口与后台进程共用的验证、文件保护和跨进程锁；不依赖图形库。"""
import contextlib
import json
import math
import os
import re
import time
import uuid
from pathlib import Path

import config as C

PROJECT = C.ROOT.resolve()
MODEL_ROOT = C.CHECKPOINT_DIR.resolve()
if not MODEL_ROOT.is_relative_to(PROJECT):
    raise ValueError('GUI 只允许管理项目内的 checkpoint 目录')
GUI_ROOT = C.LOG_DIR / "gui"
JOBS_ROOT = GUI_ROOT / "jobs"
UPLOAD_ROOT = GUI_ROOT / "uploads"
EXPORT_ROOT = GUI_ROOT / "exports"
TRAIN_KEYS = ("MAX_STEPS", "LEARNING_RATE", "MIN_LEARNING_RATE", "MICRO_BATCH_SIZE",
              "GRAD_ACCUM_STEPS", "SEQ_LENGTH", "WEIGHT_DECAY", "MAX_GRAD_NORM",
              "EVAL_INTERVAL", "SAVE_INTERVAL", "USE_FP16", "RESUME_TRAINING",
              "WARMUP_STEPS", "EVAL_BATCH_SIZE", "EVAL_BATCHES", "SEED", "TRAIN_ALLOW_DEMO")
INT_KEYS = {"MAX_STEPS", "MICRO_BATCH_SIZE", "GRAD_ACCUM_STEPS", "SEQ_LENGTH",
            "EVAL_INTERVAL", "SAVE_INTERVAL", "WARMUP_STEPS", "EVAL_BATCH_SIZE", "EVAL_BATCHES", "SEED"}
BOOL_KEYS = {"USE_FP16", "RESUME_TRAINING", "TRAIN_ALLOW_DEMO"}


def read_json(path, default=None):
    """读取完整 JSON；Windows 原子替换期间短暂拒绝访问时有限重试。"""
    for attempt in range(60):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(min(.01 * (attempt + 1), .05))


def atomic_json(path, value):
    """唯一临时文件避免不同刷新线程共用 .tmp；不输出 NaN/Infinity。"""
    def clean(item):
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, Path):
            return str(item)
        return item
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        replace_file(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def replace_file(source, target):
    """Windows 读者短暂占用目标时有限重试；始终保留上一份完整文件。"""
    for attempt in range(60):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(min(.01 * (attempt + 1), .05))


def inside(path, base, suffixes=None, exists=True):
    """拒绝越界、软链接和 Windows junction，不信任前端传入的路径。"""
    base = Path(base).resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = base / candidate
    absolute = candidate.absolute()
    resolved = candidate.resolve()
    if not resolved.is_relative_to(base) or resolved == base:
        raise ValueError("文件路径不在允许目录内")
    for part in (absolute, *absolute.parents):
        if part.is_symlink() or (hasattr(part, "is_junction") and part.is_junction()):
            raise ValueError("不允许通过链接访问或操作文件")
        if part == base:
            break
    if suffixes and resolved.suffix.lower() not in suffixes:
        raise ValueError("不允许的文件类型")
    if exists and not resolved.is_file():
        raise FileNotFoundError("指定文件不存在")
    return resolved


def filename(name):
    """只接受普通 TXT/JSONL 文件名，拒绝路径穿越及 Windows 保留名称。"""
    if not isinstance(name, str) or not name or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
        raise ValueError("文件名含非法字符或路径分隔符")
    if name in (".", "..") or name != name.rstrip(" .") or len(name) > 180:
        raise ValueError("文件名不合法")
    if name.split('.')[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        raise ValueError("不允许 Windows 保留文件名")
    if Path(name).suffix.lower() not in (".txt", ".jsonl"):
        raise ValueError("只支持 TXT 和 JSONL")
    return name


def train_options(values=None):
    """生成经过验证的普通参数对象，供独立进程使用；不写 config.py。"""
    values = values or {}
    if set(values) - set(TRAIN_KEYS):
        raise ValueError("含不允许覆盖的训练参数")
    options = {key: getattr(C, key) for key in TRAIN_KEYS}
    options.update(values)
    for key, value in list(options.items()):
        if key in BOOL_KEYS:
            if not isinstance(value, bool):
                raise ValueError(f"{key} 必须是布尔值")
        elif key in INT_KEYS:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
                raise ValueError(f"{key} 必须是整数")
            options[key] = int(value)
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} 必须是有限数值")
    for key in INT_KEYS - {"WARMUP_STEPS", "SEED"}:
        if not 1 <= options[key] <= 10_000_000:
            raise ValueError(f"{key} 超出有效范围")
    if not 0 <= options['WARMUP_STEPS'] < options['MAX_STEPS']:
        raise ValueError("预热步数必须小于总步数，可设为 0")
    if not 1 <= options['SEQ_LENGTH'] <= C.MAX_SEQ_LEN:
        raise ValueError(f"序列长度不能超过 {C.MAX_SEQ_LEN}")
    if not 0 <= options['MIN_LEARNING_RATE'] <= options['LEARNING_RATE'] <= 1 or options['LEARNING_RATE'] == 0:
        raise ValueError("学习率应大于 0，最小学习率应介于 0 和学习率之间")
    if options['WEIGHT_DECAY'] < 0 or options['MAX_GRAD_NORM'] <= 0 or not 0 <= options['SEED'] <= 2**32-1:
        raise ValueError("请检查权重衰减、梯度范数或随机种子")
    return options


def resume_options(info):
    """从原始检查点恢复训练参数，避免混入当前窗口的临时值。"""
    if not info.get('resumable') or not info.get('compatible'):
        raise ValueError('该文件没有完整恢复状态，或缺少匹配的 Tokenizer')
    signature = info.get('training_signature') or {}
    if info.get('step', 0) >= signature.get('MAX_STEPS', 0):
        raise ValueError('原定训练步数已完成。可以用它新建微调，或选择较早的保存点继续训练。')
    values = {k: v for k, v in signature.items() if k in TRAIN_KEYS}
    values.update(RESUME_TRAINING=True, TRAIN_ALLOW_DEMO=bool((info.get('data_meta') or {}).get('demo')))
    return train_options(values)


@contextlib.contextmanager
def project_lock():
    """系统级非阻塞锁，跨 GUI/CLI 生效；进程异常退出后由操作系统释放。"""
    lock_path = C.ROOT / "data" / ".project-task.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stream = lock_path.open("a+b")
    acquired = False
    try:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError as exc:
            raise RuntimeError("项目已有训练、数据处理、评估或生成任务；请等待其完成") from exc
        yield
    finally:
        if acquired:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()
