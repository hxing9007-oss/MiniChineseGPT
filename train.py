"""预训练和指令微调共用的 CUDA 训练循环；直接运行本文件仍执行原预训练。"""
import csv
import math
import random
import time
import uuid

import torch

import config as C
from gpt import MiniChineseGPT
from prepare_data import TokenDataset, load_cache_meta, sha256_file
from sft import SFTDataset, TEMPLATE, task_of
from tokenizer_train import load_tokenizer


def seed_everything(seed):
    """固定随机源，便于比较实验；CUDA 内核不承诺跨硬件逐位一致。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate(step):
    """step 从 0 开始：先线性预热，再按余弦曲线降到最低学习率。"""
    if C.WARMUP_STEPS > 0 and step < C.WARMUP_STEPS:
        return C.LEARNING_RATE * (step + 1) / C.WARMUP_STEPS
    progress = (step - C.WARMUP_STEPS) / max(1, C.MAX_STEPS - C.WARMUP_STEPS - 1)
    progress = min(1.0, max(0.0, progress))
    return C.MIN_LEARNING_RATE + 0.5 * (C.LEARNING_RATE - C.MIN_LEARNING_RATE) * (1 + math.cos(math.pi * progress))


def make_optimizer(model):
    """矩阵权重做 AdamW 权重衰减，偏置和 LayerNorm 参数不做衰减。"""
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW([{"params": decay, "weight_decay": C.WEIGHT_DECAY},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=C.LEARNING_RATE, betas=C.ADAM_BETAS, eps=C.ADAM_EPS)


def autocast_context(device):
    """CUDA FP16 节省激活显存；CPU 小测试保持 FP32。"""
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=device.type == "cuda" and C.USE_FP16)


@torch.no_grad()
def evaluate_loss(model, dataset, device, max_batches=C.EVAL_BATCHES, *, return_tokens=False):
    """关闭 dropout 后按真实 token 数加权，避免尾批次造成统计偏差。"""
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    try:
        for x, y in dataset.iter_batches(C.EVAL_BATCH_SIZE, max_batches, device):
            count = (y != C.IGNORE_INDEX).sum().item()
            if not count:
                continue
            with autocast_context(device):
                _, loss = model(x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("验证 Loss 出现 NaN / Inf")
            total_loss += loss.item() * count
            total_tokens += count
    finally:
        model.train(was_training)
    if not total_tokens:
        raise ValueError("没有有效的验证 token")
    mean = total_loss / total_tokens
    return (mean, total_tokens) if return_tokens else mean


def atomic_save(payload, path):
    """先保存临时文件再替换，避免写入途中断电毁掉上一份完整权重。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    from gui_common import replace_file
    replace_file(temporary, path)


def load_checkpoint(path, device="cpu", tokenizer_path=None):
    """只加载本项目 checkpoint；weights_only=True 避免任意对象反序列化。"""
    if not path.exists():
        raise FileNotFoundError(f"尚无训练权重：{path}；请先自行运行 train.py")
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get("format_version") != 1:
        raise ValueError("不支持的 checkpoint 格式")
    if state["tokenizer_sha256"] != sha256_file(tokenizer_path or C.TOKENIZER_PATH):
        raise ValueError("权重与当前 Tokenizer 不匹配；请恢复该权重对应的词表")
    return state


def training_signature(task="pretrain"):
    """恢复时检查会改变优化轨迹的参数，避免把不同实验混在一起。"""
    keys = ("MICRO_BATCH_SIZE", "GRAD_ACCUM_STEPS",
            "SEQ_LENGTH", "LEARNING_RATE", "MIN_LEARNING_RATE", "WEIGHT_DECAY",
            "ADAM_BETAS", "ADAM_EPS", "MAX_STEPS", "WARMUP_STEPS", "MAX_GRAD_NORM",
            "SEED", "USE_FP16")
    if task == "sft":
        keys += ("EVAL_INTERVAL", "EVAL_BATCH_SIZE", "EVAL_BATCHES", "SAVE_INTERVAL")
    return {key: getattr(C, key) for key in keys}


def rng_state(rng):
    """保存采样、dropout 和 CUDA 随机状态，恢复后继续同一条训练轨迹。"""
    return {"python": random.getstate(), "batch": rng.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state, rng):
    """在模型和优化器都加载完后恢复随机状态，初始化过程不会消耗后续随机数。"""
    random.setstate(state["python"])
    rng.setstate(state["batch"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def checkpoint_payload(model, optimizer, scaler, step, best_loss, meta, rng, run_id):
    """模型、Adam 动量、AMP 缩放器、步数和随机状态一起保存才可恢复训练。"""
    task = task_of(meta)
    return {"format_version": 1, "model_config": model.cfg.to_dict(), "task": task,
            "prompt_template": meta.get("prompt_template"),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "step": step, "best_val_loss": best_loss,
            "tokenizer_sha256": meta["tokenizer_sha256"], "data_meta": meta,
            "training_signature": training_signature(task), "rng": rng_state(rng), "run_id": run_id}


LOG_FIELDS = ("run_id", "step", "train_loss", "val_loss", "lr", "grad_norm", "gpu_allocated_mib", "gpu_reserved_mib", "seconds")


def append_metrics(path, metrics):
    """CSV 每一行都来自真实完成的更新；不生成示意 Loss。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(metrics)


def trim_metrics(path, step):
    """崩溃后丢掉比已保存权重更新的日志，避免同一步出现两次。"""
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["step"]) <= step]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def validate_training_config():
    """配置错误在申请 GPU 和开始训练前直接说明。"""
    if min(C.MICRO_BATCH_SIZE, C.GRAD_ACCUM_STEPS, C.MAX_STEPS, C.SEQ_LENGTH,
           C.LOG_INTERVAL, C.EVAL_INTERVAL, C.SAVE_INTERVAL, C.EVAL_BATCH_SIZE, C.EVAL_BATCHES) < 1:
        raise ValueError("批量、步数、日志间隔必须为正整数")
    if C.SEQ_LENGTH > C.MAX_SEQ_LEN:
        raise ValueError("SEQ_LENGTH 不能大于 MAX_SEQ_LEN")
    if not 0 <= C.WARMUP_STEPS < C.MAX_STEPS:
        raise ValueError("WARMUP_STEPS 应小于 MAX_STEPS，且不小于零")
    if not 0 <= C.MIN_LEARNING_RATE <= C.LEARNING_RATE or C.MAX_GRAD_NORM <= 0:
        raise ValueError("请检查学习率范围和 MAX_GRAD_NORM")


def datasets_for(meta, seq_length):
    """预训练走连续文本窗口，SFT 保留整条问答，验证和训练采用同一种标签。"""
    if task_of(meta) == "sft":
        if seq_length < meta["max_length"]:
            raise ValueError(f"问答集最长需要 {meta['max_length']} 个 Token，请调大训练序列长度")
        return SFTDataset("train", meta), SFTDataset("val", meta)
    return (TokenDataset("train", seq_length, verify=False),
            TokenDataset("val", seq_length, verify=False))


def training_batches(dataset, rng, device):
    """每个小批量返回本批监督 Token 占整次更新的比重。"""
    if isinstance(dataset, SFTDataset):
        yield from dataset.accumulation_batches(C.MICRO_BATCH_SIZE, C.GRAD_ACCUM_STEPS, rng, device)
    else:
        for _ in range(C.GRAD_ACCUM_STEPS):
            x, y = dataset.batch(C.MICRO_BATCH_SIZE, rng, device)
            yield x, y, 1.0 / C.GRAD_ACCUM_STEPS


def _train(control=None, *, meta=None, sft_base=None):
    """新微调只继承底座权重。严格续训再加载优化器、进度、缩放器和随机状态。"""
    def persist(payload, target):
        if control is not None and getattr(C,'GUI_EXPERIMENT_META',None):
            payload = dict(payload,gui_experiment=C.GUI_EXPERIMENT_META)
        atomic_save(payload, target)
        if control is not None:
            control.on_checkpoint(target, payload)

    def stopped():
        return control is not None and control.should_stop()

    def save_stop():
        optimizer.zero_grad(set_to_none=True)
        persist(checkpoint_payload(model, optimizer, scaler, step, best_loss, meta, rng, run_id), C.CHECKPOINT_PATH)
        print(f"安全停止：已完成更新 {step}，可恢复状态已保存到 {C.CHECKPOINT_PATH}", flush=True)
        return {"state": "stopped", "step": step, "run_id": run_id}

    validate_training_config()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，正式训练已停止。请先检查显卡环境")
    device = torch.device("cuda")
    # 真正计算一次，避免 is_available 为真却无法执行 kernel。
    torch.ones(1, device=device).square().sum().item()
    meta = meta or load_cache_meta()
    task = task_of(meta)
    is_sft = task == "sft"
    resuming = C.RESUME_TRAINING and C.CHECKPOINT_PATH.exists()
    if sft_base is not None and (not is_sft or resuming):
        raise ValueError("新建问答微调与断点续训不能同时进行")
    if meta["demo"] and not C.TRAIN_ALLOW_DEMO:
        raise RuntimeError("当前是教学样例。请放入真实语料并重跑 tokenizer_train/prepare_data；如只想实验，可主动设置 TRAIN_ALLOW_DEMO=True")
    tokenizer = load_tokenizer(check_training_data=not is_sft)
    if tokenizer.get_vocab_size() != meta["vocab_size"]:
        raise ValueError("数据与 Tokenizer 词表规模不匹配")
    seed_everything(C.SEED)
    state = load_checkpoint(C.CHECKPOINT_PATH) if resuming else None
    cfg = C.ModelConfig(vocab_size=meta["vocab_size"])
    if is_sft:
        if not resuming:
            if sft_base is None:
                raise ValueError("问答微调需要一个已训练的底座模型")
            state = load_checkpoint(sft_base)
            if state.get("step", 0) <= 0:
                raise ValueError("不能从初始随机权重开始问答微调")
        cfg = C.ModelConfig(**state["model_config"])
        if cfg.vocab_size != meta["vocab_size"] or C.SEQ_LENGTH > cfg.max_seq_len:
            raise ValueError("请核对底座词表和模型上下文上限")
    train_data, val_data = datasets_for(meta, C.SEQ_LENGTH)
    model = MiniChineseGPT(cfg).to(device)
    if state is not None:
        model.load_state_dict(state["model"], strict=True)
    optimizer = make_optimizer(model)
    scaler = torch.amp.GradScaler("cuda", enabled=C.USE_FP16)
    rng = random.Random(C.SEED)
    step, best_loss = 0, float("inf")
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    if resuming:
        if state["model_config"] != cfg.to_dict() or state["data_meta"] != meta:
            raise ValueError("当前结构/数据与恢复权重不同。恢复原配置，或设置 RESUME_TRAINING=False 新建实验")
        if state["training_signature"] != training_signature(task) or task_of(state) != task:
            raise ValueError("训练参数已改变；恢复原参数，或关闭 RESUME_TRAINING 开始新实验")
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step, best_loss, run_id = state["step"], state["best_val_loss"], state["run_id"]
        restore_rng(state["rng"], rng)
        print("恢复至更新步：", step)
    elif is_sft:
        print(f"从底座第 {state['step']} 步开始新的问答微调，仅计算回答和 EOS 的损失。")
    del state
    baseline_path = C.CHECKPOINT_DIR / f"{run_id}_initial.pt"
    metrics_path = C.LOG_DIR / f"{run_id}.csv"
    trim_metrics(metrics_path, step)
    print(f"GPU: {torch.cuda.get_device_name(0)}；参数量: {model.parameter_count():,}")
    effective_batch = C.MICRO_BATCH_SIZE * C.GRAD_ACCUM_STEPS
    if is_sft:
        print(f"每次更新 {effective_batch} 条问答，按有效回答 Token 加权。"
              f"训练 {meta['splits']['train']['samples']} 条，验证 {meta['splits']['val']['samples']} 条。")
    else:
        print(f"有效 batch: {effective_batch}；每次更新 token 数: {effective_batch * C.SEQ_LENGTH}")
    if step == 0:
        persist({"format_version": 1, "model_config": cfg.to_dict(), "model": model.state_dict(),
                     "task": task, "prompt_template": TEMPLATE if is_sft else None,
                     "tokenizer_sha256": meta["tokenizer_sha256"], "run_id": run_id, "step": 0}, baseline_path)
        initial_val = evaluate_loss(model, val_data, device, C.EVAL_BATCHES)
        append_metrics(metrics_path, dict(run_id=run_id, step=0, val_loss=initial_val))
        persist(checkpoint_payload(model, optimizer, scaler, 0, best_loss, meta, rng, run_id), C.CHECKPOINT_PATH)
    start_time = time.monotonic()
    skipped = 0
    try:
        while step < C.MAX_STEPS:
            if stopped():
                return save_stop()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            train_loss = 0.0
            for x, y, weight in training_batches(train_data, rng, device):
                with autocast_context(device):
                    _, loss = model(x, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("训练 Loss 出现 NaN / Inf，请检查语料或降低学习率")
                train_loss += loss.detach().item() * weight
                # backward 计算每个参数如何影响 Loss；AdamW 随后沿梯度方向修正参数。
                scaler.scale(loss * weight).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
            if not torch.isfinite(grad_norm):
                if not scaler.is_enabled():
                    raise FloatingPointError("梯度出现 NaN / Inf，训练已停止")
                # 不执行 step：即使只是范数计算溢出，也绝不能误更新参数。
                # 手动降低缩放倍率，同时清理本轮 GradScaler 状态，下一轮再尝试。
                scaler.update(new_scale=scaler.get_scale() * 0.5)
                skipped += 1
                print(f"检测到 FP16 梯度溢出；未更新参数，缩放倍率降至 {scaler.get_scale()}。")
                if skipped >= C.MAX_SKIPPED_UPDATES:
                    raise FloatingPointError("连续梯度溢出，停止训练；可降低学习率或关闭 USE_FP16 排查")
                continue
            skipped = 0
            scaler.step(optimizer)
            scaler.update()
            step += 1
            val_loss = None
            if step % C.EVAL_INTERVAL == 0 or step == C.MAX_STEPS:
                val_loss = evaluate_loss(model, val_data, device, C.EVAL_BATCHES)
                print(f"step {step}：验证 Loss={val_loss:.4f}")
            allocated = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            append_metrics(metrics_path, dict(run_id=run_id, step=step, train_loss=train_loss,
                           val_loss=val_loss, lr=lr, grad_norm=grad_norm.item(),
                           gpu_allocated_mib=allocated, gpu_reserved_mib=reserved,
                           seconds=time.monotonic() - start_time))
            if control is not None:
                control.on_metrics(dict(run_id=run_id, step=step, total_steps=C.MAX_STEPS,
                    train_loss=train_loss, val_loss=val_loss, lr=lr, grad_norm=grad_norm.item(),
                    gpu_allocated_mib=allocated, gpu_reserved_mib=reserved))
            if step % C.LOG_INTERVAL == 0 or step == 1:
                print(f"step {step}/{C.MAX_STEPS} train Loss={train_loss:.4f} lr={lr:.2e} "
                      f"显存 allocated/reserved={allocated:.0f}/{reserved:.0f} MiB")
            improved = val_loss is not None and val_loss < best_loss
            if improved:
                best_loss = val_loss
            if improved or step % C.SAVE_INTERVAL == 0 or step == C.MAX_STEPS:
                payload = checkpoint_payload(model, optimizer, scaler, step, best_loss, meta, rng, run_id)
                persist(payload, C.CHECKPOINT_PATH)
                if improved:
                    persist(payload, C.BEST_CHECKPOINT_PATH)
                del payload
            if stopped():
                return save_stop()
    except KeyboardInterrupt:
        optimizer.zero_grad(set_to_none=True)
        print("训练已中断；下次从 latest.pt 的完整保存点恢复。未保存的更新不会假装已写入。")
        return
    except torch.OutOfMemoryError:
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        raise
    print("训练结束。可运行 evaluate.py 和 generate.py；真实日志：", metrics_path)
    return {"state": "completed", "step": step, "run_id": run_id}


def main(control=None):
    """GUI 和原命令行共用入口；独占锁防止并发修改训练数据或权重。"""
    from gui_common import project_lock
    from gui_worker import ensure_fresh_data
    with project_lock():
        return _train(control, meta=ensure_fresh_data())


if __name__ == "__main__":
    C.setup_console()
    try:
        main()
    except torch.OutOfMemoryError:
        print("CUDA OOM：先将 MICRO_BATCH_SIZE 改为 2 或 1，再将 SEQ_LENGTH 改为 64。")
        print("也可降低 EVAL_BATCH_SIZE。增大 GRAD_ACCUM_STEPS 可保持有效 batch。")
        print("修改训练参数后需设置 RESUME_TRAINING=False，或恢复原配置继续保存的实验。")
        raise
