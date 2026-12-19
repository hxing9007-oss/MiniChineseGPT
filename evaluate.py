"""真实验证 Loss / Perplexity、真实训练曲线、训练前后的真实生成对比。"""
import csv
import json
import math
from pathlib import Path

import torch

import config as C
from generate import choose_device, generate_text, load_trained_model
from prepare_data import load_cache_meta
from sft import format_prompt, load_sft_meta
from train import datasets_for, evaluate_loss


def perplexity(loss):
    """PPL=exp(平均交叉熵)；数值越小通常表示下一词预测越准确。"""
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")


def plot_losses(run_id):
    """只画对应 run_id 的真实 CSV；没有历史日志就明确说明无法画图。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    source = C.LOG_DIR / f"{run_id}.csv"
    if not source.exists():
        print("缺少对应训练日志，无法绘制真实曲线：", source)
        return None
    with source.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["run_id"] == run_id]
    fig, ax = plt.subplots(figsize=(9, 5))
    for field, label in (("train_loss", "Train (dropout on)"), ("val_loss", "Validation (dropout off)")):
        points = [(int(row["step"]), float(row[field])) for row in rows if row[field]]
        if points:
            ax.plot([p[0] for p in points], [p[1] for p in points], label=label)
    ax.set(xlabel="Optimizer update", ylabel="Cross entropy loss", title=f"MiniChineseGPT — {run_id}")
    ax.grid(alpha=0.25)
    if ax.lines:
        ax.legend()
    fig.tight_layout()
    target = C.LOG_DIR / f"{run_id}_loss.png"
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def compare_generations(model, tokenizer, state, device, val_data=None):
    """同一实验使用相同模板、提示和随机种子。SFT 初始权重为微调前的底座。"""
    baseline = C.CHECKPOINT_DIR / f"{state['run_id']}_initial.pt"
    if not baseline.exists():
        print("缺少本次实验的初始权重，不能补造训练前结果。")
        return [], None
    initial, _, initial_state = load_trained_model(baseline, device)
    if initial_state["run_id"] != state["run_id"] or initial.task != model.task:
        raise ValueError("训练前后权重不属于同一实验")
    del initial_state
    comparisons = []
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    baseline_loss = None
    prompts = C.COMPARISON_PROMPTS
    if model.task == "sft":
        prompts = C.SFT_COMPARISON_PROMPTS
        baseline_loss = evaluate_loss(initial, val_data, device, C.EVALUATE_MAX_BATCHES)
    for prompt in prompts:
        if model.task == "sft" and len(tokenizer.encode(format_prompt(prompt)).ids) > model.cfg.max_seq_len:
            continue
        pair = {"prompt": prompt}
        for label, current in (("before", initial), ("after", model)):
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(C.SEED)
                pair[label] = generate_text(current, tokenizer, prompt, device,
                                            max_new_tokens=C.COMPARISON_NEW_TOKENS)
        comparisons.append(pair)
        print(f"\n提示：{prompt}\n训练前：{pair['before']}\n训练后：{pair['after']}")
    del initial
    return comparisons, baseline_loss


def main():
    """整个验证集默认遍历；小语料或短训练不能保证生成流畅中文。"""
    device = choose_device()
    model, tokenizer, state = load_trained_model(C.EVALUATE_CHECKPOINT, device)
    is_sft = model.task == "sft"
    meta = load_sft_meta(C.DATA_DIR, C.TOKENIZER_PATH) if is_sft else load_cache_meta()
    if state.get("data_meta") != meta:
        raise ValueError("当前数据不是该权重的训练/验证划分，无法作一致的评估")
    sequence_length = min(state["training_signature"]["SEQ_LENGTH"], model.cfg.max_seq_len)
    train_data, val_data = datasets_for(meta, sequence_length)
    train_loss, train_count = evaluate_loss(model, train_data, device, C.EVALUATE_MAX_BATCHES, return_tokens=True)
    val_loss, val_count = evaluate_loss(model, val_data, device, C.EVALUATE_MAX_BATCHES, return_tokens=True)
    ppl = perplexity(val_loss)
    gap = val_loss - train_loss
    scope = "仅回答与 EOS" if is_sft else "连续文本的下一 Token"
    print(f"评估范围：{scope}，验证集实际计分 {val_count} 个 Token")
    print(f"step={state['step']}；训练集 eval Loss={train_loss:.6f}；验证 Loss={val_loss:.6f}；PPL={ppl:.4f}")
    print(f"相同 eval 模式下验证/训练 Loss 差值：{gap:.4f}")
    if gap > C.OVERFIT_LOSS_GAP:
        print("可能存在过拟合：结合曲线检查训练 Loss 是否继续下降、验证 Loss 是否上升。")
    else:
        print("本次 Loss 差值未触发过拟合阈值；仍需结合历史曲线及语料规模判断。")
    curve = plot_losses(state["run_id"])
    comparisons, initial_loss = compare_generations(model, tokenizer, state, device, val_data)
    result = {"task": model.task, "loss_scope": scope, "train_scored_tokens": train_count,
              "val_scored_tokens": val_count, "checkpoint": C.EVALUATE_CHECKPOINT.name,
              "run_id": state["run_id"], "step": state["step"], "train_eval_loss": train_loss,
              "val_loss": val_loss, "perplexity": ppl if math.isfinite(ppl) else "overflow",
              "loss_gap": gap, "demo": meta["demo"], "max_batches": C.EVALUATE_MAX_BATCHES,
              "curve": str(curve) if curve else None, "generations": comparisons}
    if initial_loss is not None:
        result.update(before_sft_val_loss=initial_loss, val_loss_change=val_loss - initial_loss)
        print(f"同一验证集微调前 Loss={initial_loss:.6f}，变化={val_loss-initial_loss:+.6f}")
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    target = C.LOG_DIR / f"{state['run_id']}_evaluation.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("真实评估结果：", target, "\n曲线：", curve)
    return result


def evaluate_checkpoint(path, device="auto"):
    """由保存点定位数据集、词表、基线和日志，CLI 和 GUI 共用。调用方持锁。"""
    from gui_backend import inspect_checkpoint, validate_checkpoint
    from gui_datasets import checkpoint_dataset, dataset_context
    checkpoint = validate_checkpoint(Path(path).resolve())
    info = inspect_checkpoint(checkpoint)
    if not info["compatible"]:
        raise ValueError(info["compatibility"])
    if not info.get("data_meta"):
        raise ValueError("初始权重仅用于训练前后对比，请选择 best 或 latest 评估")
    previous = C.EVALUATE_CHECKPOINT, C.CHECKPOINT_DIR, C.LOG_DIR, C.GEN_DEVICE
    with dataset_context(checkpoint_dataset(info)):
        try:
            C.EVALUATE_CHECKPOINT = checkpoint
            C.CHECKPOINT_DIR = checkpoint.parent
            C.TOKENIZER_PATH = Path(info["tokenizer_path"])
            if (checkpoint.parent / "logs").exists():
                C.LOG_DIR = checkpoint.parent / "logs"
            C.GEN_DEVICE = device
            return main()
        finally:
            C.EVALUATE_CHECKPOINT, C.CHECKPOINT_DIR, C.LOG_DIR, C.GEN_DEVICE = previous


if __name__ == "__main__":
    C.setup_console()
    import argparse
    from gui_common import project_lock
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=C.EVALUATE_CHECKPOINT, help="本项目的 .pt 保存点")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=C.GEN_DEVICE)
    args = parser.parse_args()
    with project_lock():
        evaluate_checkpoint(args.checkpoint, args.device)
