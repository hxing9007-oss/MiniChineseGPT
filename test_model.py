"""少量真实运算测试，不执行正式预训练；可直接在 PyCharm 运行。"""
import gc
import json
import random
import tempfile
from dataclasses import replace
from pathlib import Path

import torch

import config as C
from attention import CausalSelfAttention
from generate import generate_text, sample_token
from gpt import MiniChineseGPT
from prepare_data import TokenDataset, load_cache_meta
from train import (atomic_save, autocast_context, checkpoint_payload, evaluate_loss,
                   load_checkpoint, make_optimizer, restore_rng, seed_everything)


def check_causality(cfg, device):
    """修改后半段 token，前半段 logits 必须不变：模型不能偷看未来答案。"""
    for efficient in (False, True):
        model = MiniChineseGPT(replace(cfg, use_sdpa=efficient, dropout=0.0)).to(device).eval()
        ids = torch.randint(cfg.vocab_size, (C.TEST_BATCH_SIZE, C.TEST_SEQ_LENGTH), device=device)
        changed = ids.clone()
        middle = C.TEST_SEQ_LENGTH // 2
        changed[:, middle:] = (changed[:, middle:] + 1) % cfg.vocab_size
        with torch.no_grad():
            original, _ = model(ids)
            modified, _ = model(changed)
        torch.testing.assert_close(original[:, :middle], modified[:, :middle], rtol=1e-4, atol=1e-5)
    # 两条注意力路径在相同权重、关闭 dropout 时应给出相同结果。
    reference = CausalSelfAttention(replace(cfg, use_sdpa=False, dropout=0.0)).to(device).eval()
    efficient = CausalSelfAttention(replace(cfg, use_sdpa=True, dropout=0.0)).to(device).eval()
    efficient.load_state_dict(reference.state_dict())
    x = torch.randn(C.TEST_BATCH_SIZE, C.TEST_SEQ_LENGTH, cfg.d_model, device=device)
    with torch.no_grad():
        torch.testing.assert_close(reference(x), efficient(x), rtol=1e-4, atol=1e-5)
    print("通过：手写/高效注意力的因果性和数值一致性")


def check_update_and_save(cfg, device):
    """真实前向、反向、AdamW 更新，并恢复包含优化器及 RNG 的完整状态。"""
    seed_everything(C.SEED)
    model = MiniChineseGPT(cfg).to(device)
    optimizer = make_optimizer(model)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and C.USE_FP16)
    ids = torch.randint(cfg.vocab_size, (C.TEST_BATCH_SIZE, C.TEST_SEQ_LENGTH + 1), device=device)
    x, y = ids[:, :-1], ids[:, 1:]
    before = model.embedding.token.weight.detach().clone()
    losses = []
    for _ in range(C.TEST_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            logits, loss = model(x, y)
        assert logits.shape == (C.TEST_BATCH_SIZE, C.TEST_SEQ_LENGTH, cfg.vocab_size)
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
        # 测试明确要求本次更新成功；不把 GradScaler 跳过更新当作通过。
        assert torch.isfinite(norm), "测试梯度出现 NaN / Inf"
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    assert not torch.equal(before, model.embedding.token.weight.detach()), "参数没有更新"
    assert model.lm_head.weight is model.embedding.token.weight
    model.eval()
    with torch.no_grad():
        expected, _ = model(x)
    with tempfile.TemporaryDirectory(prefix="minigpt_weights_") as directory:
        target = Path(directory) / "roundtrip.pt"
        atomic_save({"model": model.state_dict(), "config": cfg.to_dict(),
                     "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}, target)
        state = torch.load(target, map_location="cpu", weights_only=True)
        restored = MiniChineseGPT(C.ModelConfig(**state["config"])).to(device)
        restored.load_state_dict(state["model"])
        restored_optimizer = make_optimizer(restored)
        restored_optimizer.load_state_dict(state["optimizer"])
        restored_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and C.USE_FP16)
        restored_scaler.load_state_dict(state["scaler"])
        restored.eval()
        with torch.no_grad():
            actual, _ = restored(x)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        assert len(restored_optimizer.state) == len(optimizer.state)
        # 再做同一轮更新，检查恢复的动量/缩放器确实继续相同轨迹。
        for current, opt, amp in ((model, optimizer, scaler), (restored, restored_optimizer, restored_scaler)):
            current.eval()  # 关闭 dropout，让两次比较使用完全相同的计算。
            opt.zero_grad(set_to_none=True)
            with autocast_context(device):
                _, continuation_loss = current(x, y)
            amp.scale(continuation_loss).backward()
            amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(current.parameters(), C.MAX_GRAD_NORM)
            amp.step(opt)
            amp.update()
        torch.testing.assert_close(model.embedding.token.weight, restored.embedding.token.weight, rtol=1e-5, atol=1e-6)
    print(f"通过：{device} 前向/反向/更新/保存/加载/优化器续训；真实 Loss={losses}")
    return losses


def check_accumulation(cfg):
    """把一批拆成两份并平均 Loss，梯度应与整批反向传播一致。"""
    cfg = replace(cfg, dropout=0.0, use_sdpa=False)
    full, accumulated = MiniChineseGPT(cfg), MiniChineseGPT(cfg)
    accumulated.load_state_dict(full.state_dict())
    ids = torch.randint(cfg.vocab_size, (2, C.TEST_SEQ_LENGTH + 1))
    x, y = ids[:, :-1], ids[:, 1:]
    full(x, y)[1].backward()
    for i in range(2):
        (accumulated(x[i:i + 1], y[i:i + 1])[1] / 2).backward()
    for left, right in zip(full.parameters(), accumulated.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=1e-4, atol=1e-6)
    print("通过：梯度累积等价于相同有效批量的平均梯度")


def check_rng_restore():
    """恢复采样、CPU/CUDA 随机状态，确保保存/恢复函数可实际工作。"""
    from train import rng_state
    rng = random.Random(C.SEED)
    state = rng_state(rng)
    expected = (rng.random(), random.random(), torch.rand(3))
    expected_cuda = torch.rand(3, device="cuda") if torch.cuda.is_available() else None
    restore_rng(state, rng)
    actual = (rng.random(), random.random(), torch.rand(3))
    assert expected[:2] == actual[:2]
    torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)
    if expected_cuda is not None:
        torch.testing.assert_close(expected_cuda, torch.rand(3, device="cuda"), rtol=0, atol=0)
    print("通过：随机状态恢复")


def check_sampling():
    """Top-k=1 时只能选最大分数；Top-p 很小时也至少保留一个词。"""
    logits = torch.tensor([[1.0, 5.0, -2.0]])
    assert sample_token(logits, 1.0, 1, 1.0).item() == 1
    assert sample_token(logits, 1.0, 0, 0.01).item() == 1
    for args in ((0.0, 0, 1.0), (1.0, -1, 1.0), (1.0, 0, 0.0)):
        try:
            sample_token(logits, *args)
        except ValueError:
            pass
        else:
            raise AssertionError("非法采样参数没有被拒绝")
    print("通过：Temperature / Top-k / Top-p 采样")


def check_data_pipeline(device):
    """用真实词表和缓存检查取样、下一词标签、验证及完整训练 checkpoint。"""
    if not (C.CACHE_DIR / "meta.json").exists():
        print("尚未准备数据：跳过语料集成测试；先运行 tokenizer_train.py 和 prepare_data.py。")
        return None
    from tokenizer_train import load_tokenizer, test_tokenizer
    meta = load_cache_meta()
    tokenizer = load_tokenizer(check_training_data=True)
    test_tokenizer(tokenizer)
    cfg = small_config(tokenizer.get_vocab_size())
    train_data = TokenDataset("train", C.TEST_SEQ_LENGTH)
    val_data = TokenDataset("val", C.TEST_SEQ_LENGTH)
    rng = random.Random(C.SEED)
    x, y = train_data.batch(C.TEST_BATCH_SIZE, rng, device)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert x.min() >= 0 and x.max() < cfg.vocab_size and y.max() < cfg.vocab_size
    model = MiniChineseGPT(cfg).to(device)
    optimizer = make_optimizer(model)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and C.USE_FP16)
    val_loss = evaluate_loss(model, val_data, device, max_batches=2)
    assert math_isfinite(val_loss)
    with tempfile.TemporaryDirectory(prefix="minigpt_checkpoint_") as directory:
        target = Path(directory) / "checkpoint.pt"
        payload = checkpoint_payload(model, optimizer, scaler, 0, val_loss, meta, rng, "smoke_only")
        atomic_save(payload, target)
        restored = load_checkpoint(target)
        assert restored["data_meta"] == meta and restored["model_config"] == cfg.to_dict()
        restore_rng(restored["rng"], rng)
    generated = generate_text(model, tokenizer, C.COMPARISON_PROMPTS[0], device,
                              max_new_tokens=min(8, C.COMPARISON_NEW_TOKENS))
    assert isinstance(generated, str)
    print(f"通过：真实数据/Tokenizer/验证/checkpoint/自回归生成；随机模型验证 Loss={val_loss:.4f}")
    print("未训练随机模型的真实输出（无质量保证）：", repr(generated))
    return {"vocab_size": cfg.vocab_size, "validation_loss": val_loss, "generated": generated}


def math_isfinite(value):
    """使用标准库检查汇总后的浮点结果。"""
    import math
    return math.isfinite(value)


def small_config(vocab_size=C.TEST_SMALL_VOCAB):
    """只有少量更新的测试结构；正式模型的结构参数不因此改变。"""
    return C.ModelConfig(vocab_size=vocab_size, d_model=C.TEST_SMALL_D_MODEL,
                         n_layers=C.TEST_SMALL_LAYERS, n_heads=C.TEST_SMALL_HEADS,
                         d_ff=C.TEST_SMALL_D_FF, max_seq_len=C.TEST_SMALL_MAX_SEQ)


def check_sft():
    """运行独立的 CPU 问答测试，无需已训练的模型或用户的问答资料。"""
    import unittest
    from test_sft import SFTTests

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SFTTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise AssertionError("问答微调测试未全部通过，请检查上方日志")
    print(f"通过：{result.testsRun} 项问答测试，覆盖标签、梯度、损失统计和单轮生成")
    return {"passed": True, "tests_run": result.testsRun}


def main():
    """先验证完整默认模型，再以小结构覆盖数值、恢复、采样和数据流程。"""
    torch.set_num_threads(C.TEST_THREADS)
    seed_everything(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("CUDA 不可用：仅在 CPU 执行少量正确性测试，不启动正式预训练。")
    model = MiniChineseGPT(C.ModelConfig()).to(device)
    default_count = model.parameter_count()
    ids = torch.randint(C.VOCAB_SIZE, (C.TEST_BATCH_SIZE, C.TEST_SEQ_LENGTH + 1), device=device)
    optimizer = make_optimizer(model)
    before = model.embedding.token.weight[0].detach().clone()
    logits, loss = model(ids[:, :-1], ids[:, 1:])
    assert logits.shape == (C.TEST_BATCH_SIZE, C.TEST_SEQ_LENGTH, C.VOCAB_SIZE)
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
    assert torch.isfinite(norm)
    optimizer.step()
    assert not torch.equal(before, model.embedding.token.weight[0].detach())
    print(f"完整默认模型通过：参数量 {default_count:,}；logits {tuple(logits.shape)}；前向/反向/参数更新成功")
    del model, optimizer, logits, loss
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cfg = small_config()
    check_causality(cfg, device)
    check_accumulation(cfg)
    check_rng_restore()
    check_sampling()
    losses = check_update_and_save(cfg, device)
    if device.type == "cuda":
        check_update_and_save(cfg, torch.device("cpu"))
    integration = check_data_pipeline(device)
    sft_result = check_sft()
    result = {"device": str(device), "cuda_available": torch.cuda.is_available(),
              "default_parameter_count": default_count, "test_losses": losses,
              "integration": integration, "sft": sft_result, "passed": True, "formal_training_started": False}
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    (C.LOG_DIR / "smoke_test.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("全部已执行测试通过。测试临时权重已清理，没有创建可冒充正式训练的 best.pt。")


if __name__ == "__main__":
    C.setup_console()
    from gui_common import project_lock
    with project_lock():
        main()
