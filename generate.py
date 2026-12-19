"""自回归采样。预训练模型续写原文，问答模型自动拼提示并仅返回回答。"""
from pathlib import Path

import torch

import config as C
from gpt import MiniChineseGPT
from sft import format_prompt, task_of
from tokenizer_train import load_tokenizer
from train import autocast_context, load_checkpoint


def choose_device():
    """推理可在 CPU 运行；正式预训练的 CUDA 限制在 train.py 中单独执行。"""
    requested = C.GEN_DEVICE
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA 推理但 CUDA 不可用；请运行 check_env.py")
    return device


def load_trained_model(path, device, tokenizer_path=None):
    """权重自带模型结构，词表指纹和实际规模都必须与当前 Tokenizer 一致。"""
    path = Path(path)
    if tokenizer_path is None and (path.parent / "tokenizer.json").is_file():
        tokenizer_path = path.parent / "tokenizer.json"
    state = load_checkpoint(path, tokenizer_path=tokenizer_path)
    tokenizer = load_tokenizer(path=tokenizer_path)
    cfg = C.ModelConfig(**state["model_config"])
    if cfg.vocab_size != tokenizer.get_vocab_size():
        raise ValueError("权重词表与 Tokenizer 规模不一致")
    model = MiniChineseGPT(cfg)
    model.task = task_of(state)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    return model, tokenizer, state


def sample_token(logits, temperature, top_k, top_p, forbidden_ids=(), generator=None):
    """Temperature 控制随机程度；Top-k / Top-p 剔除低概率候选。"""
    if temperature <= 0 or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("temperature 应大于 0，top_k 不小于 0，top_p 在 (0,1] 内")
    scores = logits.float().clone() / temperature
    if not torch.isfinite(scores).all():
        raise FloatingPointError("生成 logits 出现 NaN / Inf")
    if forbidden_ids:
        scores[..., list(forbidden_ids)] = float("-inf")
    if top_k > 0:
        threshold = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < threshold, float("-inf"))
    if top_p < 1:
        sorted_scores, order = torch.sort(scores, dim=-1, descending=True)
        cumulative = torch.softmax(sorted_scores, dim=-1).cumsum(dim=-1)
        remove = cumulative > top_p
        # 保留让累计概率首次超过阈值的那个词，并至少留下第一个候选。
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        original_order_remove = torch.zeros_like(remove).scatter(-1, order, remove)
        scores = scores.masked_fill(original_order_remove, float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)
    if not torch.isfinite(probabilities).all() or (probabilities.sum(-1) <= 0).any():
        raise FloatingPointError("采样概率无效；请检查模型和采样参数")
    return torch.multinomial(probabilities, num_samples=1, generator=generator)


def generate_text(model, tokenizer, prompt, device, max_new_tokens=C.GEN_MAX_NEW_TOKENS,
                  temperature=C.GEN_TEMPERATURE, top_k=C.GEN_TOP_K, top_p=C.GEN_TOP_P):
    """命令行、评估和 GUI 共享同一套提示模板及采样实现。"""
    result = "" if getattr(model, "task", "pretrain") == "sft" else prompt
    for result in generate_stream(model, tokenizer, prompt, device, max_new_tokens,
                                  temperature, top_k, top_p):
        pass
    return result


def generate_stream(model, tokenizer, prompt, device, max_new_tokens=C.GEN_MAX_NEW_TOKENS,
                    temperature=C.GEN_TEMPERATURE, top_k=C.GEN_TOP_K, top_p=C.GEN_TOP_P,
                    stop_event=None, generator=None, completion_only=False,min_new_tokens=0,require_visible=False):
    """逐步返回当前生成结果，SFT 以单轮提示输入，允许短回答自然结束。"""
    if not isinstance(max_new_tokens, int) or not 0 <= max_new_tokens <= 4096:
        raise ValueError("最大生成 Token 数应为 0..4096 的整数")
    if not isinstance(min_new_tokens,int) or not 0<=min_new_tokens<=max_new_tokens:
        raise ValueError('最少生成 Token 数必须介于 0 与最大新增 Token 数之间')
    is_sft = getattr(model, "task", "pretrain") == "sft"
    if is_sft:
        prompt = format_prompt(prompt)
        completion_only = True
    ids = tokenizer.encode(prompt).ids or [tokenizer.token_to_id(C.EOS_TOKEN)]
    if is_sft and len(ids) > model.cfg.max_seq_len:
        raise ValueError(f"问题含模板共 {len(ids)} 个 Token，超过上限 {model.cfg.max_seq_len}，请缩短问题")
    all_ids = torch.tensor([ids], dtype=torch.long, device=device)
    start = len(ids)
    forbidden = tuple(tokenizer.token_to_id(t) for t in (C.PAD_TOKEN, C.UNK_TOKEN, C.BOS_TOKEN))
    eos_id = tokenizer.token_to_id(C.EOS_TOKEN)
    whitespace = tuple(i for i in range(tokenizer.get_vocab_size()) if tokenizer.decode([i]).isspace()) if require_visible else ()
    completion = ''
    model.eval()
    for index in range(max_new_tokens):
        if stop_event is not None and stop_event.is_set():
            break
        # 推理上下文不跨越 yield，兼容 GUI 逐次调度生成器的线程方式。
        with torch.inference_mode(), autocast_context(device):
            logits, _ = model(all_ids[:, -model.cfg.max_seq_len:])
            blocked = forbidden
            visible_so_far = bool(completion.replace('\ufffd','').strip())
            if index<min_new_tokens or (require_visible and not visible_so_far):blocked += (eos_id,)
            if require_visible and not visible_so_far:blocked += whitespace
            next_id = sample_token(logits[:, -1, :], temperature, top_k, top_p, blocked, generator)
            all_ids = torch.cat((all_ids, next_id), dim=1)
        completion = tokenizer.decode(all_ids[0,start:].tolist(),skip_special_tokens=True)
        yield completion if completion_only else tokenizer.decode(all_ids[0].tolist(), skip_special_tokens=True)
        if next_id.item() == eos_id:
            break


def main():
    """连续输入中文提示；输入 /exit 或 /quit 结束，不伪造任何生成结果。"""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=C.GENERATE_CHECKPOINT, help="本项目的 .pt 保存点")
    args = parser.parse_args()
    device = choose_device()
    from gui_backend import tokenizer_for, validate_checkpoint
    checkpoint = validate_checkpoint(args.checkpoint.resolve())
    model, tokenizer, state = load_trained_model(checkpoint, device, tokenizer_for(checkpoint))
    print(f"加载自己的权重：step={state['step']}；设备={device}；参数量={model.parameter_count():,}")
    del state
    mode = "单轮问答" if model.task == "sft" else "文本续写"
    print(f"{mode}模式，/exit 退出。采样参数在 config.py 中修改。")
    while True:
        try:
            prompt = input("\n提示词：")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip().lower() in ("/exit", "/quit"):
            break
        try:
            print("生成：", generate_text(model, tokenizer, prompt, device))
        except ValueError as exc:
            print(exc)


if __name__ == "__main__":
    C.setup_console()
    main()
