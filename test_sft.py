"""CPU 数值测试。只在临时目录中创建测试词表和问答集，无须预训练权重。"""

import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

import config as C
from generate import generate_stream, generate_text
from gpt import MiniChineseGPT
from prepare_data import iter_documents
from sft import (
    SFTDataset,
    build_cache,
    encode_pair,
    format_prompt,
    load_sft_meta,
    read_pairs,
    task_of,
)
from train import evaluate_loss


class SFTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        tokenizer = Tokenizer(models.BPE(unk_token=C.UNK_TOKEN))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(
            ["问：甲\n答：你好", "问：乙\n答：你好呀", "语言模型", "甲乙丙丁", "abcd 123"],
            trainers.BpeTrainer(
                vocab_size=300,
                special_tokens=list(C.SPECIAL_TOKENS),
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                show_progress=False,
            ),
        )
        cls.tokenizer = tokenizer
        cls.device = torch.device("cpu")
        cls.cfg = C.ModelConfig(
            vocab_size=tokenizer.get_vocab_size(),
            d_model=24,
            d_ff=64,
            n_layers=1,
            n_heads=3,
            max_seq_len=128,
            dropout=0,
            use_sdpa=False,
        )

    def setUp(self):
        torch.manual_seed(123)
        directory = tempfile.TemporaryDirectory(prefix="mini_sft_unit_")
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        (self.folder / "raw").mkdir()
        self.cache = self.folder / "cache"
        self.tokenizer.save(str(self.folder / "tokenizer.json"))
        self.file = self.folder / "raw" / "问答.jsonl"

    def build(self, rows):
        with self.file.open("w", encoding="utf-8-sig") as out:
            for q, a in rows:
                out.write(json.dumps({"instruction": q, "response": a}, ensure_ascii=False) + "\n")
        return build_cache(self.folder, [self.file], 128, seed=123, val_fraction=0.1)

    def test_parse_and_reject_bad_rows(self):
        self.file.write_text(
            '{"instruction":"请翻译","input":"你好","response":"Hello"}\n', encoding="utf-8"
        )
        self.assertEqual(next(read_pairs([self.file]))[2:], ("请翻译\n你好", "Hello"))
        with self.assertRaisesRegex(ValueError, "问答微调 SFT"):
            list(iter_documents([self.file], {"lines": 0}))
        txt = self.file.with_suffix(".txt")
        txt.write_text("一加一\t二\n", encoding="utf-8")
        self.assertEqual(next(read_pairs([txt]))[2:], ("一加一", "二"))
        for line in (
            "{}",
            "[]",
            "{invalid}",
            '{"instruction":"x","response":" "}',
            '{"instruction":1,"response":"a"}',
            '{"instruction":"[EOS]","response":"x"}',
        ):
            self.file.write_text("\n" + line, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "第 2 行"):
                list(read_pairs([self.file]))
        with self.assertRaisesRegex(ValueError, "超过底座上限"):
            encode_pair(self.tokenizer, "甲", "一个很长的回答", 3)
        with self.assertRaisesRegex(ValueError, "两个不同的问题"):
            self.build([("问题", "一"), ("问题", "二")])

    def test_dedup_split_isolation_and_fingerprints(self):
        meta = self.build([("甲", "短"), ("甲", "短"), ("甲", "长一点"), ("乙", "二"), ("丙", "三")])
        self.assertEqual(meta["duplicates"], 1)
        self.assertEqual(meta["questions"], 3)
        self.assertEqual(meta, load_sft_meta(self.folder))
        questions = {}
        for split in ("train", "val"):
            data = SFTDataset(split, meta, self.cache)
            questions[split] = {
                self.tokenizer.decode(data.tokens[int(i) : int(i + p)].tolist()) for i, p, _ in data.index
            }
            del data
        self.assertFalse(questions["train"] & questions["val"])
        self.assertEqual(len(questions["val"]), 1)
        token = self.folder / "wrong_tokenizer.json"
        token.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Tokenizer"):
            load_sft_meta(self.folder, token)
        with (self.cache / "val.idx").open("ab") as f:
            f.write(b"0")
        with self.assertRaisesRegex(ValueError, "缓存损坏"):
            load_sft_meta(self.folder)

    def test_labels_first_answer_eos_padding_and_gradients(self):
        meta = self.build([("甲", "a"), ("乙", "abcd 123"), ("丙", "不一样的长回答")])
        data = SFTDataset("train", meta, self.cache)
        x, y = data.collate([0, 1], self.device)
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(x.dtype, torch.long)
        self.assertTrue((x == meta["pad_id"]).any())
        for b in range(2):
            start, prefix, length = map(int, data.index[b])
            ids = data.tokens[start : start + length].tolist()
            self.assertEqual(x[b, : length - 1].tolist(), ids[:-1])
            self.assertTrue(torch.all(y[b, : prefix - 1] == C.IGNORE_INDEX))
            self.assertEqual(y[b, prefix - 1 : length - 1].tolist(), ids[prefix:])
            self.assertEqual(y[b, length - 2].item(), meta["eos_id"])
            self.assertTrue(torch.all(y[b, length - 1 :] == C.IGNORE_INDEX))
            self.assertTrue(torch.all(x[b, length - 1 :] == meta["pad_id"]))
        model = MiniChineseGPT(self.cfg)
        logits, loss = model(x, y)
        logits.retain_grad()
        active = y != C.IGNORE_INDEX
        self.assertEqual(int(active.sum()), meta["splits"]["train"]["supervised_tokens"])
        reference = torch.nn.functional.cross_entropy(logits[active], y[active])
        torch.testing.assert_close(loss, reference)
        loss.backward()
        self.assertEqual(torch.count_nonzero(logits.grad[~active]).item(), 0)
        self.assertTrue((logits.grad[active].abs().sum(-1) > 0).all())
        # 问题本身没有目标损失，但模型仍能通过因果注意力利用它。
        self.assertGreater(model.blocks[0].attention.qkv.weight.grad.norm().item(), 0)
        del data

    def test_weighted_gradient_and_ppl_denominator(self):
        meta = self.build([("甲", "一"), ("乙", "不同的长回答"), ("丙", "abcd 123"), ("丁", "二三")])
        data = SFTDataset("train", meta, self.cache)
        full = MiniChineseGPT(self.cfg)
        accumulated = copy.deepcopy(full)
        n = len(data.index)
        x, y = data.collate(list(range(n)), self.device)
        reference_loss = full(x, y)[1]
        reference_loss.backward()
        rng = random.Random(1)
        with patch.object(rng, "randrange", side_effect=range(n)):
            weights = []
            for a, b, w in data.accumulation_batches(1, n, rng, self.device):
                weights.append(w)
                (accumulated(a, b)[1] * w).backward()
        self.assertAlmostEqual(sum(weights), 1)
        self.assertGreater(len(set(weights)), 1)
        for a, b in zip(full.parameters(), accumulated.parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-6)
        for bs in (1, 2, n):
            with patch.object(C, "EVAL_BATCH_SIZE", bs):
                loss, count = evaluate_loss(full, data, self.device, None, return_tokens=True)
            self.assertEqual(count, int((y != C.IGNORE_INDEX).sum()))
            self.assertAlmostEqual(loss, reference_loss.item(), places=5)
            self.assertTrue(full.training)
        del data

    def test_inference_prompt_template_and_short_answer(self):
        """固定分数只验证提示和停止逻辑，不能用于衡量模型质量。"""
        tokenizer = self.tokenizer
        ids, prefix = encode_pair(tokenizer, "甲", "a", 128)
        self.assertEqual(ids[:prefix], tokenizer.encode(format_prompt("甲")).ids)
        self.assertEqual(task_of({"format_version": 1}), "pretrain")
        with self.assertRaises(ValueError):
            task_of({"task": "sft", "prompt_template": "unknown"})
        model = MiniChineseGPT(self.cfg)
        model.task = "sft"
        seen = []

        def fixed(x):
            seen.append(x[0].tolist())
            logits = torch.full((*x.shape, self.cfg.vocab_size), -50.0)
            logits[..., tokenizer.token_to_id("a")] = 30.0
            if x.size(1) > prefix:
                logits[..., tokenizer.token_to_id(C.EOS_TOKEN)] = 40.0
            return logits, None

        with patch.object(model, "forward", side_effect=fixed):
            result = list(
                generate_stream(model, tokenizer, "甲", self.device, 12, top_k=1, require_visible=True)
            )
            self.assertEqual(result, ["a", "a"])
            self.assertEqual(seen[0], ids[:prefix])
            self.assertEqual(generate_text(model, tokenizer, "甲", self.device, top_k=1), "a")
            with self.assertRaisesRegex(ValueError, "缩短问题"):
                generate_text(model, tokenizer, "太长了" * 300, self.device)
        model.task = "pretrain"
        self.assertEqual(generate_text(model, tokenizer, "今天天气", self.device, 0), "今天天气")

    def test_tiny_model_can_learn_distinct_answers(self):
        """故意记住两条训练样本，检查训练标签、模板和 EOS 真的能配合生成。"""
        meta = self.build([("甲", "a"), ("乙", "b"), ("丙", "c")])
        data = SFTDataset("train", meta, self.cache)
        x, y = data.collate([0, 1], self.device)
        model = MiniChineseGPT(self.cfg)
        model.task = "sft"
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.0)
        first = model(x, y)[1].item()
        for _ in range(80):
            optimizer.zero_grad(set_to_none=True)
            loss = model(x, y)[1]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if loss.item() < 0.01:
                break
        self.assertLess(model(x, y)[1].item(), first * 0.1)
        for start, prefix, length in data.index.tolist():
            ids = data.tokens[start : start + length].tolist()
            question = self.tokenizer.decode(ids[:prefix]).removeprefix("问：").removesuffix("\n答：")
            answer = self.tokenizer.decode(ids[prefix:])
            result = generate_text(model, self.tokenizer, question, self.device, 6, top_k=1)
            self.assertEqual(result, answer)
        del data


if __name__ == "__main__":
    C.setup_console()
    unittest.main(verbosity=2)
