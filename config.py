"""MiniChineseGPT 的全部可调参数；在 PyCharm 中选择 .venv/Scripts/python.exe。

桌面入口为 gui.py。命令行预训练顺序为 tokenizer_train → prepare_data → test_model
→ train。预训练文本放入 data/raw/。问答微调通过窗口单独导入，或运行 sft.py --help。
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
CACHE_DIR = DATA_DIR / "cache"
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"
CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"
CHECKPOINT_PATH = CHECKPOINT_DIR / "latest.pt"
BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "best.pt"
EVALUATE_CHECKPOINT = BEST_CHECKPOINT_PATH
GENERATE_CHECKPOINT = BEST_CHECKPOINT_PATH

# 安装只发生在项目 .venv 中。固定已验证 API 的官方版本，不安装 CUDA Toolkit。
# 官方构建表：https://pytorch.org/get-started/previous-versions/#v271
TORCH_VERSION = "2.7.1"
CUDA_BUILD_NEW = "cu126"
CUDA_BUILD_FALLBACK = "cu118"
CUDA_NEW_WINDOWS_DRIVER = (560, 76)  # 保守选择 CUDA 12.6 原生驱动门槛。
CUDA_NEW_LINUX_DRIVER = (560, 28)
CUDA_11_MIN_WINDOWS_DRIVER = (452, 39)
CUDA_11_MIN_LINUX_DRIVER = (450, 80)
AUTO_INSTALL = True
PIP_TIMEOUT = 60
PIP_RETRIES = 1
PIP_TOTAL_TIMEOUT = 1800
PIP_NO_CACHE = True
PYPI_INDEX = "https://pypi.org/simple"
EXTRA_DEPENDENCIES = ("numpy>=1.26,<3", "tokenizers>=0.21,<0.23", "matplotlib>=3.8,<4")

VOCAB_SIZE = 8000
D_MODEL = 288
N_LAYERS = 8
N_HEADS = 6
D_FF = 1152
MAX_SEQ_LEN = 256
DROPOUT = 0.1
TIE_EMBEDDINGS = True
LAYERNORM_EPS = 1e-5
INIT_STD = 0.02
USE_SDPA = True

MICRO_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 8
SEQ_LENGTH = 128
LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.1
ADAM_BETAS = (0.9, 0.95)
ADAM_EPS = 1e-8
MAX_STEPS = 3000
WARMUP_STEPS = 100
MAX_GRAD_NORM = 1.0
SEED = 42
USE_FP16 = True
LOG_INTERVAL = 10
EVAL_INTERVAL = 100
SAVE_INTERVAL = 100
EVAL_BATCHES = 20
EVAL_BATCH_SIZE = 4
EVALUATE_MAX_BATCHES = None  # None 表示独立评估遍历整个验证集。
IGNORE_INDEX = -100  # 指令微调中，问题和右侧补齐位置的标签使用此值。
# 只在新建问答微调实验时应用，预训练及严格续训保留各自的参数。
SFT_DEFAULTS = dict(LEARNING_RATE=3e-5, MIN_LEARNING_RATE=3e-6, WEIGHT_DECAY=0.01,
                    MAX_STEPS=100, WARMUP_STEPS=5, SEQ_LENGTH=MAX_SEQ_LEN,
                    MICRO_BATCH_SIZE=2, GRAD_ACCUM_STEPS=2, EVAL_INTERVAL=10,
                    SAVE_INTERVAL=10, RESUME_TRAINING=False)
SFT_COMPARISON_PROMPTS = ("你好", "什么是学习率？", "请介绍春天。")
MAX_SKIPPED_UPDATES = 8  # FP16 溢出时降缩放倍率，连续失败则停止。
RESUME_TRAINING = True
TRAIN_ALLOW_DEMO = False  # 仅主动改为 True 才能用教学样例正式训练。
OVERFIT_LOSS_GAP = 0.5  # 启发式提醒，不是严格的过拟合判定。

VALIDATION_FRACTION = 0.1
TEXT_FIELDS = ("text", "content")
TEXT_ENCODING = "utf-8-sig"
CONSOLE_ENCODING = "utf-8"
MIN_TEXT_CHARS = 4
MAX_DOCUMENT_CHARS = 100_000
TOKENIZER_MIN_FREQUENCY = 2
TOKENIZER_BATCH_SIZE = 256
SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[BOS]", "[EOS]")
PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN = SPECIAL_TOKENS
TOKEN_DTYPE = "uint32"  # 内存映射；不把整个语料装入内存。
ALLOW_CREATE_DEMO = True
TOKENIZER_TEST_TEXT = "今天的天气很好，适合学习 Transformer。"

GEN_MAX_NEW_TOKENS = 100
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40
GEN_TOP_P = 0.9
GEN_DEVICE = "auto"  # 推理允许 CPU；正式预训练始终要求 CUDA。
COMPARISON_PROMPTS = ("今天的天气", "学习需要", "小猫走进")
COMPARISON_NEW_TOKENS = 48

TEST_BATCH_SIZE = 2
TEST_SEQ_LENGTH = 16
TEST_STEPS = 2
TEST_THREADS = 2
TEST_SMALL_VOCAB = 384
TEST_SMALL_D_MODEL = 48
TEST_SMALL_LAYERS = 2
TEST_SMALL_HEADS = 3
TEST_SMALL_D_FF = 192
TEST_SMALL_MAX_SEQ = 32


@dataclass
class ModelConfig:
    """保存模型结构；读取权重时使用权重自带的结构，避免配置改动导致误加载。"""
    vocab_size: int = VOCAB_SIZE
    d_model: int = D_MODEL
    n_layers: int = N_LAYERS
    n_heads: int = N_HEADS
    d_ff: int = D_FF
    max_seq_len: int = MAX_SEQ_LEN
    dropout: float = DROPOUT
    tie_embeddings: bool = TIE_EMBEDDINGS
    layernorm_eps: float = LAYERNORM_EPS
    init_std: float = INIT_STD
    use_sdpa: bool = USE_SDPA

    def __post_init__(self):
        """提前发现不合法的维度，避免直到矩阵乘法时才报错。"""
        if min(self.vocab_size, self.d_model, self.n_layers, self.n_heads,
               self.d_ff, self.max_seq_len) < 1:
            raise ValueError("模型维度必须为正整数")
        if self.d_model % self.n_heads:
            raise ValueError("D_MODEL 必须能被 N_HEADS 整除")
        if not 0 <= self.dropout < 1:
            raise ValueError("DROPOUT 必须在 [0, 1) 内")

    def to_dict(self):
        """转为可安全保存到 PyTorch checkpoint 的普通字典。"""
        return asdict(self)


def setup_console():
    """Windows 和 PyCharm 统一按 UTF-8 输出，避免中文/表情测试发生编码异常。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding=CONSOLE_ENCODING, errors="backslashreplace")


if __name__ == "__main__":
    setup_console()
    print("项目目录：", ROOT)
    print("在此文件修改参数。运行顺序见文件顶部注释。")
    print(ModelConfig())
