# MiniChineseGPT

一个从零实现的中文 Decoder-only Transformer 练习项目。仓库包含分词、语料预处理、预训练、问答微调（SFT）、评估及文本生成的代码，也提供 Windows 桌面入口。

## 实现范围

- Byte-level BPE：训练分词器，构建训练和验证数据。
- GPT：因果自注意力、前馈层、残差连接与权重共享。默认配置为 8 层、288 隐藏维度、6 个注意力头、8,000 词表，约 1,037 万参数；实际数量取决于运行配置。
- 预训练：下一 Token 预测，AdamW、梯度累积、定期验证及保存点。
- 问答微调：从自己的基础权重开始训练，计算损失时排除问题和填充 Token。验证 Loss/PPL 与回答质量应分别评估。

## 在 Windows 上运行

在项目根目录用 Python 创建虚拟环境。环境检查按项目配置安装或检查依赖，正式预训练需要可用的 NVIDIA CUDA；推理可按配置选择 CPU。

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe check_env.py
.\.venv\Scripts\python.exe test_model.py
.\.venv\Scripts\python.exe gui.py
```

命令行训练：将自有或获授权的 TXT / JSONL 语料放入 `data/raw/`，依次运行 `tokenizer_train.py`、`prepare_data.py`、`train.py`。已有基础权重后可用 `sft.py --help` 查看问答微调参数，再用 `evaluate.py` 或 `generate.py` 载入自己的保存点。

结构、训练流程与微调细节见 [docs](docs/)。这是源码发布，不含语料、模型权重、训练日志或实际跑分，也不承诺开箱即可问答。
