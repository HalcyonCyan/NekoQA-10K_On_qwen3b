# Qwen2.5-3B Neko-Math Assistant 🐱‍👓

本仓库提供基于 **Qwen2.5-3B-Instruct** 微调得到的「猫娘风格数学助手」LoRA 模型，以及一个可以直接运行的对话脚本 `chat.py`，用于在本地 GPU 上进行中文对话。

**特别感谢chatGPT，deepseek**

使用[开源猫娘训练集](https://github.com/yw2official/NekoQA-10K)中的json文件，但进行了人工（和ai辅助）的修改

引用了ZHIHU preprint ZHIHU[顶刊文献](https://zhuanlan.zhihu.com/p/1934983798233231689)，在我~~~不~~~知道md引用格式的情况下，直接写在开头

@article{nekoqa2025,
  title={NekoQA-10K: A Catgirl Dialogue Dataset and NekoBench Evaluation},
  author={MindsRiverPonder},
  journal={ZHIHU preprint ZHIHU:2508.22},
  year={2025}
}
---

## 目录结构

目录结构类似：

```text
project_root/
├─ chat.py                     # 推理脚本（本仓库提供）
├─ qwen_neko_outputs/    # LoRA checkpoint 目录
│       ├─ adapter_config.json  #需要修改路径
│       ├─ adapter_model.safetensors
│       ├─ tokenizer.json
│       ├─ tokenizer_config.json
│       ├─ vocab.json
│       ├─ merges.txt
│       ├─ special_tokens_map.json
│       ├─ added_tokens.json
│       ├─ chat_template.jinja
│       ├─ trainer_state.json
│       ├─ training_args.bin
│       ├─ optimizer.pt
│       ├─ scheduler.pt
│       └─ rng_state.pth
└─ Qwen2.5-3B-Instruct/        # 基座模型目录（从 HuggingFace 或本地拷贝）
    ├─ config.json
    ├─ model-00001-of-000xx.safetensors
    ├─ tokenizer.json
    └─ ...
````



---

## 环境准备

### 1. 创建 Conda 环境（推荐）

```bash
conda create -n qwen_neko python=3.10 -y
conda activate qwen_neko
```

### 2. 安装 PyTorch

如果有 NVIDIA GPU，建议安装 GPU 版 PyTorch（以 CUDA 12.1/12.8 为例，可根据官方文档调整）：

```bash
# 示例（按官方说明选择对应命令）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

如果只用 CPU（不推荐，推理会很慢）：

```bash
pip install torch torchvision torchaudio
```

### 3. 安装其它依赖

```bash
pip install unsloth transformers accelerate sentencepiece huggingface_hub
```

---

## 快速开始

### 1. 确保模型文件就位

* 下载 **Qwen2.5-3B-Instruct** 到本地
* 将本项目中的 LoRA 目录 `qwen_neko_outputs` 放到同一根目录下。

### 2. 检查 `adapter_config.json`

打开 `qwen_neko_outputsadapter_config.json`，确认里面有类似字段：

```json
{
  "base_model_name_or_path": "/root/yours/Qwen2.5-3B-Instruct",
  ...
}
```

如果你在 Windows 上，可以写成：

```json
{
  "base_model_name_or_path": "C:/Users/你的用户名/Qwen2.5-3B-Instruct",
  ...
}
```

路径只要是本机能访问到的就行。



在终端中（Linux 示例）：

```bash
conda activate qwen_neko
cd /path/to/project_root

python chat.py
```

看到类似输出：

```text
🦥 Unsloth Zoo will now patch everything to make training faster!
==((====))==  Unsloth 2025.xx.xx: Fast Qwen2 patching. ...
已加载 qwen_neko_outputs，输入 q / quit / exit 退出。
你：
```

就表示模型已成功加载，可以开始聊天：

```text
你：请用猫娘的口吻给我讲一下极限的 ε-δ 定义喵~
模型：...
```

输入 `q` / `quit` / `exit` 即可退出。

---

## Linux / Windows 路径说明

* 在 Linux 中，路径示例：

  * 基座：`/root/yours/Qwen2.5-3B-Instruct`
  * LoRA：`/root/yours/qwen_neko_outputs/`
* 在 Windows 中，建议用 **正斜杠** 或原始字符串：

  * 基座：`"C:/Users/Qwen2.5-3B-Instruct"`
  * LoRA：`r"C:/Users/qwen_neko_outputs/checkpoint-1500"`

只要 `adapter_config.json` 的 `base_model_name_or_path` 和 `chat.py` 中的 `MODEL_DIR` 都指向正确位置，就可以跨平台使用。




## 常见问题

### 1. 提示缺少 `attention_mask` 的 warning？

这是 transformers 在提醒：`pad_token_id` == `eos_token_id` 时无法自动推断 `attention_mask`。
在当前纯对话场景且无 padding 时，这个 warning 对结果影响不大，可以忽略。
如果想彻底消除 warning，可以在 `generate` 时显式传入：

```python
attention_mask = torch.ones_like(inputs)
output_ids = model.generate(
    input_ids=inputs,
    attention_mask=attention_mask,
    ...



