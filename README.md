# TCM LLM Fine-tuning

面向中医问答场景的大模型 PEFT/LoRA 微调实践项目，包含训练脚本、教学 Notebook、消融实验作图脚本和已导出的实验图表。

## 项目结构

```text
.
├── src/
│   ├── train_distributed.py          # LoRA/QLoRA 分布式微调脚本
│   └── plot_ablation_comparison.py   # 检索与重排消融实验作图脚本
├── notebooks/
│   └── PEFT_medical_finetuning_practice.ipynb
├── examples/
│   └── sample_train_data.json        # instruction/input/output 数据格式示例
├── results/
│   └── figures/                      # 可复现实验图，默认提交 SVG
├── docs/                             # 本地导出文档目录，PDF 不提交
├── data/
│   └── README.md                     # 数据放置说明，本地数据不提交
├── requirements.txt
└── .gitignore
```

## 环境要求

训练脚本使用 8-bit 量化和 LoRA，建议在 Linux + CUDA GPU 环境运行。Windows 环境可用于阅读 Notebook、运行作图脚本，但 `bitsandbytes` 的训练支持有限。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell 可使用：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 数据格式

训练数据应为 JSON 列表，或包含 `data` 字段的 JSON 对象。每条样本包含：

- `instruction`: 用户指令或问题，必填
- `input`: 可选补充输入，可为空字符串
- `output`: 标准答案，必填

示例见 `examples/sample_train_data.json`。真实训练数据、缓存数据、模型权重和输出 checkpoint 默认不提交到 GitHub。

## 训练

单机单卡示例：

```bash
python src/train_distributed.py \
  --model_path /path/to/Qwen2.5-7B-Instruct \
  --json_file_path data/private/train.json \
  --output_dir outputs/qwen-tcm-lora \
  --save_directory data/processed/train_data_distribute \
  --max_length 1024 \
  --batch_size 2 \
  --gradient_accumulation_steps 8 \
  --train_epochs 3
```

多卡示例：

```bash
torchrun --nproc_per_node 2 src/train_distributed.py \
  --model_path /path/to/Qwen2.5-7B-Instruct \
  --json_file_path data/private/train.json \
  --output_dir outputs/qwen-tcm-lora
```

训练完成后，最终 LoRA 模型和 tokenizer 会保存到：

```text
outputs/qwen-tcm-lora/final_model/
```

## 消融实验图

重新生成 `results/figures/ablation_comparison.{svg,pdf,png}`：

```bash
python src/plot_ablation_comparison.py
```

如需额外生成期刊投稿常用的 TIFF：

```bash
python src/plot_ablation_comparison.py --with-tiff
```

## 发布注意

- `data/private/` 中的本地数据不会提交。
- 模型权重、训练 checkpoint、TensorBoard 日志、缓存目录和可再生成的二进制导出文件不会提交。
- 本仓库未包含模型权重和原始训练集；复现实验需要自行准备符合格式的数据和可访问的基础模型。
- 当前未指定开源许可证；如需公开复用代码，建议后续补充 LICENSE。
