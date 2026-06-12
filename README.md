# TCM LLM Fine-tuning

面向中医问答场景的大模型 PEFT/LoRA 微调实践项目。仓库提供从数据格式约定、训练数据预处理、LoRA/QLoRA 微调、TensorBoard 监控，到检索重排消融实验图复现的一套轻量流程。

本项目适合用于课程实践、科研原型、领域问答模型微调实验和中医知识问答数据的 SFT 流程验证。仓库不包含原始私有数据、模型权重和训练 checkpoint。

> 注意：本项目仅用于模型微调与自然语言处理研究，不构成医疗建议或临床诊疗系统。涉及真实医疗数据时，应先完成授权、脱敏与合规审查。

## 核心内容

- LoRA/QLoRA 微调脚本：基于 `transformers`、`datasets`、`peft`、`torch`。
- Qwen 类 chat template 适配：支持普通问答 SFT，并可控制 Qwen3 thinking 模式。
- 数据预处理：将 `instruction/input/output` JSON 转换为 Hugging Face Dataset 缓存。
- 分布式训练：支持 `torchrun` 多卡启动，自动处理 `LOCAL_RANK`。
- 训练监控：记录 loss、学习率、进度、batch size 和 GPU 显存到 TensorBoard。
- 早停与验证集：可按比例划分验证集并启用 `EarlyStoppingCallback`。
- 实验图复现：提供混合检索与重排消融结果的 SVG/PDF/PNG 导出脚本。
- 发布安全：私有数据、模型权重、checkpoint、日志和大体积二进制导出默认不提交。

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
│   └── figures/
│       └── ablation_comparison.svg   # 默认提交的可复现实验图
├── data/
│   └── README.md                     # 数据目录说明，本地数据不提交
├── requirements.txt
└── .gitignore
```

本地可存在但不会上传的目录包括：

- `data/private/`: 私有数据或不适合发布的数据。
- `data/raw/`: 原始训练数据。
- `data/processed/`: `datasets.save_to_disk` 生成的缓存。
- `outputs/`: 训练输出、LoRA 权重、checkpoint。
- `runs/`, `logs/`, `tensorboard/`: TensorBoard 与训练日志。

## 技术栈

| 方向 | 组件 |
| --- | --- |
| 基础模型加载 | `transformers.AutoModelForCausalLM`, `AutoTokenizer` |
| 参数高效微调 | `peft.LoraConfig`, `get_peft_model` |
| 低比特训练 | `BitsAndBytesConfig(load_in_8bit=True)` |
| 数据处理 | `datasets.Dataset`, `load_from_disk`, `pandas` |
| 训练框架 | `transformers.Trainer`, `TrainingArguments` |
| 监控 | `torch.utils.tensorboard.SummaryWriter` |
| 作图 | `matplotlib`, `numpy` |

## 环境要求

训练脚本使用 8-bit 量化和 LoRA，建议在 Linux + CUDA GPU 环境运行。Windows 环境适合阅读 Notebook、整理代码和运行作图脚本，但 `bitsandbytes` 的训练支持有限。

建议配置：

- Python 3.10 或 3.11
- CUDA 可用 GPU
- PyTorch 2.1+
- Transformers 4.44+
- PEFT 0.11+

安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 数据格式

训练数据应为 JSON 列表，或包含 `data` 字段的 JSON 对象。每条样本建议包含三个字段：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `instruction` | 是 | 用户问题、任务指令或对话输入 |
| `input` | 否 | 补充上下文，可为空字符串 |
| `output` | 是 | 期望模型学习的标准回答 |

最小示例：

```json
[
  {
    "instruction": "根据中医理论，简要说明风寒感冒的常见表现。",
    "input": "",
    "output": "风寒感冒常见恶寒重、发热轻、无汗、头痛、肢体酸痛、鼻塞流清涕、咳嗽痰稀白、舌苔薄白、脉浮紧等表现。"
  }
]
```

完整示例见 [examples/sample_train_data.json](examples/sample_train_data.json)。

## 数据准备建议

公开发布或多人协作前，建议先完成：

- 去除姓名、手机号、邮箱、地址、身份证号、病历号等直接标识符。
- 删除未授权抓取、版权不清或平台条款不允许再分发的数据。
- 对医学问答加入来源、适用范围和不确定性标注。
- 检查 `output` 是否包含过度确定的诊断或治疗承诺。
- 保留一份数据说明，记录数据来源、清洗规则、样本量和主要风险。

## 快速开始

从仓库根目录运行训练脚本。

单机单卡：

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

单机多卡：

```bash
torchrun --nproc_per_node 2 src/train_distributed.py \
  --model_path /path/to/Qwen2.5-7B-Instruct \
  --json_file_path data/private/train.json \
  --output_dir outputs/qwen-tcm-lora
```

重新生成缓存数据：

```bash
python src/train_distributed.py \
  --model_path /path/to/Qwen2.5-7B-Instruct \
  --json_file_path data/private/train.json \
  --overwrite_cache true
```

训练完成后，最终模型会保存到：

```text
outputs/qwen-tcm-lora/final_model/
```

## 关键参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model_path` | 必填 | 基础模型路径或模型名 |
| `--json_file_path` | 必填 | 训练 JSON 数据路径 |
| `--save_directory` | `./data/processed/train_data_distribute` | 预处理后 Dataset 缓存目录 |
| `--overwrite_cache` | `false` | 是否重新生成缓存数据 |
| `--output_dir` | `./outputs/training` | checkpoint 和最终模型输出目录 |
| `--log_path` | `./logs` | Trainer 日志目录 |
| `--tensorboard_dir` | `./runs/tensorboard` | TensorBoard 事件目录 |
| `--max_length` | `1024` | 最大序列长度 |
| `--enable_thinking` | `false` | Qwen3 thinking 模式开关 |
| `--eval_ratio` | `0.1` | 验证集比例，设为 `0` 可关闭验证和早停 |
| `--early_stopping_patience` | `2` | 验证集 loss 连续不下降的容忍轮数 |
| `--batch_size` | `2` | 每张卡的 batch size |
| `--gradient_accumulation_steps` | `8` | 梯度累积步数 |
| `--learning_rate` | `5e-5` | LoRA 学习率 |
| `--train_epochs` | `3` | 训练轮数 |
| `--max_steps` | `-1` | 大于 0 时按 step 数训练 |
| `--rank` | `8` | LoRA rank |
| `--lora_alpha` | `rank * 2` | LoRA alpha |
| `--lora_dropout` | `0.1` | LoRA dropout |
| `--fp16` | `true` | 是否启用 FP16 |

## LoRA 配置

训练脚本默认针对常见 decoder-only Transformer 模型配置 LoRA，目标模块包括：

```text
q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

如果使用的模型结构不包含这些模块，需要在 [src/train_distributed.py](src/train_distributed.py) 中调整 `target_modules`。

## 训练流程

```text
JSON 数据
  -> 清洗 instruction/input/output
  -> 应用 chat template
  -> 构造 input_ids / attention_mask / labels
  -> 保存 Dataset 缓存
  -> 划分 train/eval
  -> 8-bit 加载基础模型
  -> 注入 LoRA
  -> Trainer 训练与 TensorBoard 记录
  -> 保存 final_model
```

## TensorBoard

训练期间默认写入：

```text
runs/tensorboard/
```

查看训练曲线：

```bash
tensorboard --logdir runs/tensorboard
```

当前脚本会记录：

- `Training/Loss`
- `Training/Learning_Rate`
- `Training/Progress`
- `Training/Batch_Size`
- `System/GPU_Memory_Allocated`
- `System/GPU_Memory_Reserved`
- `Eval/*`

## 消融实验图

仓库中保留了默认 SVG 图：

![Ablation comparison](results/figures/ablation_comparison.svg)

重新生成 `results/figures/ablation_comparison.{svg,pdf,png}`：

```bash
python src/plot_ablation_comparison.py
```

额外生成 TIFF：

```bash
python src/plot_ablation_comparison.py --with-tiff
```

自定义输出路径：

```bash
python src/plot_ablation_comparison.py \
  --output-stem results/figures/my_ablation
```

## Notebook

[notebooks/PEFT_medical_finetuning_practice.ipynb](notebooks/PEFT_medical_finetuning_practice.ipynb) 是教学与实践笔记，覆盖模型加载、推理、PEFT 微调和数据分析等内容。为了保持仓库轻量，Notebook 的执行输出已清理。

## 常见问题

### 1. Windows 上训练报 bitsandbytes 相关错误

建议改用 Linux + CUDA 环境训练。Windows 可用于代码编辑、Notebook 阅读和作图。

### 2. 显存不足

优先尝试：

- 降低 `--batch_size`
- 提高 `--gradient_accumulation_steps`
- 降低 `--max_length`
- 使用更小的基础模型
- 减小 `--rank`

### 3. 训练数据处理后样本数为 0

检查 JSON 是否为列表，或是否包含 `data` 字段；同时确认每条样本的 `instruction` 和 `output` 都是非空字符串。

### 4. 模型输出包含 prompt 或格式异常

需要确认基础模型的 chat template 是否和训练脚本匹配。Qwen 系列通常可以通过 `tokenizer.apply_chat_template` 处理；其他模型可能需要改写模板逻辑。

### 5. 多卡训练卡住

确认 `torchrun` 启动参数、CUDA 可见设备、NCCL 环境和驱动版本。Windows 下脚本会回退到 `gloo`，但实际大模型训练仍建议使用 Linux。

## 发布与隐私

`.gitignore` 已排除以下内容：

- 私有数据：`data/private/`
- 原始数据与缓存：`data/raw/`, `data/processed/`
- 模型与 checkpoint：`models/`, `outputs/`, `checkpoints/`, `*.safetensors`, `*.bin`
- 日志与 TensorBoard：`logs/`, `runs/`, `tensorboard/`
- 大体积图像导出：`*.tiff`, `*.tif`, `results/figures/*.pdf`, `results/figures/*.png`

提交前建议运行：

```bash
git status --ignored
```

确认敏感数据没有进入 staged 文件。

## 后续可扩展方向

- 增加推理脚本和 LoRA adapter 加载示例。
- 增加小规模 smoke test，验证 JSON 数据预处理逻辑。
- 增加模型评测脚本，例如中医问答准确性、拒答率、幻觉率和安全性检查。
- 增加 Deepspeed 或 FSDP 配置。
- 补充开源许可证和数据卡。

## License

当前仓库尚未指定开源许可证。若计划开放复用，建议补充 `LICENSE` 文件并明确代码、Notebook、图表和数据样例的授权范围。
