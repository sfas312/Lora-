import datetime
import inspect
import json
import os
import shutil
from argparse import ArgumentParser

import pandas as pd
import torch
import torch.distributed as dist
from datasets import Dataset, load_from_disk
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)


class CustomTrainer(Trainer):
    def __init__(self, *args, tensorboard_dir=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.model.gradient_checkpointing_enable()

        current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        tensorboard_dir = tensorboard_dir or "runs/tensorboard"
        self.writer = SummaryWriter(os.path.join(tensorboard_dir, f"training_{current_time}"))

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss

        if torch.isnan(loss).any() or torch.isinf(loss).any():
            raise FloatingPointError(f"NaN/Inf loss detected at global_step={self.state.global_step}: {loss.item()}")

        if self.state.global_step % self.args.logging_steps == 0:
            try:
                if not torch.isnan(loss).any() and not torch.isinf(loss).any():
                    self.writer.add_scalar("Training/Loss", loss.item(), self.state.global_step)

                if self.optimizer is not None and self.optimizer.param_groups:
                    self.writer.add_scalar(
                        "Training/Learning_Rate",
                        self.optimizer.param_groups[0]["lr"],
                        self.state.global_step,
                    )

                if self.state.max_steps and self.state.max_steps > 0:
                    self.writer.add_scalar(
                        "Training/Progress",
                        self.state.global_step / self.state.max_steps * 100,
                        self.state.global_step,
                    )

                if "input_ids" in inputs:
                    self.writer.add_scalar(
                        "Training/Batch_Size",
                        inputs["input_ids"].size(0),
                        self.state.global_step,
                    )

                if torch.cuda.is_available():
                    self.writer.add_scalar(
                        "System/GPU_Memory_Allocated",
                        torch.cuda.memory_allocated() / 1024**2,
                        self.state.global_step,
                    )
                    self.writer.add_scalar(
                        "System/GPU_Memory_Reserved",
                        torch.cuda.memory_reserved() / 1024**2,
                        self.state.global_step,
                    )
            except Exception as exc:
                print(f"Warning: Error in logging to tensorboard: {exc}")

        return (loss, outputs) if return_outputs else loss

    def evaluate(self, *args, **kwargs):
        metrics = super().evaluate(*args, **kwargs)
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f"Eval/{key}", value, self.state.global_step)
        return metrics

    def train(self, *args, **kwargs):
        try:
            return super().train(*args, **kwargs)
        finally:
            self.writer.close()


def setup_distributed():
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if local_rank != -1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() and os.name != "nt" else "gloo"
            dist.init_process_group(backend=backend)

    return local_rank, world_size


def apply_qwen_chat_template(tokenizer, messages, add_generation_prompt, enable_thinking=False):
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
    else:
        rendered = []
        for message in messages:
            rendered.append(f"{message['role']}: {message['content']}")
        if add_generation_prompt:
            rendered.append("assistant:")

        encoded = tokenizer(
            "\n".join(rendered),
            add_special_tokens=False,
        )

    # 统一转成 input_ids 列表
    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    elif isinstance(encoded, dict):
        encoded = encoded["input_ids"]

    # 防止结果带 batch 维度，例如 [[1, 2, 3]]
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]

    return list(encoded)


def preprocess_function(examples, tokenizer, max_length=1024, enable_thinking=False):
    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    pad_token_id = tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id

    def build_prompt_ids(user_content):
        messages = [{"role": "user", "content": user_content}]
        return apply_qwen_chat_template(
            tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    for instruction, input_text, output in zip(
        examples["instruction"],
        examples["input"],
        examples["output"],
    ):
        instruction = instruction.strip()
        input_text = input_text.strip() if isinstance(input_text, str) else ""
        output = output.strip()

        if not instruction or not output:
            continue

        user_content = instruction
        if input_text:
            user_content = f"{instruction}\n\n输入：{input_text}"

        # add_generation_prompt=True + enable_thinking=False
        # 已经会生成 assistant 开头及空的 <think></think> 前缀
        prompt_ids = build_prompt_ids(user_content)

        # 只把真实答案作为训练目标，并在结尾加入 EOS
        answer_ids = tokenizer(
            output,
            add_special_tokens=False,
        )["input_ids"]

        # 为了避免回答过长挤掉全部问题，回答最多占总长度一半
        max_answer_length = max_length // 2
        answer_ids = answer_ids[: max_answer_length - 1] + [eos_token_id]

        max_prompt_length = max_length - len(answer_ids)

        # 如果问题过长，缩短用户输入，保留答案
        if len(prompt_ids) > max_prompt_length:
            user_ids = tokenizer(
                user_content,
                add_special_tokens=False,
            )["input_ids"]

            left = 0
            right = len(user_ids)
            best_prompt_ids = None

            while left <= right:
                keep_length = (left + right) // 2

                truncated_user_content = tokenizer.decode(
                    user_ids[:keep_length],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )

                candidate_prompt_ids = build_prompt_ids(truncated_user_content)

                if len(candidate_prompt_ids) <= max_prompt_length:
                    best_prompt_ids = candidate_prompt_ids
                    left = keep_length + 1
                else:
                    right = keep_length - 1

            if best_prompt_ids is None:
                continue

            prompt_ids = best_prompt_ids

        input_ids = prompt_ids + answer_ids
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(prompt_ids) + answer_ids

        padding_length = max_length - len(input_ids)

        input_ids = input_ids + [pad_token_id] * padding_length
        attention_mask = attention_mask + [0] * padding_length
        labels = labels + [-100] * padding_length

        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        labels_list.append(labels)

    return {
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": labels_list,
    }


def convert_json_to_dataset(json_file_path, save_directory, tokenizer, max_length=1024, enable_thinking=False):
    with open(json_file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    if not isinstance(data, list):
        raise ValueError("JSON 数据必须是列表，或包含 data 列表字段的字典。")

    cleaned_data = []
    for item in data:
        if not isinstance(item, dict):
            continue

        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        output = item.get("output", "")

        if not isinstance(instruction, str) or not isinstance(output, str):
            continue

        instruction = instruction.strip()
        output = output.strip()
        if not instruction or not output:
            continue

        cleaned_data.append(
            {
                "instruction": instruction,
                "input": input_text.strip() if isinstance(input_text, str) else "",
                "output": output,
            }
        )

    if not cleaned_data:
        raise ValueError("没有找到有效训练样本，请检查 instruction/output 字段。")

    print(f"有效训练样本数: {len(cleaned_data)}")

    dataset = Dataset.from_pandas(pd.DataFrame(cleaned_data))
    processed_dataset = dataset.map(
        lambda batch: preprocess_function(
            batch,
            tokenizer,
            max_length=max_length,
            enable_thinking=enable_thinking,
        ),
        batched=True,
        remove_columns=dataset.column_names,
    )

    print(f"预处理后有效样本数: {len(processed_dataset)}")

    if len(processed_dataset) == 0:
        raise ValueError("预处理后有效样本数为 0，请检查模板拼接或 max_length。")

    processed_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )

    os.makedirs(save_directory, exist_ok=True)
    processed_dataset.save_to_disk(save_directory)

    return processed_dataset


def prepare_model_and_tokenizer(model_path, local_rank):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quantization_config = BitsAndBytesConfig(
        load_in_8bit=True,
    )

    device_map = {"": local_rank if local_rank != -1 else 0} if torch.cuda.is_available() else None

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        quantization_config=quantization_config,
        torch_dtype=torch.float16,
        device_map=device_map,
    )
    model = prepare_model_for_kbit_training(model)

    return model, tokenizer


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"无法解析布尔值: {value}")


def split_train_eval_dataset(dataset, eval_ratio=0.1, seed=42):
    if eval_ratio <= 0:
        return dataset, None
    if eval_ratio >= 1:
        raise ValueError("--eval_ratio 必须小于 1。")

    if len(dataset) < 10:
        print("Warning: 样本数太少，跳过验证集切分和 early stopping。")
        return dataset, None

    split_dataset = dataset.train_test_split(
        test_size=eval_ratio,
        seed=seed,
        shuffle=True,
    )
    return split_dataset["train"], split_dataset["test"]


def build_training_arguments(**kwargs):
    signature = inspect.signature(TrainingArguments.__init__)
    parameters = signature.parameters

    if "eval_strategy" in parameters and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    elif "evaluation_strategy" in parameters and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")

    filtered_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key in parameters and value is not None
    }
    return TrainingArguments(**filtered_kwargs)


def main():
    parser = ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--json_file_path", type=str, required=True, help="数据集路径")
    parser.add_argument("--save_directory", type=str, default="./data/processed/train_data_distribute", help="数据保存路径")
    parser.add_argument("--overwrite_cache", type=str_to_bool, default=False, help="是否重新生成已缓存的数据集")
    parser.add_argument("--output_dir", type=str, default="./outputs/training", help="训练输出路径")
    parser.add_argument("--log_path", type=str, default="./logs", help="日志输出路径")
    parser.add_argument("--local_rank", type=int, default=-1, help="由 torchrun 自动传入，一般不需要手动设置")
    parser.add_argument("--max_length", type=int, default=1024, help="最大序列长度")
    parser.add_argument("--enable_thinking", type=str_to_bool, default=False, help="Qwen3 思考模式开关，普通问答 SFT 建议关闭")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--eval_ratio", type=float, default=0.1, help="验证集比例，设为 0 时关闭验证和 early stopping")
    parser.add_argument("--early_stopping_patience", type=int, default=2, help="验证集 loss 连续多少次不下降后停止")

    parser.add_argument("--batch_size", type=int, default=2, help="每个设备的训练批次大小")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="LoRA 学习率")
    parser.add_argument("--max_steps", type=int, default=-1, help="设为 -1 时按 epoch 训练")
    parser.add_argument("--logging_steps", type=int, default=10, help="记录日志的步骤数")
    parser.add_argument("--train_epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="最大梯度裁剪值")
    parser.add_argument("--fp16", type=str_to_bool, default=True, help="是否使用 fp16")

    parser.add_argument("--rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=None, help="LoRA alpha，默认自动设为 rank 的 2 倍")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument("--tensorboard_dir", type=str, default="./runs/tensorboard", help="TensorBoard 日志目录")

    args = parser.parse_args()
    if args.lora_alpha is None:
        args.lora_alpha = args.rank * 2

    os.makedirs(args.tensorboard_dir, exist_ok=True)
    local_rank, _ = setup_distributed()
    is_main_process = local_rank in {-1, 0}

    model, tokenizer = prepare_model_and_tokenizer(args.model_path, local_rank)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        inference_mode=False,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if args.overwrite_cache and os.path.exists(args.save_directory):
        shutil.rmtree(args.save_directory)

    if os.path.exists(args.save_directory):
        dataset = load_from_disk(args.save_directory)
    else:
        dataset = convert_json_to_dataset(
            args.json_file_path,
            args.save_directory,
            tokenizer,
            max_length=args.max_length,
            enable_thinking=args.enable_thinking,
        )

    train_dataset, eval_dataset = split_train_eval_dataset(
        dataset,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
    )
    has_eval_dataset = eval_dataset is not None

    training_args_kwargs = dict(
        output_dir=args.output_dir,
        local_rank=local_rank,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.train_epochs,
        max_steps=args.max_steps,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        max_grad_norm=args.max_grad_norm,
        fp16=args.fp16,
        gradient_checkpointing=True,
        logging_steps=args.logging_steps,
        logging_dir=args.log_path,
        report_to="tensorboard",
        save_strategy="epoch",
        save_total_limit=3,
        optim="paged_adamw_8bit",
        evaluation_strategy="epoch" if has_eval_dataset else "no",
        load_best_model_at_end=has_eval_dataset,
        metric_for_best_model="eval_loss" if has_eval_dataset else None,
        greater_is_better=False if has_eval_dataset else None,
        seed=args.seed,
        ddp_backend="nccl" if torch.cuda.is_available() and os.name != "nt" else None,
        ddp_find_unused_parameters=False,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    training_args = build_training_arguments(**training_args_kwargs)
    callbacks = []
    if has_eval_dataset and args.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=callbacks,
        tensorboard_dir=args.tensorboard_dir,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True,
            pad_to_multiple_of=8,
            label_pad_token_id=-100,
            return_tensors="pt",
        ),
    )

    trainer.train()

    if is_main_process:
        trainer.save_model(os.path.join(args.output_dir, "final_model"))
        tokenizer.save_pretrained(os.path.join(args.output_dir, "final_model"))

    if local_rank != -1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
