"""Multi-GPU (4x A5000) DDP finetuning of Gemma 3 12B with Unsloth QLoRA.

Strategy: DISTRIBUTED DATA PARALLEL (DDP), not model parallel.
  - The 4-bit 12B model (~8GB) fits on a single 24GB A5000, so each GPU runs its own
    full copy of the model and trains on a different shard of the data. Throughput scales
    ~linearly with GPU count. This is the right choice here.
  - Do NOT set device_map="balanced": that is MODEL parallelism (for models too big for one
    GPU) and is mutually exclusive with DDP. Mixing them raises:
    "You can't train a model that has been loaded with device_map='auto' in any distributed mode."

Per Unsloth docs, DDP auto-enables when the script is launched with multiple processes.

--------------------------------------------------------------------------------------------
HOW TO LAUNCH (from the project root, with all 4 GPUs visible — do NOT set CUDA_VISIBLE_DEVICES=0):

    accelerate launch --multi_gpu --num_processes 4 src/train_multi_gpu.py
        # or equivalently:
    torchrun --nproc_per_node=4 src/train_multi_gpu.py

Smoke test (still multi-GPU, just short):
    torchrun --nproc_per_node=4 src/train_multi_gpu.py --max-steps 10 --max-seq-length 4096

EFFECTIVE BATCH SIZE = per_device_train_batch_size * grad_accum * num_gpus.
With the defaults below that is 1 * 4 * 4 = 16.
--------------------------------------------------------------------------------------------
"""

import argparse
import os

# Unsloth must be imported before torch/transformers/trl so its patches apply.
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only

import torch
from accelerate import PartialState
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

TRANSCRIPT_MARKER = "\n\n---\n\nTranscript:\n"


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="unsloth/gemma-3-12b-it")
    p.add_argument("--train-file", default=os.path.join(here, "dataset", "processed", "train.jsonl"))
    p.add_argument("--val-file", default=os.path.join(here, "dataset", "processed", "val.jsonl"))
    p.add_argument("--output-dir", default=os.path.join(here, "outputs"))
    p.add_argument("--adapter-dir", default=os.path.join(here, "gemma3-12b-summary-lora"))

    p.add_argument("--max-seq-length", type=int, default=8192,
                   help="Per-GPU sequence budget. Raise for more transcript context if VRAM allows.")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)

    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1, help="If >0, overrides --epochs (good for smoke tests).")
    p.add_argument("--batch-size", type=int, default=1, help="PER-GPU batch size.")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--save-merged-16bit", action="store_true",
                   help="Also save a merged fp16 model (main process only).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Bind this process to its own GPU (torchrun/accelerate set LOCAL_RANK).
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    state = PartialState()  # distributed state from the launcher
    is_main = state.is_main_process

    # Each DDP process loads its OWN full copy of the 4-bit model on its local GPU.
    # device_map is intentionally left unset.
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        full_finetuning=False,
    )

    model = FastModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

    # ---- Dataset: keep full prompt + full summary, fill remaining budget with transcript ----
    def rendered_len(prompt: str, transcript: str, summary: str) -> int:
        msgs = [
            {"role": "user", "content": prompt + TRANSCRIPT_MARKER + transcript},
            {"role": "assistant", "content": summary},
        ]
        return len(tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))

    SAFETY = 8

    def to_text(example):
        user_full = example["messages"][0]["content"]
        summary = example["messages"][1]["content"]
        if TRANSCRIPT_MARKER in user_full:
            prompt, transcript = user_full.split(TRANSCRIPT_MARKER, 1)
        else:
            prompt, transcript = user_full, ""

        base = rendered_len(prompt, "", summary)
        allowed = args.max_seq_length - base - SAFETY
        if allowed <= 0:
            return {"text": None}

        t_ids = tokenizer(transcript, add_special_tokens=False)["input_ids"]
        if len(t_ids) > allowed:
            transcript = tokenizer.decode(t_ids[:allowed])

        msgs = [
            {"role": "user", "content": prompt + TRANSCRIPT_MARKER + transcript},
            {"role": "assistant", "content": summary},
        ]
        return {"text": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)}

    def prepare(path):
        ds = load_dataset("json", data_files=path, split="train")
        ds = ds.map(to_text, remove_columns=ds.column_names, desc=f"formatting {os.path.basename(path)}")
        before = len(ds)
        ds = ds.filter(lambda r: r["text"] is not None)
        dropped = before - len(ds)
        if dropped and is_main:
            print(f"  dropped {dropped}/{before} over-budget examples from {os.path.basename(path)}")
        return ds

    # Let the main process build + cache the datasets first; other ranks reuse the cache.
    with state.main_process_first():
        train_ds = prepare(args.train_file)
        eval_ds = prepare(args.val_file) if os.path.exists(args.val_file) else None
    if is_main:
        print(f"train examples: {len(train_ds)}" + (f"  |  eval: {len(eval_ds)}" if eval_ds else ""))

    sft_config = SFTConfig(
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.epochs if args.max_steps < 0 else 1,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=args.seed,
        output_dir=args.output_dir,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        report_to="none",
        eval_strategy="steps" if eval_ds else "no",
        eval_steps=200 if eval_ds else None,
        per_device_eval_batch_size=1,
        # DDP specifics: HF Trainer auto-shards data with a DistributedSampler under torchrun.
        ddp_find_unused_parameters=False,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=sft_config,
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
    )

    trainer.train()

    # Save once, on the main process only.
    if is_main:
        model.save_pretrained(args.adapter_dir)
        tokenizer.save_pretrained(args.adapter_dir)
        print(f"\nLoRA adapter saved to: {args.adapter_dir}")
        if args.save_merged_16bit:
            merged_dir = args.adapter_dir + "-merged-16bit"
            model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
            print(f"Merged fp16 model saved to: {merged_dir}")

    # Make sure all ranks wait for the save before tearing down the process group.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


if __name__ == "__main__":
    main()
