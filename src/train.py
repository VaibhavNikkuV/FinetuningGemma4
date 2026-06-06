"""Finetune Gemma 3 12B (instruction tuned) with Unsloth QLoRA on the lecture-summary dataset.

Task: given the task prompt + a class transcript, produce the HTML summary (Hindi or English).

This is a SINGLE-GPU script. Unsloth's open-source build trains on one GPU at a time
(it picks the first visible device). With 4x A5000 (24GB each) you have two good options:
  1. One training run on one GPU (default below). The other 3 GPUs are free for parallel
     experiments (e.g. different LR/rank) by launching more copies with CUDA_VISIBLE_DEVICES.
  2. True multi-GPU data-parallel needs accelerate/FSDP and is NOT covered here.

Because the summaries (the labels) are long on their own (~5k tokens, up to ~9k), this script
does PER-EXAMPLE dynamic truncation: the full prompt and full summary are always kept, and the
transcript is trimmed to whatever token budget is left under --max-seq-length. Examples whose
prompt+summary already exceed the budget are dropped (reported), never corrupted.

--------------------------------------------------------------------------------------------
Install (run on the GPU machine, in a fresh CUDA-enabled env; Python 3.10-3.12 recommended):
    pip install "unsloth[cu121] @ git+https://github.com/unslothai/unsloth.git"
    pip install --no-deps trl peft accelerate bitsandbytes datasets
(Match cu121/cu124 to your CUDA. See https://docs.unsloth.ai for the current install line.)

Run:
    python build_dataset.py                       # produces dataset/processed/*.jsonl
    CUDA_VISIBLE_DEVICES=0 python train.py        # train on GPU 0

Quick smoke test (tiny, fast):
    CUDA_VISIBLE_DEVICES=0 python train.py --max-steps 10 --max-seq-length 4096
--------------------------------------------------------------------------------------------
"""

import argparse
import os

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
                   help="Total sequence budget. Raise for more transcript context if VRAM allows.")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)

    p.add_argument("--epochs", type=float, default=500.0)
    p.add_argument("--max-steps", type=int, default=-1, help="If >0, overrides --epochs (good for smoke tests).")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--save-merged-16bit", action="store_true",
                   help="Also save a merged fp16 model (for vLLM/serving). Needs extra disk + VRAM.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Unsloth must be imported before transformers/trl for its patches to apply.
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,          # QLoRA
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
        use_gradient_checkpointing="unsloth",   # big VRAM savings for long context
        random_state=args.seed,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

    # Fixed (non-transcript) token cost of one rendered example, measured once.
    def rendered_len(prompt: str, transcript: str, summary: str) -> int:
        msgs = [
            {"role": "user", "content": prompt + TRANSCRIPT_MARKER + transcript},
            {"role": "assistant", "content": summary},
        ]
        ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
        return len(ids)

    SAFETY = 8  # tokens of slack for decode/re-encode drift

    def to_text(example):
        user_full = example["messages"][0]["content"]
        summary = example["messages"][1]["content"]
        if TRANSCRIPT_MARKER in user_full:
            prompt, transcript = user_full.split(TRANSCRIPT_MARKER, 1)
        else:
            prompt, transcript = user_full, ""

        budget = args.max_seq_length
        base = rendered_len(prompt, "", summary)  # prompt + summary + template, no transcript
        allowed = budget - base - SAFETY
        if allowed <= 0:
            return {"text": None}  # prompt+summary alone too long -> drop, never corrupt the label

        t_ids = tokenizer(transcript, add_special_tokens=False)["input_ids"]
        if len(t_ids) > allowed:
            transcript = tokenizer.decode(t_ids[:allowed])

        msgs = [
            {"role": "user", "content": prompt + TRANSCRIPT_MARKER + transcript},
            {"role": "assistant", "content": summary},
        ]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    def prepare(path):
        ds = load_dataset("json", data_files=path, split="train")
        ds = ds.map(to_text, remove_columns=ds.column_names, desc=f"formatting {os.path.basename(path)}")
        before = len(ds)
        ds = ds.filter(lambda r: r["text"] is not None)
        dropped = before - len(ds)
        if dropped:
            print(f"  dropped {dropped}/{before} over-budget examples from {os.path.basename(path)}")
        return ds

    train_ds = prepare(args.train_file)
    eval_ds = prepare(args.val_file) if os.path.exists(args.val_file) else None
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
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=sft_config,
    )

    # Train only on the model's response (mask the prompt+transcript tokens from the loss).
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
    )

    trainer.train()

    model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)
    print(f"\nLoRA adapter saved to: {args.adapter_dir}")

    if args.save_merged_16bit:
        merged_dir = args.adapter_dir + "-merged-16bit"
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        print(f"Merged fp16 model saved to: {merged_dir}")


if __name__ == "__main__":
    main()
