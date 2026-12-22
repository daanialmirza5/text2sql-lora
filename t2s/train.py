"""LoRA fine-tune of Qwen3-0.6B for text-to-SQL on a CPU.

    python -m t2s.train --data data --out out/lora --examples 6000 --max-minutes 300

The loss covers only the answer tokens (the SQL and the end-of-turn token), never the
prompt. Batches group examples of similar length to cut padding. If the time budget runs
out, training stops at the next optimizer step and saves what it has; train_log.json
records how many examples were actually seen.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import shutil
import time
from pathlib import Path

import torch

from .prompt import messages

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def memory_mb() -> dict:
    """Current and peak resident memory of this process, in MB (Linux), for the log."""
    out = {}
    try:
        with open("/proc/self/statm") as f:
            out["rss_mb"] = round(int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20)
        import resource

        out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except (OSError, ImportError, ValueError):
        pass
    return out


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def prompt_text(tok, context: str, question: str) -> str:
    return tok.apply_chat_template(
        messages(context, question), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode(tok, row: dict, max_len: int) -> dict | None:
    prompt_ids = tok(prompt_text(tok, row["context"], row["question"]), add_special_tokens=False)["input_ids"]
    answer_ids = tok(row["answer"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = prompt_ids + answer_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def batches(encoded: list[dict], batch_size: int, seed: int) -> list[list[dict]]:
    """Length-grouped batches in a seeded random order."""
    rng = random.Random(seed)
    idx = list(range(len(encoded)))
    rng.shuffle(idx)
    chunk = batch_size * 32
    out = []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: len(encoded[i]["input_ids"]))
        out += [[encoded[i] for i in part[b:b + batch_size]] for b in range(0, len(part), batch_size)]
    rng.shuffle(out)
    return out


def collate(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    width = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def lr_at(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def use_bf16(requested: bool) -> bool:
    """bf16 only where the CPU does it in hardware (AVX-512 BF16 or AMX).

    Elsewhere PyTorch emulates it: on an AMD EPYC 7763 runner a 5-hour bf16 run got
    through 96 training examples, where float32 runs many times faster.
    """
    if not requested:
        return False
    try:
        flags = next((line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags")), "")
    except OSError:
        flags = ""
    if {"avx512_bf16", "amx_bf16"} & set(flags.split()):
        return True
    print(f"--bf16 ignored: {cpu_name()} has no hardware bf16, using float32", flush=True)
    return False


def answer_loss_sum(model, x: dict, bf16: bool) -> tuple[torch.Tensor, int]:
    """Summed cross-entropy over the answer tokens, and how many there are.

    Same value as the model's own loss, but the output layer (151,936 words wide) runs only
    at positions that have a label, about one in eight. Computing it at every position took
    most of the memory: 9-12 GB of a 16 GB runner, which a 5-hour run did not survive.
    """
    base = model.get_base_model()  # LoRA layers are injected in place, so they still apply
    labels = x["labels"][:, 1:]
    keep = labels != -100
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        hidden = base.model(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state
        logits = base.lm_head(hidden[:, :-1][keep])
    loss = torch.nn.functional.cross_entropy(logits.float(), labels[keep], reduction="sum")
    return loss, int(keep.sum())


@torch.no_grad()
def mean_loss(model, encoded: list[dict], pad_id: int, batch_size: int, bf16: bool) -> float:
    model.eval()
    total, tokens = 0.0, 0
    for b in batches(encoded, batch_size, seed=0):
        loss, n = answer_loss_sum(model, collate(b, pad_id), bf16)
        total, tokens = total + float(loss), tokens + n
    model.train()
    return total / max(1, tokens)


@torch.no_grad()
def check_loss(model, x: dict, bf16: bool) -> dict:
    """The model's own loss and answer_loss_sum on one batch; they must agree."""
    model.eval()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        reference = float(model(**x).loss)
    loss, n = answer_loss_sum(model, x, bf16)
    model.train()
    ours = float(loss) / n
    if abs(ours - reference) > 2e-3 * max(1.0, abs(reference)):
        raise SystemExit(f"loss check failed: answer-only loss {ours:.6f} vs model loss {reference:.6f}")
    return {"model_loss": round(reference, 6), "answer_only_loss": round(ours, 6)}

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("out/lora"))
    ap.add_argument("--examples", type=int, default=6000)
    ap.add_argument("--max-minutes", type=float, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast (faster on CPUs with AVX-512 BF16/AMX)")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="recompute activations in the backward pass instead of storing them (less memory, slower)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    bf16_requested, args.bf16 = args.bf16, use_bf16(args.bf16)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 4)
    t_start = time.time()

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train_rows = read_jsonl(args.data / "train.jsonl", args.examples)
    val_rows = read_jsonl(args.data / "val.jsonl")
    train_enc = [e for e in (encode(tok, r, args.max_len) for r in train_rows) if e]
    val_enc = [e for e in (encode(tok, r, args.max_len) for r in val_rows) if e]

    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    model.config.use_cache = False
    if args.grad_checkpointing:
        # In float32 a batch of long examples held 13.5 GB on a 16 GB runner after 20 steps.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        model,
        LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=TARGET_MODULES,
                   task_type="CAUSAL_LM"),
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    plan = batches(train_enc, args.batch_size, args.seed)
    total_steps = math.ceil(len(plan) / args.grad_accum)
    warmup = max(1, int(0.03 * total_steps))
    loss_check = check_loss(model, collate(plan[0], pad_id), args.bf16)
    print(f"loss check on the first batch: {loss_check}", flush=True)
    val_before = mean_loss(model, val_enc, pad_id, args.batch_size, args.bf16)
    print(f"train examples {len(train_enc)} | steps {total_steps} | trainable {trainable:,} of {total_params:,} | "
          f"val loss before {val_before:.4f} | memory {memory_mb()}", flush=True)

    model.train()
    log, seen, step, running = [], 0, 0, []
    t_train = time.time()
    stopped_early = False
    last_save = time.time()
    for i, b in enumerate(plan):
        x = collate(b, pad_id)
        loss_sum, n_tok = answer_loss_sum(model, x, args.bf16)
        loss = loss_sum / max(1, n_tok)
        (loss / args.grad_accum).backward()
        running.append(float(loss))
        seen += len(b)
        if (i + 1) % args.grad_accum == 0 or i + 1 == len(plan):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, args.lr, warmup)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total_steps:
                elapsed = time.time() - t_train
                entry = {"step": step, "examples": seen, "loss": sum(running) / len(running),
                         "lr": opt.param_groups[0]["lr"], "examples_per_s": seen / elapsed, **memory_mb()}
                log.append(entry)
                running = []
                print(json.dumps(entry), flush=True)
            if time.time() - last_save > 30 * 60:
                # A checkpoint every 30 minutes, so a crash late in a long run keeps most of it.
                model.save_pretrained(args.out / "checkpoint")
                (args.out / "checkpoint" / "progress.json").write_text(json.dumps(log[-1] if log else {}))
                last_save = time.time()
            if (time.time() - t_start) / 60 > args.max_minutes:
                stopped_early = True
                print(f"time budget reached after {seen} examples", flush=True)
                break

    train_seconds = time.time() - t_train
    val_after = mean_loss(model, val_enc, pad_id, args.batch_size, args.bf16)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    shutil.rmtree(args.out / "checkpoint", ignore_errors=True)

    import peft
    import transformers

    summary = {
        "base_model": MODEL, "revision": REVISION, "lora_rank": args.rank, "lora_alpha": 2 * args.rank,
        "target_modules": TARGET_MODULES, "trainable_params": trainable, "total_params": total_params,
        "examples_planned": len(train_enc), "examples_seen": seen, "optimizer_steps": step,
        "planned_steps": total_steps, "stopped_early": stopped_early, "batch_size": args.batch_size,
        "grad_accum": args.grad_accum, "lr": args.lr, "max_len": args.max_len, "bf16": args.bf16,
        "bf16_requested": bf16_requested, "grad_checkpointing": args.grad_checkpointing,
        "train_seconds": round(train_seconds, 1), "examples_per_second": round(seen / train_seconds, 3),
        "val_loss_before": round(val_before, 4), "val_loss_after": round(val_after, 4), "loss_check": loss_check,
        "cpu": cpu_name(), "threads": torch.get_num_threads(), "torch": torch.__version__,
        "transformers": transformers.__version__, "peft": peft.__version__, **memory_mb(), "log": log,
    }
    (args.out / "train_log.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()
