"""Greedy SQL generation for one shard of the test set.

    python -m t2s.generate --name lora-0.6b --adapter out/lora --shard 0 --num-shards 4
    python -m t2s.generate --name base-1.7b --model Qwen/Qwen3-1.7B --shard 0 --num-shards 4

Every system sees the same prompt (t2s.prompt), with thinking turned off and greedy
decoding. A LoRA adapter is merged into the base weights before generation.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from .prompt import extract_sql
from .train import MODEL, REVISION, cpu_name, prompt_text, read_jsonl, use_bf16

REVISIONS = {
    "Qwen/Qwen3-0.6B": REVISION,
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="system name used in the results")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("preds"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()
    args.bf16 = use_bf16(args.bf16)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(os.cpu_count() or 4)
    revision = REVISIONS[args.model]
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Load and merge in float32 so the adapter is folded in at full precision, then cast.
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=torch.float32)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    if args.bf16:
        model = model.to(torch.bfloat16)
    model.eval()

    rows = read_jsonl(args.data, args.limit)
    rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard]
    prompts = {r["id"]: prompt_text(tok, r["context"], r["question"]) for r in rows}
    order = sorted(rows, key=lambda r: len(prompts[r["id"]]))

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{args.name}-shard{args.shard}.jsonl"
    t0 = time.time()
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for s in range(0, len(order), args.batch_size):
            batch = order[s:s + args.batch_size]
            enc = tok([prompts[r["id"]] for r in batch], return_tensors="pt", padding=True, add_special_tokens=False)
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None, top_p=None,
                    top_k=None, pad_token_id=tok.pad_token_id,
                )
            new = out[:, enc["input_ids"].shape[1]:]
            for r, ids in zip(batch, new, strict=True):
                raw = tok.decode(ids, skip_special_tokens=True)
                f.write(json.dumps({"id": r["id"], "raw": raw, "sql": extract_sql(raw)}, ensure_ascii=False) + "\n")
            done = s + len(batch)
            print(f"{args.name} shard {args.shard}: {done}/{len(order)} in {time.time() - t0:.0f}s", flush=True)

    meta = {"name": args.name, "model": args.model, "revision": revision,
            "adapter": str(args.adapter) if args.adapter else None, "examples": len(order),
            "seconds": round(time.time() - t0, 1), "bf16": args.bf16, "cpu": cpu_name(),
            "torch": torch.__version__}
    (args.out / f"{args.name}-shard{args.shard}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
