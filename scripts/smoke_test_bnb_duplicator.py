#!/usr/bin/env python
"""
Smoke test: bitsandbytes 8-bit loading + layer duplicator.

Verifies that the shallow-copy duplicator (with its accelerate-hook-rebind
fix) survives bnb's Linear8bitLt wrapping. Loads a model in 8-bit across
available GPUs, generates a baseline completion, then generates the same
prompt through a small mid-stack duplication and reports both.

Usage:
    CUDA_VISIBLE_DEVICES=0,1 python scripts/smoke_test_bnb_duplicator.py \\
        --model-path /path/to/gemma-4-31b-it

The default block duplicates 4 mid-stack layers — small enough to be cheap,
large enough that a KV-cache collision (the bug `_rebind_accelerate_hook`
fixes) would produce visibly broken output across multiple decode tokens.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.layer_duplicator import build_model_with_layers
from src.core.layer_config import expand_single_block, is_baseline_layers
from src.workers.model_utils import (
    QUANTIZATION_CHOICES,
    get_text_num_layers,
    load_model_and_tokenizer,
    parse_device_map_arg,
    parse_max_memory_json,
)


def print_gpu_memory(label: str) -> None:
    if not torch.cuda.is_available():
        return
    print(f"\n[{label}] GPU memory:")
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / (1024**3)
        reserved = torch.cuda.memory_reserved(i) / (1024**3)
        print(f"  cuda:{i}  allocated={alloc:6.2f} GiB  reserved={reserved:6.2f} GiB")


def parse_block(raw: str, num_layers: int) -> tuple[int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--block expects 'i,j', got {raw!r}")
    i, j = int(parts[0]), int(parts[1])
    if not (0 <= i < j <= num_layers):
        raise ValueError(f"--block {raw!r} invalid for {num_layers}-layer model")
    return i, j


def default_block(num_layers: int) -> tuple[int, int]:
    mid = num_layers // 2
    return max(0, mid - 2), min(num_layers, mid + 2)


def render_prompt(tokenizer, prompt: str, use_chat_template: bool) -> str:
    """Render the user prompt — apply the model's chat template if available.

    Instruct-tuned models (Gemma-IT, Qwen-Instruct, etc.) emit degenerate
    repetition when fed raw text; they need their turn-of-conversation
    framing to know they're answering.
    """
    if not use_chat_template or getattr(tokenizer, "chat_template", None) is None:
        return prompt
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def generate_once(model_like, tokenizer, rendered: str, max_new_tokens: int) -> tuple[str, float]:
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(next(model_like.parameters()).device if hasattr(model_like, "parameters") else "cuda:0")
              for k, v in inputs.items()}
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model_like.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    dt = time.perf_counter() - t0
    decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return decoded, dt


def main() -> int:
    parser = argparse.ArgumentParser(description="bnb 8-bit + duplicator smoke test")
    parser.add_argument("--model-path", required=True, help="HF model dir")
    parser.add_argument("--quantization", default="8bit", choices=list(QUANTIZATION_CHOICES))
    parser.add_argument("--device-map", default="auto",
                        help="HF device_map; 'auto' is the right default for multi-GPU bnb")
    parser.add_argument("--max-memory-json", default=None,
                        help="Optional max_memory JSON, e.g. '{\"cuda:0\":\"22GiB\",\"cuda:1\":\"22GiB\"}'")
    parser.add_argument("--attention-impl", default="eager",
                        choices=["eager", "flash_attention_2", "sdpa"])
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--block", default=None,
                        help="Mid-stack block 'i,j' to duplicate; default = ~4 layers around the middle")
    parser.add_argument("--prompt", default="What is the capital of France?")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction, default=True,
                        help="Render --prompt through the tokenizer's chat template (instruct-tuned models)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available; this test needs a GPU.", file=sys.stderr)
        return 1
    print(f"Visible GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i}  {torch.cuda.get_device_name(i)}")

    resolved_device_map = parse_device_map_arg(args.device_map)
    resolved_max_memory = parse_max_memory_json(args.max_memory_json)
    attn_impl = args.attention_impl if args.attention_impl != "eager" else None

    print(f"\nLoading {args.model_path} (quantization={args.quantization}, device_map={resolved_device_map})...")
    t_load = time.perf_counter()
    tokenizer, model, meta = load_model_and_tokenizer(
        model_path=args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        torch_dtype=torch.bfloat16,
        device_map=resolved_device_map,
        attn_implementation=attn_impl,
        max_memory=resolved_max_memory,
        quantization=args.quantization,
    )
    print(f"Loaded in {time.perf_counter() - t_load:.1f}s")
    print(f"  loader={meta['loader']}  arch={meta['architectures']}  text_stack={meta['text_stack']}")
    print(f"  num_layers={meta['num_layers']}  quantization={meta['quantization']}")
    print(f"  hf_device_map={meta.get('hf_device_map')}")
    print_gpu_memory("post-load")

    num_layers = get_text_num_layers(model)
    block = parse_block(args.block, num_layers) if args.block else default_block(num_layers)
    layer_indices = expand_single_block(num_layers, block)
    assert not is_baseline_layers(layer_indices, num_layers), "block must duplicate at least one layer"
    print(f"\nDuplicating block {block} -> {len(layer_indices)} layers "
          f"(+{len(layer_indices) - num_layers} extra)")

    rendered = render_prompt(tokenizer, args.prompt, args.use_chat_template)
    chat_used = rendered != args.prompt
    print(f"\nChat template applied: {chat_used} (tokenizer has template: "
          f"{getattr(tokenizer, 'chat_template', None) is not None})")

    print("\n--- Baseline generation ---")
    baseline_out, baseline_dt = generate_once(model, tokenizer, rendered, args.max_new_tokens)
    print(f"({baseline_dt:.2f}s) prompt={args.prompt!r}")
    print(f"  -> {baseline_out!r}")

    print("\n--- Building duplicated model ---")
    wrapped = build_model_with_layers(model, layer_indices)
    print_gpu_memory("post-duplicate")

    print("\n--- Duplicated generation ---")
    dup_out, dup_dt = generate_once(wrapped, tokenizer, rendered, args.max_new_tokens)
    print(f"({dup_dt:.2f}s) prompt={args.prompt!r}")
    print(f"  -> {dup_out!r}")

    print("\n--- Result ---")
    same = baseline_out.strip() == dup_out.strip()
    print(f"Outputs identical: {same}")
    if same:
        print("  Note: identical short completions can happen on trivial prompts; "
              "extend --max-new-tokens or change --prompt if you want a stronger signal.")
    else:
        print("  Duplicated forward path diverged from baseline — expected.")
    # The real failure mode this test catches is GARBAGE output (e.g. repeated
    # tokens, nonsense), which indicates KV-cache collision between duplicated
    # layers. Eyeball the strings above.
    print_gpu_memory("post-gen")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
