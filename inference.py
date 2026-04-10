"""
DeepSeek-MoE Simple Inference Script

Basic usage examples for running the DeepSeek-MoE model.

Usage:
    # Text completion (base model)
    python inference.py --model_name deepseek-ai/deepseek-moe-16b-base --prompt "An attention function can be described as"

    # Chat mode (chat model)
    python inference.py --model_name deepseek-ai/deepseek-moe-16b-chat --chat --prompt "What is Mixture of Experts?"

    # For GPUs with < 40GB VRAM (e.g. RTX 5080 16GB), use CPU offload:
    python inference.py --model_name deepseek-ai/deepseek-moe-16b-base --offload --prompt "Hello"
"""

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig


def main():
    parser = argparse.ArgumentParser(description="DeepSeek-MoE Inference")
    parser.add_argument("--model_name", type=str,
                        default="/home/jiangcx/DeepSeek-MoE/models/deepseek-moe-16b-base",
                        help="HuggingFace model name or local path")
    parser.add_argument("--prompt", type=str,
                        default="An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is",
                        help="Input prompt")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--chat", action="store_true",
                        help="Use chat mode (for deepseek-moe-16b-chat)")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--offload", action="store_true",
                        help="Enable CPU offload for GPUs with < 40GB VRAM")
    args = parser.parse_args()

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype]

    # Detect GPU memory and decide loading strategy
    if torch.cuda.is_available():
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {gpu_mem_gb:.1f} GB")
        if gpu_mem_gb < 35 and not args.offload:
            print(f"WARNING: GPU has only {gpu_mem_gb:.1f}GB VRAM. "
                  f"DeepSeek-MoE 16B needs ~33GB in bf16. "
                  f"Auto-enabling CPU offload. Use --offload to silence this warning.")
            args.offload = True

    print(f"Loading model: {args.model_name} (dtype={args.dtype}, offload={args.offload})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    load_kwargs = dict(
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    if args.offload:
        # Use accelerate's disk/cpu offload to fit within limited VRAM
        from accelerate import infer_auto_device_map, init_empty_weights
        load_kwargs["device_map"] = "auto"
        load_kwargs["offload_folder"] = "offload_weights"
        # max_memory: use ~14GB GPU + unlimited CPU RAM
        if torch.cuda.is_available():
            gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            load_kwargs["max_memory"] = {
                0: f"{int(gpu_mem_gb * 0.70)}GiB",
                "cpu": "64GiB",
            }
    else:
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **load_kwargs)
    model.generation_config = GenerationConfig.from_pretrained(args.model_name)
    model.generation_config.pad_token_id = model.generation_config.eos_token_id

    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"Model loaded. Total parameters: {total_params:.2f}B")
    print(f"Device map: {getattr(model, 'hf_device_map', 'N/A')}\n")

    if args.chat:
        messages = [{"role": "user", "content": args.prompt}]
        input_tensor = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
        with torch.no_grad():
            outputs = model.generate(
                input_tensor.to(model.device), max_new_tokens=args.max_new_tokens
            )
        result = tokenizer.decode(
            outputs[0][input_tensor.shape[1]:], skip_special_tokens=True
        )
    else:
        inputs = tokenizer(args.prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(
                **inputs.to(model.device), max_new_tokens=args.max_new_tokens
            )
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("=" * 60)
    print("Prompt:", args.prompt)
    print("=" * 60)
    print("Response:", result)
    print("=" * 60)


if __name__ == "__main__":
    main()
