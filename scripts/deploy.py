#!/usr/bin/env python3
"""
Deploy an AWQ-quantized LLM as an interactive chatbot using TinyChat.

This is the main entry point for the TinyChat LLM Deployment workflow.
It loads a quantized model, applies fused CUDA kernel optimizations,
and starts an interactive chat session with streaming output.

Usage:
    # Using a config file:
    python scripts/deploy.py --config config/default.yaml \
        --model_path meta-llama/Llama-2-7b-chat-hf \
        --quant_path /path/to/llama-2-7b-awq-w4-g128-v2.pt

    # Using command-line arguments only:
    python scripts/deploy.py \
        --model_type llama \
        --model_path meta-llama/Llama-2-7b-chat-hf \
        --quant_path /path/to/llama-2-7b-awq-w4-g128-v2.pt \
        --device cuda:0

    # With FlashAttention and chunk prefilling:
    python scripts/deploy.py \
        --model_type llama \
        --model_path meta-llama/Llama-2-7b-chat-hf \
        --quant_path /path/to/llama-2-7b-awq-w4-g128-v2.pt \
        --flash_attn --chunk_prefilling

    # Show all options:
    python scripts/deploy.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Add project root to path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils.config import load_config, TinyChatConfig
from src.utils.constants import RuntimeConstants
from src.utils.prompt_templates import get_prompter, get_stop_token_ids
from src.inference.generator import StreamGenerator, GenerationParams

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments with optional config file."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Config file
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (default: None)",
    )
    # Model settings (override config)
    parser.add_argument(
        "--model_type", type=str, default=None,
        choices=["llama", "falcon", "mpt", "qwen"],
        help="Model architecture type",
    )
    parser.add_argument(
        "--model_path", type=str, default=None,
        help="HuggingFace model path (for config and tokenizer)",
    )
    parser.add_argument(
        "--quant_path", type=str, default=None,
        help="Path to AWQ-quantized checkpoint (.pt or .safetensors)",
    )
    parser.add_argument(
        "--dtype", type=str, default=None,
        choices=["float16", "bfloat16"],
        help="Computation dtype (default: float16)",
    )
    parser.add_argument(
        "--precision", type=str, default=None,
        choices=["W4A16", "W16A16"],
        help="Quantization precision (default: W4A16)",
    )
    # Inference settings
    parser.add_argument(
        "--device", type=str, default=None,
        help="CUDA device (default: cuda:0)",
    )
    parser.add_argument(
        "--max_seq_len", type=int, default=None,
        help="Maximum sequence length for KV cache (default: 2048)",
    )
    parser.add_argument(
        "--max_batch_size", type=int, default=None,
        help="Maximum batch size (default: 1)",
    )
    parser.add_argument(
        "--mem_efficient_load", action="store_true", default=None,
        help="Enable memory-efficient layer-by-layer loading",
    )
    parser.add_argument(
        "--flash_attn", action="store_true", default=None,
        help="Enable FlashAttention for faster prefilling",
    )
    parser.add_argument(
        "--chunk_prefilling", action="store_true", default=None,
        help="Reuse KV cache across dialogue turns",
    )
    # Generation settings
    parser.add_argument(
        "--max_new_tokens", type=int, default=None,
        help="Maximum new tokens to generate (default: 512)",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--top_k", type=int, default=None,
        help="Top-k sampling (default: 40)",
    )
    parser.add_argument(
        "--top_p", type=float, default=None,
        help="Top-p nucleus sampling (default: 0.95)",
    )
    # Chat settings
    parser.add_argument(
        "--single_round", action="store_true",
        help="Disable multi-round conversation memory",
    )

    return parser.parse_args()


def merge_args_into_config(args: argparse.Namespace, config: TinyChatConfig) -> TinyChatConfig:
    """Override config values with CLI arguments where provided."""
    if args.model_type is not None:
        config.model.model_type = args.model_type
    if args.model_path is not None:
        config.model.model_path = args.model_path
    if args.quant_path is not None:
        config.model.quant_path = args.quant_path
    if args.dtype is not None:
        config.model.dtype = args.dtype
    if args.precision is not None:
        config.model.precision = args.precision
    if args.device is not None:
        config.inference.device = args.device
    if args.max_seq_len is not None:
        config.inference.max_seq_len = args.max_seq_len
    if args.max_batch_size is not None:
        config.inference.max_batch_size = args.max_batch_size
    if args.mem_efficient_load is not None:
        config.inference.mem_efficient_load = args.mem_efficient_load
    if args.flash_attn is not None:
        config.inference.flash_attn = args.flash_attn
    if args.chunk_prefilling is not None:
        config.inference.chunk_prefilling = args.chunk_prefilling
    if args.max_new_tokens is not None:
        config.generation.max_new_tokens = args.max_new_tokens
    if args.temperature is not None:
        config.generation.temperature = args.temperature
    if args.top_k is not None:
        config.generation.top_k = args.top_k
    if args.top_p is not None:
        config.generation.top_p = args.top_p
    if args.single_round:
        config.chat.multi_round = False
    return config


def stream_output(output_stream) -> tuple:
    """Display streaming output to the terminal with timing statistics.

    Args:
        output_stream: Generator yielding output dicts from StreamGenerator.

    Returns:
        Tuple of (final_text, total_tokens).
    """
    print("ASSISTANT: ", end="", flush=True)
    pre = 0
    outputs = None
    for outputs in output_stream:
        output_text = outputs["text"]
        words = output_text.strip().split(" ")
        now = len(words) - 1
        if now > pre:
            print(" ".join(words[pre:now]), end=" ", flush=True)
            pre = now
    if outputs is not None:
        words = outputs["text"].strip().split(" ")
        print(" ".join(words[pre:]), flush=True)

        if outputs.get("timing") is not None:
            timing = outputs["timing"]
            context_tokens = timing["context_tokens"]
            context_time = timing["context_time"]
            total_tokens = timing["total_tokens"]
            generation_time_list = timing["generation_time_list"]
            generation_tokens = len(generation_time_list)

            print("=" * 50)
            print("Inference Statistics")
            print("-" * 50)
            print(f"  TTFT (time to first token) : {context_time:.3f}s for {context_tokens} tokens")
            if generation_tokens > 0:
                avg_speed = np.average(generation_time_list) * 1000
                print(f"  Generation speed           : {avg_speed:.2f} ms/token")
                print(f"  Tokens generated           : {generation_tokens}")
            print("=" * 50)
            return outputs["text"], total_tokens

    return "", 0


def main():
    """Main entry point for TinyChat LLM deployment."""
    args = parse_args()

    # Load config and merge CLI overrides
    config = load_config(args.config)
    config = merge_args_into_config(args, config)

    # Validate required parameters
    if not config.model.model_path:
        logger.error("--model_path is required (HuggingFace model path)")
        sys.exit(1)
    if not config.model.quant_path and config.model.precision == "W4A16":
        logger.error("--quant_path is required for W4A16 precision")
        sys.exit(1)

    logger.info("Starting TinyChat LLM Deployment")
    logger.info("  Model type : %s", config.model.model_type)
    logger.info("  Model path : %s", config.model.model_path)
    logger.info("  Quant path : %s", config.model.quant_path)
    logger.info("  Precision  : %s", config.model.precision)
    logger.info("  Device     : %s", config.inference.device)

    # Step 1: Configure runtime constants (before model import)
    RuntimeConstants.configure(
        max_seq_len=config.inference.max_seq_len,
        max_batch_size=config.inference.max_batch_size,
        mem_efficient_load=config.inference.mem_efficient_load,
    )

    # Also set tinychat.utils.constants for the TinyChat model implementations
    try:
        import tinychat.utils.constants
        tinychat.utils.constants.max_batch_size = config.inference.max_batch_size
        tinychat.utils.constants.max_seq_len = config.inference.max_seq_len
        tinychat.utils.constants.mem_efficient_load = config.inference.mem_efficient_load
    except ImportError:
        logger.warning("tinychat.utils.constants not available; using local constants only")

    # Step 2: Initialize model and tokenizer
    logger.info("Step 2: Initializing model architecture...")
    from src.models.loader import initialize_model, load_quantized_weights
    model, tokenizer, model_config = initialize_model(
        model_type=config.model.model_type,
        model_path=config.model.model_path,
        dtype=config.model.dtype,
    )

    # Step 3: Load quantized weights
    if config.model.precision == "W4A16":
        logger.info("Step 3: Loading quantized weights...")
        model = load_quantized_weights(
            model=model,
            checkpoint_path=config.model.quant_path,
            model_type=config.model.model_type,
            w_bit=config.quantization.w_bit,
            group_size=config.quantization.group_size,
            device=config.inference.device,
            mem_efficient=config.inference.mem_efficient_load,
        )
    else:
        from transformers import AutoModelForCausalLM
        import torch
        torch_dtype = torch.float16 if config.model.dtype == "float16" else torch.bfloat16
        loaded = AutoModelForCausalLM.from_pretrained(
            config.model.model_path,
            config=model_config,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )
        model = model.to(torch_dtype).to(config.inference.device)
        model.load_state_dict(loaded.state_dict())
        del loaded

    # Step 4: Apply kernel optimizations and warmup
    logger.info("Step 4: Applying kernel optimizations...")
    from src.modules.optimizations import warmup_device, apply_kernel_optimizations
    warmup_device(config.inference.device)
    model = apply_kernel_optimizations(
        model=model,
        device=config.inference.device,
        model_type=config.model.model_type,
        precision=config.model.precision,
        flash_attn=config.inference.flash_attn,
    )

    # Step 5: Configure prompt template
    logger.info("Step 5: Configuring prompt template...")
    short_prompt = config.inference.max_seq_len <= 1024
    model_prompter = get_prompter(
        config.model.model_type,
        config.model.model_path,
        short_prompt,
    )
    stop_token_ids = get_stop_token_ids(
        config.model.model_type,
        config.model.model_path,
    )

    # Step 6: Run interactive generation loop
    logger.info("Step 6: Starting interactive chat session...")
    gen_params = GenerationParams(
        max_new_tokens=config.generation.max_new_tokens,
        temperature=config.generation.temperature,
        top_k=config.generation.top_k,
        top_p=config.generation.top_p,
        repeat_penalty=config.generation.repeat_penalty,
        stream_interval=config.generation.stream_interval,
    )

    start_pos = 0
    print("=" * 50)
    print("TinyChat Interactive Session")
    print("Type your message and press Enter. Empty input to exit.")
    print("=" * 50)

    while True:
        try:
            input_prompt = input("USER: ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break

        if input_prompt.strip() == "":
            print("Exiting...")
            break

        model_prompter.insert_prompt(input_prompt)
        output_stream = StreamGenerator(
            model,
            tokenizer,
            model_prompter.model_input,
            start_pos,
            gen_params,
            device=config.inference.device,
            stop_token_ids=stop_token_ids,
            chunk_prefilling=config.inference.chunk_prefilling,
            quant_llm=config.model.precision == "W4A16",
        )
        output_text, total_tokens = stream_output(output_stream)

        if config.inference.chunk_prefilling:
            start_pos += total_tokens
        else:
            start_pos = 0

        if config.chat.multi_round and config.inference.max_seq_len > 512:
            model_prompter.update_template(
                output_text, config.inference.chunk_prefilling
            )

    logger.info("Chat session ended.")


if __name__ == "__main__":
    main()
