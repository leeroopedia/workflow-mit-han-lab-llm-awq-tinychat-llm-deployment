"""
Streaming token generation for TinyChat inference.

The StreamGenerator produces tokens one at a time using the model's
forward pass with KV cache, applying sampling strategies (temperature,
top-k, top-p, repetition penalty). It yields dictionaries with partial
decoded text, usage statistics, and timing information.

Usage:
    >>> params = GenerationParams(temperature=0.7, top_k=40)
    >>> for output in StreamGenerator(model, tokenizer, prompt, 0, params):
    ...     print(output["text"], end="", flush=True)
"""

import gc
import logging
import time
from dataclasses import dataclass
from typing import Dict, Generator, List, Optional

import torch
from transformers.generation.logits_process import (
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

logger = logging.getLogger(__name__)


@dataclass
class GenerationParams:
    """Parameters controlling text generation behavior.

    Attributes:
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature (0.0 = greedy).
        top_k: Top-k sampling cutoff (0 = use full vocabulary).
        top_p: Top-p (nucleus) sampling threshold (1.0 = disabled).
        repeat_penalty: Repetition penalty factor (1.0 = disabled).
        n_vocab: Vocabulary size (used when top_k <= 0).
        stream_interval: Yield output every N tokens.
    """

    max_new_tokens: int = 512
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.95
    repeat_penalty: float = 1.1
    n_vocab: int = 32000
    stream_interval: int = 2


def _prepare_logits_processor(
    temperature: float,
    repetition_penalty: float,
    top_p: float,
    top_k: int,
) -> LogitsProcessorList:
    """Build a chain of logits processors for sampling.

    Args:
        temperature: Sampling temperature.
        repetition_penalty: Repetition penalty factor.
        top_p: Nucleus sampling threshold.
        top_k: Top-k sampling cutoff.

    Returns:
        Configured LogitsProcessorList.
    """
    processor_list = LogitsProcessorList()
    if temperature >= 1e-5 and temperature != 1.0:
        processor_list.append(TemperatureLogitsWarper(temperature))
    if repetition_penalty > 1.0:
        processor_list.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))
    if 1e-8 <= top_p < 1.0:
        processor_list.append(TopPLogitsWarper(top_p))
    if top_k > 0:
        processor_list.append(TopKLogitsWarper(top_k))
    return processor_list


@torch.inference_mode()
def StreamGenerator(
    model: torch.nn.Module,
    tokenizer,
    input_text: str,
    start_pos: int,
    gen_params: GenerationParams,
    device: str = "cuda:0",
    stop_token_ids: Optional[List[int]] = None,
    chunk_prefilling: bool = False,
    quant_llm: bool = False,
    stream_interval: int = 2,
) -> Generator[Dict, None, None]:
    """Generate tokens one at a time with streaming output.

    Tokenizes the input, runs the model forward pass with KV cache,
    applies sampling, and yields partial decoded outputs at regular
    intervals.

    Args:
        model: TinyChat model with loaded weights and optimizations.
        tokenizer: HuggingFace tokenizer for encoding/decoding.
        input_text: Formatted prompt string from the prompter.
        start_pos: Starting position in KV cache (for chunk prefilling).
        gen_params: Generation parameter configuration.
        device: CUDA device for inference.
        stop_token_ids: Token IDs that signal generation should stop.
        chunk_prefilling: Reuse KV cache from previous turns.
        quant_llm: Whether the model uses quantized (W4A16) precision.
        stream_interval: Yield output every N tokens.

    Yields:
        Dict with keys:
            - "text": Decoded output text so far.
            - "usage": Token count statistics.
            - "finish_reason": "stop", "length", or None.
            - "timing": Timing statistics (only on final yield).
    """
    if stop_token_ids is None:
        stop_token_ids = []
    stop_token_ids = list(stop_token_ids)  # Copy to avoid mutation

    # Tokenize input
    if chunk_prefilling and start_pos != 0:
        # Skip leading <s> token when continuing a conversation
        input_ids = tokenizer(input_text).input_ids[1:]
    else:
        input_ids = tokenizer(input_text)["input_ids"]

    input_echo_len = len(input_ids)
    output_ids = list(input_ids)
    len_input = len(input_text)

    # Configure sampling
    top_k = gen_params.n_vocab if gen_params.top_k <= 0 else gen_params.top_k
    logits_processor = _prepare_logits_processor(
        gen_params.temperature, gen_params.repeat_penalty, gen_params.top_p, top_k
    )

    past_key_values = out = None
    stop_token_ids.append(tokenizer.eos_token_id)

    context_time = 0.0
    context_tokens = 0
    generation_time_list = []
    total_tokens = 0
    output = ""

    for i in range(gen_params.max_new_tokens):
        torch.cuda.synchronize()
        t_start = time.time()

        if i == 0:
            inputs = torch.as_tensor([input_ids], device=device)
        else:
            inputs = torch.as_tensor([[token]], device=device)

        # Forward pass - route based on model architecture
        model_name_lower = model.__class__.__name__.lower()
        is_tinychat_model = any(
            name in model_name_lower
            for name in ("llama", "mpt", "falcon", "qwen")
        )

        if is_tinychat_model:
            if model_name_lower in ("llama", "qwen") and not quant_llm:
                out = model(
                    inputs,
                    start_pos=start_pos,
                    chunk_prefilling=chunk_prefilling,
                    quant=quant_llm,
                )
            else:
                out = model(
                    inputs, start_pos=start_pos, chunk_prefilling=chunk_prefilling
                )
            start_pos += inputs.shape[1]
            logits = out
        else:
            if i == 0:
                out = model(inputs)
                logits = out.logits
                past_key_values = out.past_key_values
            else:
                out = model(
                    input_ids=inputs,
                    use_cache=True,
                    past_key_values=past_key_values,
                )
                logits = out.logits
                past_key_values = out.past_key_values

        torch.cuda.synchronize()
        t_end = time.time()

        # Process logits and sample next token
        if logits_processor:
            if gen_params.repeat_penalty > 1.0:
                tmp_output_ids = torch.as_tensor([output_ids], device=logits.device)
            else:
                tmp_output_ids = None
            last_token_logits = logits_processor(tmp_output_ids, logits[:, -1, :])[0]
        else:
            last_token_logits = logits[0, -1, :]

        if gen_params.temperature < 1e-5 or gen_params.top_p < 1e-8:
            token = int(torch.argmax(last_token_logits))
        else:
            probs = torch.softmax(last_token_logits, dim=-1)
            token = int(torch.multinomial(probs, num_samples=1))

        output_ids.append(token)

        # Track timing
        if i == 0:
            context_time = t_end - t_start
            context_tokens = inputs.shape[1]
            generation_time_list = []
        else:
            generation_time_list.append(t_end - t_start)

        stopped = token in stop_token_ids

        if i % stream_interval == 0 or i == gen_params.max_new_tokens - 1 or stopped:
            tmp_output_ids = output_ids[input_echo_len:]
            output = tokenizer.decode(
                tmp_output_ids,
                skip_special_tokens=True,
                spaces_between_special_tokens=False,
            )
            yield {
                "text": output,
                "usage": {
                    "prompt_tokens": input_echo_len,
                    "completion_tokens": i,
                    "total_tokens": input_echo_len + i,
                },
                "finish_reason": None,
                "timing": None,
            }

        if stopped:
            break

    # Determine finish reason
    if i == gen_params.max_new_tokens - 1:
        finish_reason = "length"
    elif stopped:
        finish_reason = "stop"
    else:
        finish_reason = None

    total_tokens = context_tokens + len(generation_time_list)

    # Final yield with timing statistics
    yield {
        "text": output,
        "usage": {
            "prompt_tokens": input_echo_len,
            "completion_tokens": i,
            "total_tokens": input_echo_len + i,
        },
        "finish_reason": finish_reason,
        "timing": {
            "context_tokens": context_tokens,
            "context_time": context_time,
            "total_tokens": total_tokens,
            "generation_time_list": generation_time_list,
        },
    }

    del past_key_values, out
    gc.collect()
    torch.cuda.empty_cache()
