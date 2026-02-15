# TinyChat LLM Deployment

> Deploy AWQ-quantized large language models as interactive chatbots with fused CUDA kernels for fast inference on consumer and edge GPUs.

## Overview

### What is this?

TinyChat LLM Deployment is a workflow for running large language models interactively on a single GPU. It takes a model that has been compressed to 4-bit precision using AWQ (Activation-aware Weight Quantization) and serves it as a chatbot with real-time streaming output, achieving 2-3x faster inference than standard FP16 baselines.

### Why use this?

Running full-precision LLMs requires expensive multi-GPU setups. AWQ quantization reduces model size by 4x with minimal quality loss, but standard inference frameworks don't take full advantage of the quantized format. TinyChat replaces standard attention and normalization layers with fused CUDA kernels specifically designed for 4-bit weights, delivering:

- **Lower memory usage**: 4-bit models fit on consumer GPUs (RTX 3090/4090)
- **Faster inference**: Fused kernels eliminate redundant memory transfers
- **Multi-turn efficiency**: Chunk prefilling reuses KV cache across turns (up to 11x speedup)

### When to use this?

Use this workflow when you have an AWQ-quantized checkpoint and want to run interactive text generation. It is the right choice when:

- You need to deploy a chatbot on a single GPU (consumer, server, or edge)
- You want the fastest possible token generation from a quantized model
- You need multi-round dialogue with efficient KV cache management

**Example use cases:**
- Deploying a LLaMA-2 chatbot on an RTX 4090 for local inference
- Running Qwen2 on an NVIDIA Jetson Orin for edge AI applications
- Benchmarking AWQ quantization quality via interactive testing
- Prototyping LLM-powered features with minimal hardware

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (compute capability 7.0+)
- CUDA Toolkit 11.8+ (must match your PyTorch installation)
- An AWQ-quantized model checkpoint (`.pt` or `.safetensors`)
- The [llm-awq](https://github.com/mit-han-lab/llm-awq) package installed (provides TinyChat model implementations and CUDA kernels)

### Installation

```bash
# Clone this repository
git clone https://github.com/leeroopedia/workflow-mit-han-lab-llm-awq-tinychat-llm-deployment.git
cd workflow-mit-han-lab-llm-awq-tinychat-llm-deployment

# Install dependencies
pip install -r requirements.txt

# Install the llm-awq package (required for model architectures and CUDA kernels)
git clone https://github.com/mit-han-lab/llm-awq.git
cd llm-awq
pip install -e .
cd awq/kernels && python setup.py install && cd ../../..
```

### Basic Usage

```bash
# Deploy a quantized LLaMA-2 model
python scripts/deploy.py \
    --model_type llama \
    --model_path meta-llama/Llama-2-7b-chat-hf \
    --quant_path /path/to/llama-2-7b-awq-w4-g128-v2.pt

# Deploy with FlashAttention and chunk prefilling for faster multi-turn dialogue
python scripts/deploy.py \
    --model_type llama \
    --model_path meta-llama/Llama-2-7b-chat-hf \
    --quant_path /path/to/llama-2-7b-awq-w4-g128-v2.pt \
    --flash_attn --chunk_prefilling

# Deploy a Qwen2 model
python scripts/deploy.py \
    --model_type qwen \
    --model_path Qwen/Qwen2-7B-Instruct \
    --quant_path /path/to/qwen2-7b-awq-w4-g128-v2.pt

# Use a YAML config file
python scripts/deploy.py --config config/default.yaml \
    --model_path meta-llama/Llama-2-7b-chat-hf \
    --quant_path /path/to/checkpoint-v2.pt
```

---

## Project Structure

```
workflow-mit-han-lab-llm-awq-tinychat-llm-deployment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default deployment configuration
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py           # Model architecture registry
│   │   ├── registry.py           # Model type -> class mapping
│   │   └── loader.py             # Weight loading (fast & general paths)
│   ├── modules/
│   │   ├── __init__.py
│   │   └── optimizations.py      # Fused CUDA kernel application
│   ├── inference/
│   │   ├── __init__.py
│   │   └── generator.py          # Streaming token generation
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading
│       ├── constants.py          # Runtime constants (KV cache sizing)
│       ├── checkpoint.py         # Checkpoint splitting & version checks
│       └── prompt_templates.py   # Chat templates for all model families
├── scripts/
│   ├── deploy.py                 # Main entry point: interactive chat
│   └── prepare_checkpoint.py     # Checkpoint splitting utility
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_prompt_templates.py
    └── test_checkpoint.py
```

**Why this structure?** This is an inference/serving workflow, so the code is organized around the deployment pipeline stages: model initialization (`models/`), kernel optimization (`modules/`), and text generation (`inference/`). Shared utilities (`utils/`) provide configuration, prompt templates, and checkpoint tools. Entry point scripts live in `scripts/` to separate orchestration from library code.

---

## Configuration

Configuration can be provided via a YAML file (`--config`) and/or command-line arguments. CLI arguments override YAML values.

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| `model.model_type` | `--model_type` | Architecture: llama, falcon, mpt, qwen | `llama` |
| `model.model_path` | `--model_path` | HuggingFace model path (for config/tokenizer) | — |
| `model.quant_path` | `--quant_path` | Path to AWQ checkpoint (.pt / .safetensors) | — |
| `model.dtype` | `--dtype` | Compute dtype: float16, bfloat16 | `float16` |
| `model.precision` | `--precision` | W4A16 (quantized) or W16A16 (full) | `W4A16` |
| `inference.device` | `--device` | CUDA device | `cuda:0` |
| `inference.max_seq_len` | `--max_seq_len` | KV cache sequence length | `2048` |
| `inference.flash_attn` | `--flash_attn` | Enable FlashAttention | `false` |
| `inference.chunk_prefilling` | `--chunk_prefilling` | Reuse KV cache across turns | `false` |
| `inference.mem_efficient_load` | `--mem_efficient_load` | Layer-by-layer loading for edge devices | `false` |
| `generation.temperature` | `--temperature` | Sampling temperature | `0.7` |
| `generation.top_k` | `--top_k` | Top-k sampling | `40` |
| `generation.top_p` | `--top_p` | Nucleus sampling threshold | `0.95` |
| `generation.max_new_tokens` | `--max_new_tokens` | Max tokens per response | `512` |

---

## Detailed Usage

### Step-by-Step Workflow

The deployment pipeline follows 6 steps:

1. **Prepare Quantized Checkpoint** — Obtain an AWQ-quantized `.pt` file (from the AWQ quantization workflow or pre-quantized model zoo). Ensure it is in v2 format. For edge devices, split into shards:
   ```bash
   python scripts/prepare_checkpoint.py split --input model-v2.pt --output shards/
   ```

2. **Initialize Model Architecture** — The deploy script loads the HuggingFace config and instantiates a TinyChat model with pre-allocated KV caches.

3. **Load Quantized Weights** — INT4-packed weights are loaded into WQLinear modules that dispatch to CUDA GEMM kernels.

4. **Apply Kernel Optimizations** — Attention layers are replaced with fused QKV implementations; normalization layers get CUDA-accelerated RMSNorm. A warmup pass compiles kernels.

5. **Configure Prompt Template** — The correct chat template is auto-selected based on model type and path (LLaMA-2, LLaMA-3, Vicuna, Qwen, Falcon, MPT).

6. **Run Interactive Generation** — Enter a chat loop with streaming token output and timing statistics (TTFT and per-token speed).

### Edge Device Deployment

For NVIDIA Jetson Orin or other memory-constrained devices:

```bash
# First split the checkpoint
python scripts/prepare_checkpoint.py split \
    --input model-awq-w4-g128-v2.pt \
    --output model-shards/

# Deploy with memory-efficient loading
python scripts/deploy.py \
    --model_type llama \
    --model_path meta-llama/Llama-2-7b-chat-hf \
    --quant_path model-shards/ \
    --mem_efficient_load \
    --max_seq_len 1024
```

### Supported Models

| Architecture | Model Types | Fused Kernels |
|-------------|-------------|---------------|
| LLaMA | LLaMA-2, LLaMA-3, Vicuna, LLaVA | Yes |
| Qwen | Qwen, Qwen2 | Yes |
| Falcon | Falcon-7B, Falcon-40B | No |
| MPT | MPT-7B, MPT-7B-Chat | No |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures and Google-style docstrings.

---

## References

- [llm-awq repository](https://github.com/mit-han-lab/llm-awq) — Original AWQ implementation including TinyChat
- [TinyChat blog post](https://hanlab.mit.edu/blog/tinychat20) — TinyChat 2.0 architecture and benchmarks
- [AWQ paper](https://arxiv.org/abs/2306.00978) — "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"

---

## License

This workflow is based on the [llm-awq](https://github.com/mit-han-lab/llm-awq) project by MIT HAN Lab, licensed under the MIT License.
