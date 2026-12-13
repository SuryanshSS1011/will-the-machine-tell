"""Serve the two judges and Llama-3.3-70B on Modal with vLLM's OpenAI-compatible API.

    modal secret create wmt-vllm VLLM_API_KEY=<long random string>    # once; the same key goes in .env
    modal secret create huggingface HF_TOKEN=<token>                    # Llama only (gated)
    modal deploy scripts/modal_serve.py

Modal prints one URL per function, like https://<workspace>--wmt-serve-gptoss.modal.run. Add /v1 and export them as
VLLM_GPTOSS_URL, VLLM_QWEN_URL and VLLM_LLAMA_URL. The first request downloads the weights into a cached volume
(5 to 15 minutes); later starts reuse it. Containers scale to zero after 5 idle minutes, and `modal app stop wmt-serve`
stops everything at once. gpt-oss runs on an H200, Qwen on two H200s, Llama on two H100s, and Gemma and Mistral on one H100 each.

Weights are the checkpoints' own precision (bf16; gpt-oss ships in MXFP4), and sampling comes from each checkpoint's
generation_config.json, as in scripts/cluster_serve.sh. The image pins match the gpt-oss server that worked in
swarm-investigators (vLLM 0.10.2 needs transformers>=4.55.2 and predates 5.x).
"""

import subprocess

import modal

MINUTES = 60

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.10.2", "transformers>=4.55.2,<4.57", "hf-transfer==0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
# Qwen3-Next needs a newer vLLM and transformers than gpt-oss's calibrated stack, so it gets its own image.
next_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers>=4.57,<4.58", "hf-transfer==0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
app = modal.App("wmt-serve")

common = {
    "image": image,
    "timeout": 12 * 60 * MINUTES,
    "scaledown_window": 5 * MINUTES,
    "volumes": {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    "secrets": [modal.Secret.from_name("wmt-vllm")],
}
with_hf = {**common, "secrets": [*common["secrets"], modal.Secret.from_name("huggingface")]}  # gated checkpoints


def _vllm(model, tp=1, max_len=16384, extra=()):
    import os

    cmd = [
        "vllm",
        "serve",
        model,
        "--served-model-name",
        model,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--tensor-parallel-size",
        str(tp),
        "--max-model-len",
        str(max_len),
        "--gpu-memory-utilization",
        "0.92",
        "--enable-prefix-caching",
        "--seed",
        "467",
        "--api-key",
        os.environ["VLLM_API_KEY"],
        *extra,
    ]
    subprocess.Popen(cmd)


@app.function(gpu="H200", **common)  # on one H100, the 66 GB of weights leave no room for the KV cache
@modal.concurrent(max_inputs=128)
@modal.web_server(port=8000, startup_timeout=25 * MINUTES)
def gptoss():
    _vllm("openai/gpt-oss-120b")


@app.function(gpu="H200:2", **{**common, "image": next_image})  # 160 GB of bf16 weights
@modal.concurrent(max_inputs=128)
@modal.web_server(port=8000, startup_timeout=30 * MINUTES)
def qwen():
    _vllm("Qwen/Qwen3-Next-80B-A3B-Instruct", tp=2)


@app.function(gpu="H100:2", **with_hf)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=30 * MINUTES)
def llama():
    _vllm("meta-llama/Llama-3.3-70B-Instruct", tp=2)


@app.function(gpu="H100", **with_hf)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=25 * MINUTES)
def gemma():
    _vllm("google/gemma-3-27b-it")


@app.function(gpu="H100", **with_hf)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=25 * MINUTES)
def mistral():
    # Mistral's model card serves this checkpoint in its native format.
    _vllm(
        "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        extra=("--tokenizer-mode", "mistral", "--config-format", "mistral", "--load-format", "mistral"),
    )
