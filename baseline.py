import time
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm")
app = modal.App("kv-offload-bench-baseline", image=image)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

MODEL = "Qwen/Qwen2.5-7B-Instruct"
PROMPT_LENS = [1000, 2000, 4000, 6000]

@app.function(gpu="L4", timeout=1800, volumes={"/root/.cache/huggingface": hf_cache})
def bench():
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.90)
    tok = llm.get_tokenizer()
    base = "The quick brown fox jumps over the lazy dog. " * 2000
    ids = tok.encode(base)
    results = []
    for n in PROMPT_LENS:
        prompt = tok.decode(ids[:n]) + "\nSummarize the text above."
        # TTFT proxy: prefill + 1 token
        t0 = time.perf_counter()
        llm.generate([prompt], SamplingParams(max_tokens=1, temperature=0))
        ttft = time.perf_counter() - t0
        # Throughput: batch of 8, 128 output tokens each
        t0 = time.perf_counter()
        outs = llm.generate([prompt] * 8, SamplingParams(max_tokens=128, temperature=0, ignore_eos=True))
        dt = time.perf_counter() - t0
        gen = sum(len(o.outputs[0].token_ids) for o in outs)
        results.append((n, round(ttft, 3), round(gen / dt, 1)))
    hf_cache.commit()
    return results

@app.local_entrypoint()
def main():
    print("prompt_tokens, ttft_s, output_tok_per_s")
    for r in bench.remote():
        print(r)