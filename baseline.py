import time
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm")
app = modal.App("kv-offload-bench-baseline", image=image)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

MODEL = "Qwen/Qwen2.5-7B-Instruct"
PROMPT_LENS = [1000, 2000, 4000, 6000]
BATCH = 8

@app.function(gpu="L4", timeout=1800, volumes={"/root/.cache/huggingface": hf_cache})
def bench():
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.90)
    tok = llm.get_tokenizer()
    ids = tok.encode("The quick brown fox jumps over the lazy dog. " * 2000)
    results = []
    for n in PROMPT_LENS:
        body = tok.decode(ids[:n]) + "\nSummarize the text above."
        # Unique first token per request so no prefix cache hits
        t0 = time.perf_counter()
        llm.generate([f"Request ttft-{n}: " + body], SamplingParams(max_tokens=1, temperature=0))
        ttft = time.perf_counter() - t0
        prompts = [f"Request {n}-{i}: " + body for i in range(BATCH)]
        t0 = time.perf_counter()
        outs = llm.generate(prompts, SamplingParams(max_tokens=128, temperature=0, ignore_eos=True))
        dt = time.perf_counter() - t0
        gen = sum(len(o.outputs[0].token_ids) for o in outs)
        results.append((n, round(ttft, 3), round(gen / dt, 1), round(dt, 2)))
    hf_cache.commit()
    return results

@app.local_entrypoint()
def main():
    import os
    rows = bench.remote()
    os.makedirs("results", exist_ok=True)
    with open("results/baseline.csv", "w") as f:
        f.write("prompt_tokens,ttft_s,output_tok_per_s,batch_time_s\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")
            print(r)