import time
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm")
app = modal.App("kv-offload-bench-sweep", image=image)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

MODEL = "Qwen/Qwen2.5-7B-Instruct"
PROMPT_LENS = [2000, 4000, 6000, 8000]
BATCHES = [1, 8, 32]
OUT_TOKENS = 128

@app.function(gpu="L4", timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def sweep():
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, max_model_len=8192 + 64, gpu_memory_utilization=0.90)
    tok = llm.get_tokenizer()
    ids = tok.encode("The quick brown fox jumps over the lazy dog. " * 3000)
    sp = SamplingParams(max_tokens=OUT_TOKENS, temperature=0, ignore_eos=True)
    rows = []
    for n in PROMPT_LENS:
        body = tok.decode(ids[:n]) + "\nSummarize the text above."
        for b in BATCHES:
            prompts = [f"Request {n}-{b}-{i}: " + body for i in range(b)]
            t0 = time.perf_counter()
            llm.generate(prompts, sp)
            dt = time.perf_counter() - t0
            row = (n, b, round(dt, 2), round(b * OUT_TOKENS / dt, 1),
                   round(b * (n + OUT_TOKENS) / dt, 1))
            print(row, flush=True)
            rows.append(row)
    hf_cache.commit()
    return rows

@app.local_entrypoint()
def main():
    import os
    rows = sweep.remote()
    os.makedirs("results", exist_ok=True)
    with open("results/sweep.csv", "w") as f:
        f.write("prompt_tokens,batch,total_s,output_tok_per_s,total_tok_per_s\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")