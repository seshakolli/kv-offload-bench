import time
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm")
app = modal.App("kv-offload-bench-concurrent", image=image)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

MODEL = "Qwen/Qwen2.5-7B-Instruct"
CHATS = 16
CONTEXT = 5000
TURNS = 4
OUT_TOKENS = 128

@app.function(gpu="L4", memory=32768, timeout=2400,
              volumes={"/root/.cache/huggingface": hf_cache})
def run(offload_gb: float):
    from vllm import LLM, SamplingParams
    kw = {}
    if offload_gb > 0:
        kw = dict(kv_offloading_size=offload_gb, kv_offloading_backend="native")
    llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.90, **kw)
    tok = llm.get_tokenizer()
    body = tok.decode(tok.encode("The quick brown fox jumps over the lazy dog. " * 1500)[:CONTEXT])
    user_msg = " Please continue analyzing the document above in more detail." * 8
    reply = " Here is a further point about the document and what it implies." * 8
    sp = SamplingParams(max_tokens=OUT_TOKENS, temperature=0, ignore_eos=True)
    hist = [f"Conversation {c}: " + body for c in range(CHATS)]
    rows = []
    for t in range(TURNS):
        hist = [h + f"\nUser {t}:" + user_msg for h in hist]
        t0 = time.perf_counter()
        llm.generate(hist, sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        hist = [h + "\nAssistant:" + reply for h in hist]
        row = (offload_gb, t, round(dt, 2), round(CHATS * OUT_TOKENS / dt, 1))
        print(f"offload={offload_gb}GB turn={t} time={row[2]}s out_tok_per_s={row[3]}", flush=True)
        rows.append(row)
    hf_cache.commit()
    return rows

@app.local_entrypoint()
def main(offload_gb: float = 0):
    import os
    rows = run.remote(offload_gb)
    os.makedirs("results", exist_ok=True)
    name = "concurrent_offload.csv" if offload_gb > 0 else "concurrent_no_offload.csv"
    with open(f"results/{name}", "w") as f:
        f.write("offload_gb,turn,turn_time_s,output_tok_per_s\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")