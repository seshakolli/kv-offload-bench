import time
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm")
app = modal.App("kv-offload-bench-multiturn", image=image)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

MODEL = "Qwen/Qwen2.5-7B-Instruct"
CONV_COUNTS = [4, 16]
CONTEXT = 5000
TURNS = 4

@app.function(gpu="L4", memory=32768, timeout=1800,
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
    sp = SamplingParams(max_tokens=1, temperature=0)
    rows = []
    for n in CONV_COUNTS:
        llm.reset_prefix_cache()
        hist = [f"Conversation {n}-{c}: " + body for c in range(n)]
        for t in range(TURNS):
            for c in range(n):
                hist[c] += f"\nUser {t}:" + user_msg
                t0 = time.perf_counter()
                llm.generate([hist[c]], sp, use_tqdm=False)
                ttft = time.perf_counter() - t0
                hist[c] += "\nAssistant:" + reply
                rows.append((offload_gb, n, t, c, round(ttft, 3)))
            turn = [r[4] for r in rows if r[1] == n and r[2] == t]
            print(f"offload={offload_gb}GB chats={n} turn={t} mean_ttft={sum(turn)/len(turn):.3f}s", flush=True)
    hf_cache.commit()
    return rows

@app.local_entrypoint()
def main(offload_gb: float = 0):
    import os
    rows = run.remote(offload_gb)
    os.makedirs("results", exist_ok=True)
    name = f"multiturn_offload_{int(offload_gb)}gb.csv" if offload_gb > 0 else "multiturn_no_offload.csv"
    with open(f"results/{name}", "w") as f:
        f.write("offload_gb,chats,turn,chat_id,ttft_s\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")