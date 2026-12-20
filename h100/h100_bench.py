"""H100 rerun of kv-offload-bench multi-turn TTFT and concurrent load.

Same workload as multiturn.py / concurrent_load.py (5k-token context, 4 turns,
round-robin for multi-turn, all chats at once for concurrent), but on 1x H100
with a configurable model so the GPU KV cache is smaller than the working set.

    modal run h100/h100_bench.py --kind multiturn --offload-gb 0
    modal run h100/h100_bench.py --kind concurrent --offload-gb 32
Outputs: results/h100/<kind>_<model tag>_<no_offload|offload_Ngb>.csv (+ .json meta)
"""
import time
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm")
app = modal.App("kv-offload-bench-h100", image=image)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

CONTEXT = 5000
TURNS = 4
OUT_TOKENS = 128


@app.function(gpu="H100", memory=65536, timeout=3600,
              volumes={"/root/.cache/huggingface": hf_cache})
def run(kind: str, offload_gb: float, model: str, chats: list, gpu_util: float):
    import json, subprocess, traceback
    try:
        return json.dumps(_run(kind, offload_gb, model, chats, gpu_util))
    except Exception:
        tb = traceback.format_exc()
        print("=== REMOTE ERROR ===\n" + tb, flush=True)
        raise RuntimeError("remote run failed:\n" + tb) from None


def _run(kind, offload_gb, model, chats, gpu_util):
    import subprocess, torch, vllm
    from vllm import LLM, SamplingParams
    started = time.time()
    q = ("name,memory.total,driver_version,pcie.link.gen.max,pcie.link.gen.current,"
         "pcie.link.width.max,pcie.link.width.current")
    smi = subprocess.check_output(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                                  text=True).strip()
    meta = {"kind": kind, "model": model, "offload_gb": offload_gb, "gpu_util": gpu_util,
            "chats": chats, "nvidia_smi": dict(zip(q.split(","), [s.strip() for s in smi.split(",")])),
            "vllm": vllm.__version__, "torch": str(torch.__version__)}
    kw = {}
    if offload_gb > 0:
        kw = dict(kv_offloading_size=offload_gb, kv_offloading_backend="native")
    llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=gpu_util, **kw)
    cc = llm.llm_engine.vllm_config.cache_config
    meta["num_gpu_blocks"] = cc.num_gpu_blocks
    meta["block_size"] = cc.block_size
    meta["gpu_kv_cache_tokens"] = (cc.num_gpu_blocks or 0) * cc.block_size
    tok = llm.get_tokenizer()
    body = tok.decode(tok.encode("The quick brown fox jumps over the lazy dog. " * 1500)[:CONTEXT])
    user_msg = " Please continue analyzing the document above in more detail." * 8
    reply = " Here is a further point about the document and what it implies." * 8
    rows = []
    if kind == "multiturn":
        sp = SamplingParams(max_tokens=1, temperature=0)
        for n in chats:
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
                print(f"offload={offload_gb}GB chats={n} turn={t} "
                      f"mean_ttft={sum(turn)/len(turn):.3f}s", flush=True)
    elif kind == "concurrent":
        sp = SamplingParams(max_tokens=OUT_TOKENS, temperature=0, ignore_eos=True)
        n = chats[0]
        hist = [f"Conversation {c}: " + body for c in range(n)]
        for t in range(TURNS):
            hist = [h + f"\nUser {t}:" + user_msg for h in hist]
            t0 = time.perf_counter()
            llm.generate(hist, sp, use_tqdm=False)
            dt = time.perf_counter() - t0
            hist = [h + "\nAssistant:" + reply for h in hist]
            row = (offload_gb, t, round(dt, 2), round(n * OUT_TOKENS / dt, 1))
            print(f"offload={offload_gb}GB turn={t} time={row[2]}s out_tok_per_s={row[3]}", flush=True)
            rows.append(row)
    else:
        raise ValueError(kind)
    meta["gpu_seconds"] = round(time.time() - started, 1)
    hf_cache.commit()
    return {"rows": rows, "meta": meta}


@app.local_entrypoint()
def main(kind: str = "multiturn", offload_gb: float = 0,
         model: str = "Qwen/Qwen2.5-32B-Instruct", chats: str = "",
         gpu_util: float = 0.90, tag: str = ""):
    import json, os
    ns = [int(x) for x in chats.split(",")] if chats else ([4, 16] if kind == "multiturn" else [16])
    res = json.loads(run.remote(kind, offload_gb, model, ns, gpu_util))
    out_dir = os.path.join("results", "h100")
    os.makedirs(out_dir, exist_ok=True)
    mtag = tag or model.split("/")[-1].replace("Qwen2.5-", "").replace("-Instruct", "").lower()
    name = f"{kind}_{mtag}_" + (f"offload_{offload_gb:g}gb" if offload_gb > 0 else "no_offload")
    header = ("offload_gb,chats,turn,chat_id,ttft_s" if kind == "multiturn"
              else "offload_gb,turn,turn_time_s,output_tok_per_s")
    with open(os.path.join(out_dir, name + ".csv"), "w") as f:
        f.write(header + "\n")
        for r in res["rows"]:
            f.write(",".join(map(str, r)) + "\n")
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(res["meta"], f, indent=2)
    print("wrote", os.path.join(out_dir, name + ".csv"), res["meta"])
