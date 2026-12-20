"""Cheap H100 probe: image build, 32B download into hf-cache, GPU KV cache size."""
import modal

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("vllm").pip_install("huggingface_hub"))
app = modal.App("kv-offload-bench-h100-probe", image=image)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(cpu=4, memory=8192, timeout=3600,
              volumes={"/root/.cache/huggingface": hf_cache})
def download(model: str):
    import time
    from huggingface_hub import snapshot_download
    s = time.time()
    snapshot_download(model)
    hf_cache.commit()
    return round(time.time() - s, 1)


@app.function(gpu="H100", memory=65536, timeout=3600,
              volumes={"/root/.cache/huggingface": hf_cache})
def probe(model: str, gpu_util: float, max_model_len: int, download_32b: bool):
    import subprocess, time, vllm, torch, os
    t0 = time.time()
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,pcie.link.gen.max,"
         "pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current",
         "--format=csv,noheader"], text=True).strip()
    out = {"nvidia_smi": info, "vllm": vllm.__version__, "torch": torch.__version__}
    import threading
    dl = {}
    def _dl():
        from huggingface_hub import snapshot_download
        s = time.time()
        try:
            snapshot_download("Qwen/Qwen2.5-32B-Instruct")
            dl["ok"] = round(time.time() - s, 1)
        except Exception as e:  # noqa: BLE001
            dl["err"] = repr(e)
    th = threading.Thread(target=_dl) if download_32b else None
    if th:
        th.start()
    from vllm import LLM
    s = time.time()
    try:
        llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_util)
        cc = llm.llm_engine.vllm_config.cache_config
        out["num_gpu_blocks"] = cc.num_gpu_blocks
        out["block_size"] = cc.block_size
        out["kv_cache_memory_bytes"] = getattr(cc, "kv_cache_memory_bytes", None)
        out["kv_cache_tokens"] = (cc.num_gpu_blocks or 0) * cc.block_size
        out["engine_start_s"] = round(time.time() - s, 1)
    except Exception as e:  # noqa: BLE001
        import traceback
        out["engine_error"] = traceback.format_exc()[-3000:]
    if th:
        th.join()
        out["download_32b"] = dl
    out["total_s"] = round(time.time() - t0, 1)
    hf_cache.commit()
    import json as _j
    return _j.loads(_j.dumps(out, default=str))


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen2.5-32B-Instruct", gpu_util: float = 0.90,
         max_model_len: int = 8192, download_32b: bool = False, download_only: str = ""):
    import json
    if download_only:
        print("DOWNLOAD:", download_only, download.remote(download_only), "s")
        return
    print("PROBE:", json.dumps(probe.remote(model, gpu_util, max_model_len, download_32b), indent=2))
