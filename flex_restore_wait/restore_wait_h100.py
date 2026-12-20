"""Do FlexAttention request-ID uploads wait behind KV restores?

vLLM issue #72282, measured on 1x NVIDIA L4 (PCIe) on Modal, at the head of
PR #69923. Runs a multi-turn chat workload with FlexAttention, with and
without the OffloadingConnector, and records every request-ID (doc_ids)
upload and every KV offload transfer on one CUDA-event timeline.

Run from the repo root (Windows PowerShell is fine):
    python -m modal run flex_restore_wait/restore_wait.py --offload-gb 10
Flags: --offload-gb, --no-offload, --offload-only, --mode, --chats, --turns,
       --context, --chunk, --sync-load-mb, --force-dma, --profile,
       --backend, --skip-microbench, --gpu-util
Outputs: results/flex_restore_wait/*.csv (+ *.json, optional trace)
"""
import os
import time
import modal

# ---- pinned versions ---------------------------------------------------------
PR_SHA = "3b43165ad6f28c6a7d8a724be0eed5d4c4d7fc15"      # nilig:perf/query-offsets-sm-copy
MERGE_BASE = "5825389b3f6322125438f126974bd2264b9067cb"  # PR merge-base with vllm main
WHEEL_URL = (f"https://wheels.vllm.ai/{MERGE_BASE}/"
             "vllm-0.35.0rc1.dev40%2Bg5825389b3-cp38-abi3-manylinux_2_28_x86_64.whl")
# The PR only changes these runtime files (plus tests/docs/CI); no csrc/ changes,
# so the merge-base wheel's compiled kernels are correct for the PR head.
PR_FILES = {
    "vllm/v1/attention/backends/mla/indexer.py":
        "1480e3ed8b0fe8c22e27359e9278a6953ebb12b33c24b25ba35bc03fc64c16ed",
    "vllm/v1/worker/gpu/buffer_utils.py":
        "bfbccbb37910ef15112b7e2ae0b6204d0214c0a51b37087942793621e0e37bd5",
    "vllm/v1/worker/gpu/model_runner.py":
        "10426cf45deaae5978a4ed88f2a56a9d755dd4e34b9f2593d78c262c183eba6d",
    "vllm/v1/worker/gpu/pcp_manager.py":
        "7bc18838637d6a24ded71568fec165f18430f03a1ae35f3d57d7f6821cf51e4e",
}
RAW = f"https://raw.githubusercontent.com/nilig/vllm/{PR_SHA}"
_SP = ("$(python -c \"import importlib.util,os;"
       "print(os.path.dirname(importlib.util.find_spec('vllm').origin))\")")
OVERLAY = " && ".join(
    [f"SP={_SP}"]
    + [f"curl -fsSL {RAW}/{p} -o $SP/{p[len('vllm/'):]}" for p in PR_FILES]
    # Drop the wheel's stale bytecode for the overlaid files and recompile with
    # hash-checked .pyc, so Python can't run merge-base code against PR-head source
    # (image builds can normalize mtimes, which fools timestamp-based .pyc checks).
    + [f"rm -f $SP/{os.path.dirname(p[len('vllm/'):])}/__pycache__/"
       f"{os.path.splitext(os.path.basename(p))[0]}.*.pyc" for p in PR_FILES]
    + ["python -m compileall -q -f --invalidation-mode checked-hash "
       + " ".join(f"$SP/{p[len('vllm/'):]}" for p in PR_FILES)]
    + [f"echo {PR_SHA} > $SP/PR69923_SHA"])

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install("torch==2.14.0", index_url="https://download.pytorch.org/whl/cu132")
    .pip_install(WHEEL_URL)
    .run_commands(OVERLAY)
    .env({"VLLM_ENABLE_V1_MULTIPROCESSING": "0"})  # engine in-process so hooks see it
)
app = modal.App("kv-offload-bench-flex-restore-wait", image=image)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

MODEL = "Qwen/Qwen2.5-7B-Instruct"
WAIT_THRESH_MS = (0.12, 1.0)  # 0.12 ms = bound in Etelis's H200 real replay


# ---- helpers that run inside the container -----------------------------------
def _verify_install():
    import hashlib, os, importlib.util
    root = os.path.dirname(os.path.dirname(importlib.util.find_spec("vllm").origin))
    bad = []
    for p, want in PR_FILES.items():
        with open(os.path.join(root, p), "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != want:
                bad.append(p)
    if bad:
        raise RuntimeError(f"PR #69923 overlay mismatch: {bad}")
    # Source on disk is right; also make sure the *loaded bytecode* is the PR's
    # (SmMetadataCopy only exists at the PR head), not stale merge-base .pyc.
    import vllm.v1.worker.gpu.buffer_utils as bu
    if not hasattr(bu, "SmMetadataCopy"):
        raise RuntimeError("Stale vLLM bytecode: PR #69923 code is not what runs")
    return PR_SHA


def _device_info():
    import ctypes, subprocess, torch
    info = {"gpu": torch.cuda.get_device_name(0),
            "capability": "%d.%d" % torch.cuda.get_device_capability(0),
            "torch": str(torch.__version__), "torch_cuda": torch.version.cuda}
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        cu.cuInit(0)
        dev, val = ctypes.c_int(), ctypes.c_int()
        cu.cuDeviceGet(ctypes.byref(dev), 0)
        cu.cuDeviceGetAttribute(ctypes.byref(val), 40, dev)  # CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT
        info["async_engine_count"] = val.value
    except Exception as e:  # noqa: BLE001
        info["async_engine_count"] = f"error: {e}"
    q = ("name,driver_version,memory.total,pcie.link.gen.max,pcie.link.gen.current,"
         "pcie.link.width.max,pcie.link.width.current")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], text=True)
        info["nvidia_smi"] = dict(zip(q.split(","), [s.strip() for s in out.split(",")]))
    except Exception as e:  # noqa: BLE001
        info["nvidia_smi"] = f"error: {e}"
    return info


def _microbench(reps=12):
    """PCIe bandwidth + Etelis-style forced overlap (2 GiB blocker, 257-token IDs)."""
    import statistics, torch
    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    n = 2 << 30
    host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    gpu = torch.empty(n, dtype=torch.uint8, device="cuda")
    out = {}
    for name, fn in (("h2d", lambda: gpu.copy_(host, non_blocking=True)),
                     ("d2h", lambda: host.copy_(gpu, non_blocking=True))):
        ts = []
        for _ in range(3):
            a, b = ev(), ev()
            a.record(); fn(); b.record(); b.synchronize()
            ts.append(a.elapsed_time(b))
        out[f"{name}_GBps"] = round(n / (min(ts) / 1e3) / 1e9, 2)
    ids = torch.repeat_interleave(torch.arange(2, dtype=torch.int32),
                                  torch.tensor([129, 128])).pin_memory()  # 257 tokens
    side = torch.cuda.Stream()
    for blocker in ("none", "h2d", "d2h"):
        ws = []
        for _ in range(reps):
            torch.cuda.synchronize()
            if blocker != "none":
                with torch.cuda.stream(side):
                    if blocker == "h2d":
                        gpu.copy_(host, non_blocking=True)
                    else:
                        host.copy_(gpu, non_blocking=True)
            a, b = ev(), ev()
            a.record(); ids.to("cuda", non_blocking=True); b.record(); b.synchronize()
            ws.append(a.elapsed_time(b))
        torch.cuda.synchronize()
        out[f"forced_{blocker}_p50_ms"] = round(statistics.median(ws), 4)
        out[f"forced_{blocker}_max_ms"] = round(max(ws), 4)
        out[f"forced_{blocker}_hits_gt_1ms"] = sum(w > 1.0 for w in ws)
    del host, gpu
    torch.cuda.empty_cache()
    if hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()
    return out


class Recorder:
    """Collects CUDA events for doc_ids uploads and offload transfers."""

    def __init__(self, torch):
        self.torch, self.active, self.tag = torch, False, {}
        self.uploads, self.transfers, self.paths = [], [], {}
        self.t0, self.seq = None, 0
        self.up_rows, self.tr_rows = [], []

    def start(self):
        self.t0 = self.torch.cuda.Event(enable_timing=True)
        self.t0.record()
        self.active = True

    def ev(self):
        return self.torch.cuda.Event(enable_timing=True)

    def resolve(self):
        """Sync once, turn pending events into ms on the t0 timeline."""
        self.torch.cuda.synchronize()
        ms = lambda e: self.t0.elapsed_time(e)  # noqa: E731
        for u in self.uploads:
            s, e = ms(u.pop("e0")), ms(u.pop("e1"))
            u.update(t_issue_ms=round(s, 4), t_done_ms=round(e, 4), wait_ms=round(e - s, 4))
            self.up_rows.append(u)
        for t in self.transfers:
            s, e = ms(t.pop("e0")), ms(t.pop("e1"))
            dur = e - s
            t.update(t_start_ms=round(s, 4), t_end_ms=round(e, 4), dur_ms=round(dur, 4),
                     GBps=round(t["bytes"] / (dur / 1e3) / 1e9, 2) if dur > 0 else "")
            self.tr_rows.append(t)
        self.uploads, self.transfers = [], []


def _install_hooks(rec):
    """Hook 1: flex_attention.async_tensor_h2d (only caller: _offsets_to_doc_ids_tensor).
    Hook 2: SingleDirectionOffloadingHandler.transfer_async -> wrap _swap_blocks_batch."""
    import functools, time as _t
    import torch
    import vllm.v1.attention.backends.flex_attention as fa
    from vllm.v1.kv_offload.cpu import gpu_worker as gw

    orig_h2d = fa.async_tensor_h2d

    def h2d(data, device=None, dtype=None, out=None):
        if not rec.active or torch.cuda.is_current_stream_capturing():
            return orig_h2d(data, device=device, dtype=dtype, out=out)
        if isinstance(data, torch.Tensor) and not data.is_pinned():
            data = data.pin_memory()  # same staging orig does; keeps CPU work outside e0..e1
        s = torch.cuda.current_stream()
        e0, e1 = rec.ev(), rec.ev()
        c0 = _t.perf_counter()
        e0.record(s)
        res = orig_h2d(data, device=device, dtype=dtype, out=out)
        e1.record(s)
        rec.seq += 1
        rec.uploads.append(dict(rec.tag, seq=rec.seq, num_tokens=int(data.numel()),
                                num_reqs=int(data[-1]) + 1 if data.numel() else 0,
                                cpu_s=round(c0, 6), e0=e0, e1=e1))
        return res

    fa.async_tensor_h2d = h2d

    orig_ta = gw.SingleDirectionOffloadingHandler.transfer_async

    def ta(self, job_id, device_ptrs, cpu_spec):
        if not getattr(self, "_rw_wrapped", False):
            fn = self._swap_blocks_batch
            path = "triton_sm" if isinstance(fn, functools.partial) else "dma_copy_engine"
            direction = "d2h_store" if self.gpu_to_cpu else "h2d_restore"
            rec.paths[f"{direction}#{id(self)}"] = path

            def wrapped(src, dst, sizes, **kw):
                if not rec.active:
                    return fn(src, dst, sizes, **kw)
                st = torch.cuda.current_stream()  # the transfer stream
                e0, e1 = rec.ev(), rec.ev()
                e0.record(st)
                r = fn(src, dst, sizes, **kw)
                e1.record(st)
                rec.transfers.append(dict(rec.tag, direction=direction, path=path,
                                          bytes=int(sizes.sum()), n_ops=int(sizes.numel()),
                                          cpu_s=round(_t.perf_counter(), 6), e0=e0, e1=e1))
                return r

            self._swap_blocks_batch = wrapped
            self._rw_wrapped = True
        return orig_ta(self, job_id, device_ptrs, cpu_spec)

    gw.SingleDirectionOffloadingHandler.transfer_async = ta


def _annotate_overlap(up_rows, tr_rows):
    for u in up_rows:
        key = (u["config"], u["mode"])
        r_in = [t for t in tr_rows if (t["config"], t["mode"]) == key
                and t["direction"] == "h2d_restore"
                and t["t_start_ms"] <= u["t_issue_ms"] < t["t_end_ms"]]
        s_in = [t for t in tr_rows if (t["config"], t["mode"]) == key
                and t["direction"] == "d2h_store"
                and t["t_start_ms"] <= u["t_issue_ms"] < t["t_end_ms"]]
        u["restore_inflight"] = int(bool(r_in))
        u["restore_inflight_bytes"] = sum(t["bytes"] for t in r_in)
        u["restore_remaining_ms"] = round(max((t["t_end_ms"] - u["t_issue_ms"] for t in r_in),
                                              default=0.0), 4)
        u["store_inflight"] = int(bool(s_in))


def _pct(xs, q):
    import numpy as np
    return round(float(np.percentile(xs, q)), 4) if len(xs) else ""


def _summarize(cfg, mode, ups, trs, ttft):
    w = [u["wait_ms"] for u in ups]
    wi = [u["wait_ms"] for u in ups if u["restore_inflight"]]
    wn = [u["wait_ms"] for u in ups if not u["restore_inflight"]]
    rs = [t for t in trs if t["direction"] == "h2d_restore"]
    t0 = [r["ttft_s"] for r in ttft if r["turn"] == 0]
    tr = [r["ttft_s"] for r in ttft if r["turn"] > 0]
    row = dict(config=cfg, mode=mode, n_uploads=len(w),
               n_restore_inflight=len(wi),
               frac_restore_inflight=round(len(wi) / len(w), 4) if w else "",
               wait_p50_ms=_pct(w, 50), wait_p99_ms=_pct(w, 99),
               wait_max_ms=round(max(w), 4) if w else "",
               inflight_wait_p50_ms=_pct(wi, 50), inflight_wait_p99_ms=_pct(wi, 99),
               no_inflight_wait_p50_ms=_pct(wn, 50), no_inflight_wait_p99_ms=_pct(wn, 99))
    for th in WAIT_THRESH_MS:
        row[f"n_wait_gt_{th}ms"] = sum(x > th for x in w)
    row.update(n_restores=len(rs),
               restore_GiB=round(sum(t["bytes"] for t in rs) / 2**30, 3),
               restore_dur_p50_ms=_pct([t["dur_ms"] for t in rs], 50),
               restore_dur_max_ms=round(max((t["dur_ms"] for t in rs), default=0), 3),
               n_stores=sum(t["direction"] == "d2h_store" for t in trs),
               ttft_turn0_mean_s=round(sum(t0) / len(t0), 4) if t0 else "",
               ttft_later_mean_s=round(sum(tr) / len(tr), 4) if tr else "",
               ttft_later_p50_s=_pct(tr, 50), ttft_later_p99_s=_pct(tr, 99))
    return row


@app.function(gpu="H100", memory=32768, timeout=3600,
              volumes={"/root/.cache/huggingface": hf_cache})
def run(offload_gb: float, opts: dict):
    # Re-raise remote errors as plain text: a torch exception can't be unpickled
    # on a laptop without torch, which hides the real traceback.
    import traceback
    try:
        res = _run(offload_gb, opts)
    except Exception:
        tb = traceback.format_exc()
        print("=== REMOTE ERROR ===\n" + tb, flush=True)
        raise RuntimeError("remote run failed:\n" + tb) from None
    # Results go back to a laptop without torch/numpy: send plain JSON types only
    # (e.g. torch.__version__ is a torch.TorchVersion, not a str).
    import json
    return json.loads(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _run(offload_gb: float, opts: dict):
    import os, gzip
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    started = time.time()
    pr = _verify_install()
    import torch
    dev = _device_info()
    dev["pr_sha"] = pr
    print("device:", dev, flush=True)
    if not opts["skip_microbench"]:
        dev["microbench"] = _microbench()
        print("microbench:", dev["microbench"], flush=True)

    from vllm.v1.kv_offload.cpu import gpu_worker as gw
    if opts["force_dma"]:
        # Put CPU->GPU restores on the copy engine (the H2D path the doc_ids copy uses).
        gw._select_swap_blocks_fn = lambda *a, **k: gw.ops.swap_blocks_batch

    import vllm
    from vllm import LLM, SamplingParams
    dev["vllm_version"] = vllm.__version__
    cfg = (f"offload_{offload_gb:g}gb" if offload_gb > 0 else "no_offload") + \
          ("_dma" if opts["force_dma"] and offload_gb > 0 else "") + \
          opts.get("suffix", "")
    kw = dict(model=MODEL, max_model_len=8192, gpu_memory_utilization=opts["gpu_util"],
              attention_config={"backend": opts["backend"]}, disable_log_stats=False)
    if opts["chunk"]:
        kw["max_num_batched_tokens"] = opts["chunk"]
    if offload_gb > 0:
        extra = {"cpu_bytes_to_use": int(offload_gb * (1 << 30))}
        if opts["sync_load_mb"]:
            extra["sync_load_budget_bytes"] = int(opts["sync_load_mb"] * (1 << 20))
        # Same connector config vllm/config/vllm.py builds for kv_offloading_backend="native".
        kw["kv_transfer_config"] = {"kv_connector": "OffloadingConnector",
                                    "kv_role": "kv_both",
                                    "kv_connector_extra_config": extra}
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    body = tok.decode(tok.encode("The quick brown fox jumps over the lazy dog. " * 1500)
                      [:opts["context"]])
    user_msg = " Please continue analyzing the document above in more detail." * 8
    reply = " Here is a further point about the document and what it implies." * 8
    sp = SamplingParams(max_tokens=1, temperature=0)

    # Warm up torch.compile / Flex block-mask shapes, then forget the cache.
    llm.generate([f"warmup {i} " + body[: 400 * (i + 1)] for i in range(4)], sp, use_tqdm=False)

    def reset():
        try:
            llm.reset_prefix_cache(reset_connector=True)
        except Exception as e:  # noqa: BLE001
            print("reset_prefix_cache failed:", e, flush=True)

    rec = Recorder(torch)
    _install_hooks(rec)
    rec.start()
    ttft, trace = [], None
    modes = ["sequential", "concurrent"] if opts["mode"] == "both" else [opts["mode"]]
    for mode in modes:
        reset()
        hist = [f"Conversation {mode}-{c}: " + body for c in range(opts["chats"])]
        for t in range(opts["turns"]):
            rec.tag = dict(config=cfg, mode=mode, turn=t)
            if mode == "sequential":   # round-robin, one chat at a time (multiturn.py)
                for c in range(len(hist)):
                    hist[c] += f"\nUser {t}:" + user_msg
                    t0 = time.perf_counter()
                    llm.generate([hist[c]], sp, use_tqdm=False)
                    ttft.append(dict(config=cfg, mode=mode, turn=t, chat=c,
                                     ttft_s=round(time.perf_counter() - t0, 4), turn_wall_s=""))
                    hist[c] += "\nAssistant:" + reply
            else:                      # all chats submitted together
                hist = [h + f"\nUser {t}:" + user_msg for h in hist]
                prof = None
                if opts["profile"] and t == 1:
                    from torch.profiler import profile, ProfilerActivity
                    prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
                    prof.__enter__()
                t0 = time.perf_counter()
                outs = llm.generate(hist, sp, use_tqdm=False)
                wall = round(time.perf_counter() - t0, 4)
                if prof is not None:
                    prof.__exit__(None, None, None)
                    prof.export_chrome_trace("/tmp/trace.json")
                    with open("/tmp/trace.json", "rb") as f:
                        trace = gzip.compress(f.read())
                for c, o in enumerate(outs):
                    m = getattr(o, "metrics", None)
                    ftl = getattr(m, "first_token_latency", None) if m is not None else None
                    ttft.append(dict(config=cfg, mode=mode, turn=t, chat=c,
                                     ttft_s=round(ftl, 4) if ftl else wall, turn_wall_s=wall))
                hist = [h + "\nAssistant:" + reply for h in hist]
            rec.resolve()
            lt = [r["ttft_s"] for r in ttft if r["mode"] == mode and r["turn"] == t]
            print(f"{cfg} {mode} turn={t} mean_ttft={sum(lt)/len(lt):.3f}s "
                  f"uploads={sum(1 for u in rec.up_rows if u['mode']==mode and u['turn']==t)} "
                  f"transfers={sum(1 for x in rec.tr_rows if x['mode']==mode and x['turn']==t)}",
                  flush=True)
    rec.active = False
    _annotate_overlap(rec.up_rows, rec.tr_rows)
    summary = [_summarize(cfg, m, [u for u in rec.up_rows if u["mode"] == m],
                          [x for x in rec.tr_rows if x["mode"] == m],
                          [r for r in ttft if r["mode"] == m]) for m in modes]
    dev["swap_paths"] = sorted(set(rec.paths.values()) | set(
        f"{k.split('#')[0]}={v}" for k, v in rec.paths.items()))
    dev["opts"], dev["offload_gb"] = opts, offload_gb
    dev["gpu_seconds"] = round(time.time() - started, 1)
    if summary and not summary[0]["n_uploads"]:
        print("WARNING: no doc_ids uploads recorded -> FlexAttention path not exercised",
              flush=True)
    for s in summary:
        print("summary:", s, flush=True)
    hf_cache.commit()
    return dict(config=cfg, uploads=rec.up_rows, transfers=rec.tr_rows, ttft=ttft,
                summary=summary, device=dev, trace=trace)


def _write_csv(path, rows):
    import csv
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


@app.local_entrypoint()
def main(offload_gb: float = 10, no_offload: bool = False, offload_only: bool = False,
         suffix: str = "_h100",
         mode: str = "both", chats: int = 16, turns: int = 4, context: int = 5000,
         chunk: int = 0, sync_load_mb: float = 0, force_dma: bool = False,
         profile: bool = False, backend: str = "FLEX_ATTENTION",
         skip_microbench: bool = False, gpu_util: float = 0.90):
    import json, os
    opts = dict(mode=mode, chats=chats, turns=turns, context=context, chunk=chunk,
                sync_load_mb=sync_load_mb, force_dma=force_dma, profile=profile,
                backend=backend, skip_microbench=skip_microbench, gpu_util=gpu_util, suffix=suffix)
    if no_offload:
        jobs = [(0.0, opts)]
    elif offload_only:
        jobs = [(offload_gb, opts)]
    else:
        jobs = [(offload_gb, opts), (0.0, opts)]   # both configs, two L4s in parallel
    out_dir = os.path.join("results", "flex_restore_wait", "h100_run")
    os.makedirs(out_dir, exist_ok=True)
    all_summary = []
    for res in run.starmap(jobs):
        c = res["config"]
        _write_csv(os.path.join(out_dir, f"uploads_{c}.csv"), res["uploads"])
        _write_csv(os.path.join(out_dir, f"transfers_{c}.csv"), res["transfers"])
        _write_csv(os.path.join(out_dir, f"ttft_{c}.csv"), res["ttft"])
        with open(os.path.join(out_dir, f"device_{c}.json"), "w") as f:
            json.dump(res["device"], f, indent=2)
        if res["trace"]:
            with open(os.path.join(out_dir, f"trace_{c}.json.gz"), "wb") as f:
                f.write(res["trace"])
        all_summary += res["summary"]
        print(f"{c}: wrote results to {out_dir} "
              f"(GPU time {res['device']['gpu_seconds']} s)")
    _write_csv(os.path.join(out_dir, "summary.csv"), all_summary)
    for s in all_summary:
        print(s)
