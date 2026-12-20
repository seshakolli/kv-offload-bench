"""Summaries for the H100 runs (stdlib only). Prints markdown tables."""
import csv, glob, json, os
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

def pct(xs, q):
    xs = sorted(xs)
    if not xs: return None
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

def f(x, n=3): return "-" if x is None else f"{x:.{n}f}"
def rows(p): return list(csv.DictReader(open(p))) if os.path.exists(p) else []

print("## multi-turn (mean TTFT per turn, s)")
print("| config | chats | t0 | t1 | t2 | t3 | turns1-3 mean | file |\n|---|---:|---:|---:|---:|---:|---:|---|")
mt = {}
for p in sorted(glob.glob("results/h100/multiturn_32b_*.csv")) + ["results/multiturn_no_offload.csv", "results/multiturn_offload.csv"]:
    rs = rows(p)
    for n in (4, 16):
        m = []
        for t in range(4):
            v = [float(r["ttft_s"]) for r in rs if int(r["chats"]) == n and int(r["turn"]) == t]
            m.append(sum(v) / len(v) if v else None)
        later = [float(r["ttft_s"]) for r in rs if int(r["chats"]) == n and int(r["turn"]) > 0]
        mt[(p, n)] = m
        print(f"| {os.path.basename(p)} | {n} | " + " | ".join(f(x) for x in m) + f" | {f(sum(later)/len(later))} | {p} |")

print("\n## concurrent")
print("| file | t0 s | t1 s | t2 s | t3 s | turns1-3 mean tok/s | turns1-3 mean s |\n|---|---:|---:|---:|---:|---:|---:|")
for p in sorted(glob.glob("results/h100/concurrent_32b_*.csv")) + ["results/concurrent_no_offload.csv", "results/concurrent_offload.csv"]:
    rs = rows(p)
    tt = [float(r["turn_time_s"]) for r in rs]
    lat = [r for r in rs if int(r["turn"]) > 0]
    print(f"| {p} | " + " | ".join(f(x, 2) for x in tt) + f" | {f(sum(float(r['output_tok_per_s']) for r in lat)/len(lat), 1)} | {f(sum(float(r['turn_time_s']) for r in lat)/len(lat), 2)} |")

print("\n## #72282 restore-wait")
print("| config | mode | uploads | overlap | overlap % | wait p50 | p95 | p99 | max | inflight p50 | inflight max | >0.12ms | >1ms | restores | restore p50 ms | restore GB/s | ttft t0 | later mean | later p50 | later p99 |\n" + "|---|" * 20)
base = "results/flex_restore_wait"
cfgs = ["no_offload", "offload_10gb", "offload_10gb_dma"] + sorted(
    os.path.basename(p)[len("uploads_"):-4] for p in glob.glob(f"{base}/uploads_*_h100_*.csv"))
for c in cfgs:
    ups, trs, tts = (rows(f"{base}/{k}_{c}.csv") for k in ("uploads", "transfers", "ttft"))
    for mode in ("concurrent", "sequential"):
        u = [r for r in ups if r["mode"] == mode]
        if not u: continue
        w = [float(r["wait_ms"]) for r in u]
        inf = [r for r in u if r["restore_inflight"] == "1"]
        wi = [float(r["wait_ms"]) for r in inf]
        rs = [r for r in trs if r["mode"] == mode and r["direction"] == "h2d_restore"]
        b = sum(int(r["bytes"]) for r in rs); d = sum(float(r["dur_ms"]) for r in rs)
        t0 = [float(r["ttft_s"]) for r in tts if r["mode"] == mode and r["turn"] == "0"]
        tl = [float(r["ttft_s"]) for r in tts if r["mode"] == mode and r["turn"] != "0"]
        print(f"| {c} | {mode} | {len(w)} | {len(inf)} | {100*len(inf)/len(w):.1f} | {f(pct(w,50),4)} | {f(pct(w,95),4)} | {f(pct(w,99),4)} | {f(max(w),4)} | {f(pct(wi,50),4)} | {f(max(wi) if wi else None,4)} | {sum(x>0.12 for x in w)} | {sum(x>1 for x in w)} | {len(rs)} | {f(pct([float(r['dur_ms']) for r in rs],50),2)} | {f(b/1e9/(d/1e3),2) if d else '-'} | {f(sum(t0)/len(t0))} | {f(sum(tl)/len(tl))} | {f(pct(tl,50))} | {f(pct(tl,99))} |")

print("\n## inflight uploads detail (concurrent, offload)")
for c in [x for x in cfgs if x.startswith("offload_10gb")]:
    print("--", c)
    for r in rows(f"{base}/uploads_{c}.csv"):
        if r["mode"] == "concurrent" and r["restore_inflight"] == "1":
            print("  ", r["turn"], "reqs", r["num_reqs"], "tok", r["num_tokens"], "wait", r["wait_ms"], "restore_remaining", r["restore_remaining_ms"], "store", r["store_inflight"])

print("\n## devices / microbench")
for p in sorted(glob.glob(f"{base}/device_*.json")):
    d = json.load(open(p))
    print(os.path.basename(p), d["gpu"], d["nvidia_smi"], "async", d["async_engine_count"], "mb", d.get("microbench"), "gpu_s", d["gpu_seconds"], d["swap_paths"])
