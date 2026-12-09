"""Print one compact, copy-pasteable report of every restore_wait run on disk.

Reads results/flex_restore_wait/{uploads,transfers,ttft}_<config>.csv and
device_<config>.json (summary.csv is overwritten by each run, so it is not used).
Standard library only.

    python flex_restore_wait/report.py

Writes results/flex_restore_wait/REPORT.md (and prints the same text).
"""
import csv, glob, json, os

OUT = os.path.join("results", "flex_restore_wait")
LINES = []


def out(*a):
    LINES.append(" ".join(str(x) for x in a))


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def f(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def num(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return None


configs = sorted({os.path.basename(p)[len("uploads_"):-4]
                  for p in glob.glob(os.path.join(OUT, "uploads_*.csv"))})
if not configs:
    raise SystemExit(f"no results found under {OUT}; run this from the repo root")

out("=== restore_wait report ===")
for c in configs:
    dev = {}
    dp = os.path.join(OUT, f"device_{c}.json")
    if os.path.exists(dp):
        with open(dp) as fh:
            dev = json.load(fh)
    ups, trs, tts = (rows(os.path.join(OUT, f"{k}_{c}.csv"))
                     for k in ("uploads", "transfers", "ttft"))
    out("")
    out(f"## {c}")
    keep = {k: v for k, v in dev.items() if k != "microbench"}
    out("device:", json.dumps(keep, separators=(",", ":")))
    if "microbench" in dev:
        out("microbench:", json.dumps(dev["microbench"], separators=(",", ":")))
    paths = {}
    for t in trs:
        key = f"{t.get('direction')}:{t.get('path')}"
        paths[key] = paths.get(key, 0) + 1
    out("transfer paths:", paths or "none")
    for mode in sorted({u["mode"] for u in ups} | {t["mode"] for t in tts}):
        u = [r for r in ups if r["mode"] == mode]
        w = [num(r, "wait_ms") for r in u if num(r, "wait_ms") is not None]
        wi = [num(r, "wait_ms") for r in u if r.get("restore_inflight") == "1"]
        wn = [num(r, "wait_ms") for r in u if r.get("restore_inflight") != "1"]
        rs = [r for r in trs if r["mode"] == mode and r["direction"] == "h2d_restore"]
        rd = [num(r, "dur_ms") for r in rs if num(r, "dur_ms") is not None]
        rb = sum(int(r["bytes"]) for r in rs)
        t0 = [num(r, "ttft_s") for r in tts if r["mode"] == mode and r["turn"] == "0"]
        tl = [num(r, "ttft_s") for r in tts if r["mode"] == mode and r["turn"] != "0"]
        tl = [x for x in tl if x is not None]
        out(f"[{mode}] uploads={len(w)} with_restore_inflight={len(wi)}"
              f" ({f(len(wi) / len(w) if w else None, 3)})")
        out(f"  wait_ms all p50/p99/max={f(pct(w, 50))}/{f(pct(w, 99))}/{f(max(w) if w else None)}"
              f" | inflight p50/p99/max={f(pct(wi, 50))}/{f(pct(wi, 99))}/{f(max(wi) if wi else None)}"
              f" | >0.12ms={sum(x > 0.12 for x in w)} >1ms={sum(x > 1 for x in w)}")
        out(f"  restores={len(rs)} GiB={rb / 2**30:.3f} dur_ms p50/max={f(pct(rd, 50), 2)}/{f(max(rd) if rd else None, 2)}")
        out(f"  ttft_s turn0 mean={f(sum(t0) / len(t0) if t0 else None, 3)}"
              f" later mean/p50/p99={f(sum(tl) / len(tl) if tl else None, 3)}/{f(pct(tl, 50), 3)}/{f(pct(tl, 99), 3)}")
out("")
out("=== end ===")

text = "```\n" + "\n".join(LINES) + "\n```\n"
md = os.path.join(OUT, "REPORT.md")
with open(md, "w", encoding="utf-8") as fh:
    fh.write(text)
print(text)
print(f"saved to {md}")
