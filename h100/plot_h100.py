"""Charts for the H100 rerun. Run from repo root: python h100/plot_h100.py"""
import csv
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def mt(path, chats):
    d = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if int(r["chats"]) == chats:
            d[int(r["turn"])].append(float(r["ttft_s"]))
    t = sorted(d)
    return t, [sum(d[x]) / len(d[x]) for x in t]

H = "results/h100/"
series = [
    ("4 chats, no offload", H + "multiturn_32b_no_offload.csv", 4, "tab:green", "-"),
    ("16 chats, no offload", H + "multiturn_32b_no_offload.csv", 16, "tab:red", "-"),
    ("16 chats, CPU offload 8 GB", H + "multiturn_32b_offload_8gb.csv", 16, "tab:orange", "--"),
    ("16 chats, CPU offload 16 GB", H + "multiturn_32b_offload_16gb.csv", 16, "tab:purple", "--"),
    ("16 chats, CPU offload 24 GB", H + "multiturn_32b_offload_24gb.csv", 16, "tab:cyan", "-"),
    ("16 chats, CPU offload 32 GB", H + "multiturn_32b_offload_32gb.csv", 16, "tab:blue", "-"),
]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for label, path, n, color, ls in series:
    t, y = mt(path, n)
    ax.plot(t, y, marker="o", label=label, color=color, linestyle=ls)
ax.set(title="Multi-turn TTFT: Qwen2.5-32B on 1x H100, 5k-token context",
       xlabel="Turn", ylabel="Mean TTFT (s)", xticks=[0, 1, 2, 3])
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(H + "h100_multiturn.png", dpi=150)
print("saved", H + "h100_multiturn.png")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
cliff = [("none", H + "multiturn_32b_no_offload.csv"), ("8", H + "multiturn_32b_offload_8gb.csv"),
         ("16", H + "multiturn_32b_offload_16gb.csv"), ("24", H + "multiturn_32b_offload_24gb.csv"),
         ("32", H + "multiturn_32b_offload_32gb.csv")]
ys = []
for _, p in cliff:
    v = [float(r["ttft_s"]) for r in csv.DictReader(open(p)) if int(r["chats"]) == 16 and int(r["turn"]) > 0]
    ys.append(sum(v) / len(v))
a.bar([c for c, _ in cliff], ys, color=["tab:red", "tab:orange", "tab:purple", "tab:cyan", "tab:blue"])
for i, y in enumerate(ys):
    a.text(i, y + 0.01, f"{y:.3f}", ha="center", fontsize=8)
a.set(title="Buffer cliff, 16 chats, turns 1-3 mean TTFT", xlabel="CPU offload buffer (GB)", ylabel="TTFT (s)")
a.grid(alpha=0.3, axis="y")

labels, vals = [], []
for lab, p in [("L4 7B\nno offload", "results/concurrent_no_offload.csv"), ("L4 7B\noffload 10 GB", "results/concurrent_offload.csv"),
               ("H100 32B\nno offload", H + "concurrent_32b_no_offload.csv"), ("H100 32B\noffload 32 GB", H + "concurrent_32b_offload_32gb.csv")]:
    v = [float(r["output_tok_per_s"]) for r in csv.DictReader(open(p)) if int(r["turn"]) > 0]
    labels.append(lab); vals.append(sum(v) / len(v))
b.bar(labels, vals, color=["tab:red", "tab:blue", "tab:red", "tab:blue"])
for i, y in enumerate(vals):
    b.text(i, y + 1, f"{y:.1f}", ha="center", fontsize=8)
b.set(title="Concurrent load, 16 chats at once, turns 1-3", ylabel="Output tok/s")
b.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(H + "h100_cliff_concurrent.png", dpi=150)
print("saved", H + "h100_cliff_concurrent.png")
