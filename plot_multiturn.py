import csv
from collections import defaultdict
import matplotlib.pyplot as plt

def mean_by_turn(path, chats):
    d = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if int(r["chats"]) == chats:
            d[int(r["turn"])].append(float(r["ttft_s"]))
    turns = sorted(d)
    return turns, [sum(d[t]) / len(d[t]) for t in turns]

series = [
    ("4 chats, no offload (fits on GPU)", "results/multiturn_no_offload.csv", 4, "tab:green"),
    ("16 chats, no offload (evicted)", "results/multiturn_no_offload.csv", 16, "tab:red"),
    ("16 chats, CPU offload 10 GB", "results/multiturn_offload.csv", 16, "tab:blue"),
]
fig, ax = plt.subplots(figsize=(7, 4))
for label, path, n, color in series:
    t, y = mean_by_turn(path, n)
    ax.plot(t, y, marker="o", label=label, color=color)
ax.set(title="Multi-turn TTFT: Qwen2.5-7B on L4, 5k-token context",
       xlabel="Turn", ylabel="Mean TTFT (s)", xticks=[0, 1, 2, 3])
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("results/multiturn.png", dpi=150)
print("saved results/multiturn.png")