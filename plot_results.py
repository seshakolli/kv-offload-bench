import csv
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/baseline.csv")))
x = [int(r["prompt_tokens"]) for r in rows]
ttft = [float(r["ttft_s"]) for r in rows]
tput = [float(r["output_tok_per_s"]) for r in rows]

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
a.plot(x, ttft, marker="o")
a.set(title="Time to first token", xlabel="Prompt tokens", ylabel="Seconds")
b.plot(x, tput, marker="o", color="tab:orange")
b.set(title="Output throughput (batch 8)", xlabel="Prompt tokens", ylabel="Tokens/s")
for ax in (a, b):
    ax.grid(alpha=0.3)
fig.suptitle("Baseline: Qwen2.5-7B-Instruct on L4, vLLM, no offloading")
fig.tight_layout()
fig.savefig("results/baseline.png", dpi=150)
print("saved results/baseline.png")