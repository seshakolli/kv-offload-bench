# kv-offload-bench

Benchmarks for KV-cache reuse and offloading in vLLM, run on Modal GPUs.
Goal: measure when moving the KV cache off the GPU (to CPU memory) saves
time-to-first-token (TTFT) and when it costs throughput.

## Baseline (no offloading)

Setup: Qwen2.5-7B-Instruct, vLLM, 1x NVIDIA L4 (24 GB) on Modal,
max_model_len 8192, batch of 8 requests, 128 output tokens each.
Every request starts with a unique ID so the prefix cache never hits.

| Prompt tokens | TTFT (s) | Output tok/s (batch 8) |
|---:|---:|---:|
| 1,000 | 0.27 | 106.7 |
| 2,000 | 0.53 | 85.9 |
| 4,000 | 1.08 | 60.9 |
| 6,000 | 1.64 | 46.2 |

![Baseline results](results/baseline.png)

**Findings**
- TTFT grows roughly linearly, about 0.27 s per 1k prompt tokens, because
  prefill has to process every token.
- Throughput drops 2.3x from 1k to 6k prompt tokens as attention over a
  longer context gets more expensive.
- When prompts shared a prefix, vLLM's prefix cache cut TTFT at 6k tokens
  from 1.64 s to 0.58 s (about 3x). Keeping that cache around longer, by
  offloading it to CPU memory, is what the next experiments test.

## Sweep: batch size x prompt length

Same setup, batches of 1, 8 and 32 requests at 2k-8k prompt tokens
(results/sweep.csv).

| Prompt tokens | Batch 1 out tok/s | Batch 8 out tok/s | Batch 32 out tok/s |
|---:|---:|---:|---:|
| 2,000 | 16.3 | 80.4 | 110.0 |
| 4,000 | 15.0 | 57.7 | 64.6 |
| 6,000 | 13.9 | 43.5 | 44.1 |
| 8,000 | 12.8 | 28.4 | 33.2 |

**Findings**
- The L4 tops out at about 2,100 total tok/s (prompt + output). With long
  prompts, prefill dominates and batching stops helping: at 6k tokens,
  batch 32 gives the same output rate as batch 8 and takes 4x as long.
- vLLM reported a GPU KV cache of 64,512 tokens (4.28 GiB), enough for
  about 7.8 concurrent 8k-token requests. Batch 8 at 8k slightly exceeds
  that, so requests get preempted and recomputed, which is why it is
  slower per token than batch 32.
- Takeaway: with unique prompts the GPU is compute-bound, so offloading
  will not raise throughput. Its value is avoiding prefill recompute when
  context comes back (multi-turn chat, agents, shared documents), which
  is what the next experiments test.

## Reproduce

```
pip install modal
modal setup
modal run baseline.py      # writes results/baseline.csv
python plot_results.py     # writes results/baseline.png
modal run sweep.py         # writes results/sweep.csv
```

## Roadmap

- [x] vLLM smoke test on Modal (hello_vllm.py)
- [x] Baseline TTFT and throughput
- [x] Sweep batch size (1, 8, 32) and prompt length up to 8k
- [ ] KV-cache offloading to CPU: on vs off, single-turn and multi-turn
- [ ] H100 rerun and full results write-up
