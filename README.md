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

## Multi-turn reuse with CPU offloading

Chats with a 5k-token document as context, 4 turns each, visited
round-robin (like users returning to a server). One request at a time,
TTFT measured per turn. Native vLLM CPU offloading:
`kv_offloading_size=10, kv_offloading_backend="native"`.

| Setup | Turn 0 TTFT (s) | Turns 1-3 TTFT (s) |
|---|---:|---:|
| 4 chats, no offload (fits on GPU) | 1.31 | 0.12 |
| 16 chats, no offload (cache evicted) | 1.33 | 1.44-1.56 |
| 16 chats, CPU offload 10 GB | 1.45 | 0.15 |

![Multi-turn TTFT](results/multiturn.png)

**Findings**
- 16 chats need about 7 GB of KV cache, more than the L4's 4.28 GiB, so
  without offloading every returning turn pays full prefill again.
- With CPU offloading, returning turns drop from about 1.5 s to 0.15 s
  (about 10x), within about 30 ms of the all-on-GPU case. Copying the
  cache back over PCIe is far cheaper than recomputing it.
- The cost: the first (cold) turn is about 10% slower (1.45 s vs 1.33 s)
  while vLLM also writes the cache out to CPU memory.
- Caveats: synthetic prompts and one request at a time. Overhead under
  concurrent load is the next experiment.
## Concurrent load: 16 chats at once

Same 16 chats (5k-token context), but each turn sends all 16 requests
together, 128 output tokens each.

| Setup | Turn 0 (s) | Turns 1-3 (s) | Turns 1-3 output tok/s |
|---|---:|---:|---:|
| No offload | 38.7 | 40.6-42.3 | 48-51 |
| CPU offload 10 GB | 38.8 | 19.2-19.5 | 105-107 |

**Findings**
- Under load, offloading roughly doubles throughput on returning turns
  (about 2.2x), because cached history comes back from CPU instead of
  being recomputed.
- No measurable cost on the cold turn (38.8 s vs 38.7 s): the copy to CPU
  overlaps with compute when the GPU is busy.
- The gain is smaller than the 10x single-request TTFT win, since 16 chats
  still can't all sit on the GPU at once and decode time is unchanged.
## Offload buffer size: a cliff, not a slope

16 chats, same multi-turn test, CPU buffer of 2, 4, 6 and 10 GB.

| CPU offload | 16 chats, turns 1-3 TTFT (s) |
|---:|---:|
| none | 1.44-1.56 |
| 2 GB | 1.54-1.60 |
| 4 GB | 1.46-1.61 |
| 6 GB | 0.15 |
| 10 GB | 0.15 |

**Findings**
- Below about 6 GB there is no benefit at all; at 6 GB the full 10x appears.
- Why: chats return round-robin, and the cache evicts the least recently
  used entry, which is always the next chat to return. If the buffer
  cannot hold the whole working set (16 chats x ~5.5k tokens, about 88k
  tokens), every lookup misses.
- Lesson: size the offload buffer to the active working set. Half the
  buffer gives none of the gain, not half of it.

## Reproduce

```
pip install modal
modal setup
modal run baseline.py      # writes results/baseline.csv
python plot_results.py     # writes results/baseline.png
modal run sweep.py         # writes results/sweep.csv
modal run multiturn.py                    # no offload
modal run multiturn.py --offload-gb 10    # native CPU offload
python plot_multiturn.py                  # writes results/multiturn.png
modal run concurrent_load.py                    # no offload
modal run concurrent_load.py --offload-gb 10    # native CPU offload
```
## Roadmap

- [x] vLLM smoke test on Modal (hello_vllm.py)
- [x] Baseline TTFT and throughput
- [x] Sweep batch size (1, 8, 32) and prompt length up to 8k
- [x] Multi-turn reuse with native CPU KV offloading (10x TTFT on returning turns)
- [x] Offloading overhead under concurrent load
- [x] Offload size sweep (cliff at ~6 GB for a 16-chat working set)
- [ ] H100 rerun and full results write-up
