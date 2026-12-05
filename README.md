# \# kv-offload-bench

# 

# Benchmarks for KV-cache reuse and offloading in vLLM, run on Modal GPUs.

# Goal: measure when moving the KV cache off the GPU (to CPU memory) saves

# time-to-first-token (TTFT) and when it costs throughput.

# 

# \## Baseline (no offloading)

# 

# Setup: Qwen2.5-7B-Instruct, vLLM, 1x NVIDIA L4 (24 GB) on Modal,

# max\_model\_len 8192, batch of 8 requests, 128 output tokens each.

# Every request starts with a unique ID so the prefix cache never hits.

# 

# | Prompt tokens | TTFT (s) | Output tok/s (batch 8) |

# |---:|---:|---:|

# | 1,000 | 0.27 | 106.7 |

# | 2,000 | 0.53 | 85.9 |

# | 4,000 | 1.08 | 60.9 |

# | 6,000 | 1.64 | 46.2 |

# 

# !\[Baseline results](results/baseline.png)

# 

# \*\*Findings\*\*

# \- TTFT grows roughly linearly, about 0.27 s per 1k prompt tokens, because

# &#x20; prefill has to process every token.

# \- Throughput drops 2.3x from 1k to 6k prompt tokens as attention over a

# &#x20; longer context gets more expensive.

# \- When prompts shared a prefix, vLLM's prefix cache cut TTFT at 6k tokens

# &#x20; from 1.64 s to 0.58 s (about 3x). Keeping that cache around longer, by

# &#x20; offloading it to CPU memory, is what the next experiments test.

# 

# \## Reproduce

# 

# &#x20;   pip install modal

# &#x20;   modal setup

# &#x20;   modal run baseline.py      # writes results/baseline.csv

# &#x20;   python plot\_results.py     # writes results/baseline.png

# 

# \## Roadmap

# 

# \- \[x] vLLM smoke test on Modal (hello\_vllm.py)

# \- \[x] Baseline TTFT and throughput

# \- \[ ] Sweep batch size (1, 8, 32) and prompt length up to 8k

# \- \[ ] KV-cache offloading to CPU: on vs off, single-turn and multi-turn

# \- \[ ] H100 rerun and full results write-up

