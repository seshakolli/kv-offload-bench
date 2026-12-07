<!-- Draft for vllm-project/vllm#72282. Post from the browser, not a connector.
     Replace every [[...]] placeholder with measured numbers. Delete lines that don't apply. -->

Results from 1x NVIDIA L4 (PCIe Gen[[gen]] x[[width]], async copy engines: [[async_engine_count]]) on Modal, at #69923 head `3b43165` (merge-base wheel `5825389b` + the PR's 4 runtime files). Model: Qwen2.5-7B-Instruct, `max_model_len` 8192, FlexAttention, OffloadingConnector with 10 GiB CPU (`cpu_bytes_to_use`). Workload: 16 chats x 5k-token context x 4 turns, unique prefixes, TTFT with `max_tokens=1`.

**How it's measured:** CUDA events around the doc_ids `async_tensor_h2d` in `_offsets_to_doc_ids_tensor` (compute stream), plus events around every `_swap_blocks_batch` on the offload transfer streams, all on one timeline. "Restore in flight" means a CPU->GPU restore was running when the doc_ids copy was issued. Script: [[link to flex_restore_wait/restore_wait.py]]

**Restore path on this setup:** CPU->GPU restores used [[triton_sm / dma_copy_engine]] (`_select_swap_blocks_fn`, 28 KiB threshold); stores used DMA.

| Config / mode | doc_ids uploads | with restore in flight | wait p50 / p99 / max (ms) | uploads > 0.12 ms / > 1 ms |
|---|---:|---:|---:|---:|
| Offload, concurrent | [[n]] | [[k]] ([[pct]]%) | [[p50]] / [[p99]] / [[max]] | [[a]] / [[b]] |
| Offload, sequential | [[n]] | [[k]] | [[p50]] / [[p99]] / [[max]] | [[a]] / [[b]] |
| No offload, concurrent | [[n]] | n/a | [[p50]] / [[p99]] / [[max]] | [[a]] / [[b]] |
| Offload, concurrent, `--chunk 512` | [[n]] | [[k]] | [[p50]] / [[p99]] / [[max]] | [[a]] / [[b]] |
| Offload, concurrent, restores forced to DMA | [[n]] | [[k]] | [[p50]] / [[p99]] / [[max]] | [[a]] / [[b]] |

Restores: [[count]] totaling [[GiB]] GiB, median [[ms]] ms each ([[GB/s]] GB/s).

**End-to-end TTFT** (returning turns, mean / p99): offload [[s]] / [[s]] s vs no offload [[s]] / [[s]] s. First turn: [[s]] vs [[s]] s.

**Forced-overlap microbench** (same idea as the H200 repro: 2 GiB pinned copy queued on a side stream, then a 257-token ID upload, 12 reps): H2D blocker [[p50]] ms p50 ([[hits]]/12 > 1 ms), D2H blocker [[p50]] ms, no blocker [[p50]] ms. Pinned bandwidth: H2D [[GB/s]], D2H [[GB/s]].

**Takeaways**
- [[e.g. In the real trace, X of N uploads overlapped a restore and the worst wait was Y ms, so the connector's submission order did / did not delay the block mask on L4.]]
- [[Why: async loads start in `post_forward()`, after `prepare_attn()` has issued this step's doc_ids, so only restores from earlier steps can overlap. / Triton restores don't use the copy engine.]]

**Where L4 may differ from H200:** PCIe Gen4 (64 GB/s) vs Gen5 (128 GB/s), so restores take about 2x longer. A [[1/2]] async-engine count means D2H stores [[do/don't]] serialize with H2D uploads. Compute is slower, so the forward hides more of each restore. GPU KV is much smaller (~[[64k]] tokens), so restores are more frequent.

Happy to rerun with a different config or batch shape, @njhill.
