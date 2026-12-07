# Plan: do FlexAttention request-ID uploads wait behind KV restores? (vLLM #72282)

## The question
`_offsets_to_doc_ids_tensor()` in `vllm/v1/attention/backends/flex_attention.py`
builds one int32 request ID per scheduled token on the CPU and uploads it with
`async_tensor_h2d()` (pinned staging, then a non-blocking `.to()` on the compute
stream). It is called from `FlexAttentionMetadata.__post_init__`. A plain H2D copy
uses the copy engine, so it can queue behind a large CPU->GPU KV restore.
On H200, Etelis saw about 39 ms with a forced 2 GiB upload, but only 12/24
overlaps, all under 0.12 ms, in a real offload replay. The issue asks whether a
real serving trace makes the connector's submission order delay the block mask.

## What the code says (PR head 3b43165, read on the box)
- **When restores are submitted.** In `vllm/v1/worker/gpu/model_runner.py`
  `execute_model()`, `model_state.prepare_attn()` builds the attention metadata,
  including doc_ids, *before* `kv_connector.pre_forward()`.
  - In `vllm/v1/worker/gpu/kv_connector.py`, async loads start in
    `post_forward()`, after the forward is enqueued. Sync loads start in
    `pre_forward()` and only exist when `sync_load_budget_bytes > 0` (the default
    is 0, see `offloading/state.py`).
  - So a doc_ids upload can only wait on a restore that a *previous* step
    submitted. That requires other requests running while restores are in
    flight, so the concurrent workload is the interesting one. The sequential
    workload is the control.
- **Which engine a restore uses.** `vllm/v1/kv_offload/cpu/gpu_worker.py`
  `_select_swap_blocks_fn()`:
  - GPU->CPU stores always use DMA (`ops.swap_blocks_batch`, which calls
    `cuMemcpyBatchAsync` in `csrc/cache_kernels.cu`).
  - CPU->GPU restores use a **Triton kernel on 12 SMs** (`swap_blocks_triton.py`)
    when every per-layer page is under `THRESHOLD_BYTES` = 28 KiB. A Triton
    restore does not touch the copy engine, so it cannot block the doc_ids
    copy that way.
  - For Qwen2.5-7B at block size 16, a K *or* V page is 16 KiB and K+V is
    32 KiB. Which path is chosen depends on how the refs are laid out, and
    **I could not verify that without running**. The script logs the chosen
    path (`device_*.json` -> `swap_paths`), and `--force-dma` forces restores
    onto the copy engine.
- **Each transfer has its own stream.** Each transfer runs on its own stream
  that first waits on the compute stream and the previous transfer
  (`SingleDirectionOffloadingHandler.transfer_async`).
- **What PR #69923 changes.** It moves MRV2's global batch metadata
  (`query_start_loc`, `idx_mapping`, `cu_num_logits`) plus the PCP and sparse-MLA
  uploads onto an SM copy (`SmMetadataCopy` in `vllm/v1/worker/gpu/buffer_utils.py`).
  It does **not** touch `flex_attention.py`, so on the PR head the doc_ids upload
  is the remaining copy-engine metadata upload in this path. That is the
  follow-up being measured.

## How it is measured (`restore_wait.py`)
The engine runs in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, the uniproc
executor), so monkeypatches apply. All events sit on one CUDA timeline that
starts from a reference event (`t0.elapsed_time(ev)`).
1. **Hook 1, `flex_attention.async_tensor_h2d`.** Its only caller in that module
   is `_offsets_to_doc_ids_tensor`. The hook pins the input first (the same
   staging the original does), then records `e0` on the current stream, calls
   the original, and records `e1`.
   - `wait_ms = e1 - e0` is how long the copy took to drain on the stream:
     copy-engine queueing plus the transfer itself, which is microseconds for
     a few KB.
   - The hook is skipped during CUDA-graph capture.
2. **Hook 2, `SingleDirectionOffloadingHandler.transfer_async`.** On first use
   it wraps each handler's `_swap_blocks_batch` so that each store or restore
   records start and end events on its transfer stream. It also records bytes,
   op count and path (DMA vs Triton).
3. **Overlap.** An upload counts as `restore_inflight` when a restore's
   [start, end) contains the upload's issue time. The script also records the
   bytes in flight and the time remaining on the restore.
4. **TTFT.**
   - Sequential mode: wall time of each `generate()` with `max_tokens=1`, the
     same method as `multiturn.py`.
   - Concurrent mode: per-request `first_token_latency` when vLLM fills it,
     otherwise the turn's wall time.
5. **Microbenchmark (before the engine starts).**
   - Pinned 2 GiB H2D and D2H bandwidth.
   - An Etelis-style forced overlap: a 2 GiB H2D or D2H blocker on a side
     stream, then a 257-token ID upload, 12 reps each. This puts L4 and H200
     side by side on the same synthetic test.
6. **Optional `--profile`.** Wraps concurrent turn 1 in `torch.profiler`
   (CPU+CUDA) to cross-check the memcpy timelines in Perfetto.

## Configs
- **Workload:** Qwen2.5-7B-Instruct, `max_model_len` 8192, 16 chats x
  5,000-token context x 4 turns, unique prefixes. Warmup runs first, then
  `reset_prefix_cache(reset_connector=True)`. The two modes:
  - Sequential: round-robin, one chat at a time.
  - Concurrent: all 16 chats submitted together.
- **A: OffloadingConnector + FLEX_ATTENTION.**
  `kv_transfer_config={"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":10 GiB}}`
  - This is exactly what `vllm/config/vllm.py::_post_init_kv_transfer_config`
    builds for `kv_offloading_size=10, kv_offloading_backend="native"`.
  - 10 GB is above the ~6 GB cliff found earlier for the ~88k-token working set.
- **B: FLEX_ATTENTION, no connector.** Same workload.
- **Extra runs for njhill/Etelis shapes:**
  - `--chunk 512` mirrors the 512-token prefill chunks in the H200 replay.
  - `--force-dma` puts restores on the copy engine.
  - `--sync-load-mb N` turns on sync loads.
  - `--chats/--context` change the batch shape.

## Install (why this way)
- PR #69923 touches only Python, tests, docs and CI: 11 files, and **no
  `csrc/`**.
- Its merge-base with main is `5825389b` (Dec 2, 2026), and wheels.vllm.ai
  publishes a wheel for exactly that commit (cu132 x86_64, 213 MB, HTTP 200
  checked).
- So the image:
  1. installs `torch==2.14.0+cu132`,
  2. installs that merge-base wheel,
  3. overwrites the 4 runtime files the PR changes with the PR-head versions
     from raw.githubusercontent.com (nilig/vllm @ 3b43165).
- At startup the script checks each file's SHA-256 and refuses to run on a
  mismatch.
- Nothing is compiled. That is cheaper and more deterministic than
  `VLLM_USE_PRECOMPILED=1 pip install git+...`, which needs build deps and
  variant detection without a GPU.
- Modal's driver is 610.57.04 (CUDA 13.3), so cu132 is supported.

## Cost (L4 at about $0.80/hr)
- **First image build:** CPU only, about 5-10 min, roughly a few cents.
- **Per config container:** model load from `hf-cache` (1-2 min), FlexAttention
  torch.compile and CUDA-graph capture (about 3-8 min, slower than
  FlashAttention), microbench (<1 min), sequential 64 prefills (~2-4 min),
  concurrent 4 turns (~2-4 min). That is about 15-25 min, or **$0.20-0.35**.
- **Default run** (both configs in parallel on 2 L4s): about **$0.40-0.70**.
- **Full set** (default + `--chunk 512` + `--force-dma` + `--profile`): about
  **$2-3**.
- Each container prints `gpu_seconds`.

## Risks / unknowns
- **The PR is moving.** It is WIP, has merge conflicts, and is 411 commits
  behind main.
  - njhill posted a simplification commit (njhill/vllm c567a2a) that is not
    on the PR head.
  - Main refactored the CPU offload worker on Dec 4 (#70073), so
    `gpu_worker.SingleDirectionOffloadingHandler` (hook 2) is only valid at
    this merge-base. A rebase will need the hooks updated.
  - The SHA is pinned, so results are reproducible for 3b43165.
- **FlexAttention on L4 (sm89) is unverified.** Nothing was run.
  - `get_kernel_options()` in flex_attention.py shrinks block sizes when
    shared memory per block is under 144 KB (L4 opt-in is ~99 KB), so it
    should compile, but slowly.
  - Fallback if it fails: rerun with `--backend FLASH_ATTN`. The hooks then
    record no doc_ids uploads (the script warns), but the transfer timeline,
    TTFT and microbench still come out. Report the Flex failure in the issue.
- **Restore path.** If restores take the Triton/SM path, copy-engine waits are
  structurally impossible for restores. Report that as a finding and use
  `--force-dma` for the worst case. Stores (D2H, always DMA) can still matter
  if the L4 has a single async copy engine. The microbench `forced_d2h_*`
  answers that.
- **Measurement overhead.**
  - Events cost about 2 per upload/transfer. One `cuda.synchronize()` per turn
    happens between `generate()` calls, outside the measured steps.
  - The profiler only runs with `--profile` and only on one turn. Don't take
    TTFT numbers from the profiled run.
- **`wait_ms` includes stream timing.** If the compute stream is idle, `e0`
  fires immediately and `wait_ms` includes the ~5 us launch time. Use the
  thresholds 0.12 ms and 1 ms, and compare against the no-offload baseline
  distribution.
- **Concurrent per-request TTFT** needs `RequestOutput.metrics` to be filled.
  If it isn't, the CSV falls back to the turn's wall time (`turn_wall_s`).
- **Memory.** The container memory is 32 GiB. 10 GiB of pinned offload plus a
  2 GiB pinned microbench buffer (freed before the engine starts) fits.

## L4 vs H200: what to watch (spec-sheet facts, plus what the script measures)
- **Host link.**
  - L4: PCIe Gen4 x16, "64 GB/s" (NVIDIA L4 datasheet).
  - H200 SXM/NVL: PCIe Gen5, "128 GB/s" (NVIDIA H200 page).
  - Same-size restores therefore last about 2x longer on L4, which widens the
    overlap window. Measured: `h2d_GBps`/`d2h_GBps` and the nvidia-smi PCIe
    gen/width.
- **Async copy engines.** The number isn't in the spec sheets, so it is not
  stated here. Measured: `async_engine_count` via `cuDeviceGetAttribute(40)`.
  With one engine, D2H stores and H2D uploads serialize too.
- **Compute speed.** An L4 forward is several times slower, so restores have
  more time to finish under the forward. Expect fewer, but possibly longer,
  waits.
- **KV capacity.** About 64.5k tokens of GPU KV on L4 (from the earlier sweep;
  Flex may differ), versus far more on H200. The same chat workload therefore
  evicts and restores much more often on L4.
- **Restore size.** Qwen2.5-7B KV is 57,344 B/token, so ~5k-token chats are
  about 270-320 MiB restores. The H200 replay used 896 MiB.
- **Platform.** Modal may run L4s in VMs. The nvidia-smi link fields are
  recorded.

## Steps for Sesha (Windows PowerShell 5.1)
```
cd C:\Users\seshu\kv-offload-bench
git pull
python -m modal run flex_restore_wait/restore_wait.py --offload-only --mode concurrent --turns 2 --skip-microbench
```
That is the smoke test: one L4, about 10-15 min, about $0.20. Check that it
prints `uploads=` greater than 0 and that `swap_paths` appears in
`results\flex_restore_wait\device_offload_10gb.json`. Then run the main
measurement (both configs in parallel):
```
python -m modal run flex_restore_wait/restore_wait.py --offload-gb 10
```
Then the follow-ups:
```
python -m modal run flex_restore_wait/restore_wait.py --offload-only --chunk 512
python -m modal run flex_restore_wait/restore_wait.py --offload-only --force-dma
python -m modal run flex_restore_wait/restore_wait.py --offload-only --mode concurrent --profile
```
Look at the results:
```
code results\flex_restore_wait\summary.csv
```
Each run overwrites `summary.csv` and the per-config files that share its
config name. Rename the folder between runs if you want to keep both.
If FlexAttention fails to compile on L4:
```
python -m modal run flex_restore_wait/restore_wait.py --offload-gb 10 --backend FLASH_ATTN
```
