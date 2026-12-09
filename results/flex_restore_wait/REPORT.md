```
=== restore_wait report ===

## no_offload
device: {"gpu":"NVIDIA L4","capability":"8.9","torch":"2.14.0+cu132","torch_cuda":"13.2","async_engine_count":2,"nvidia_smi":{"name":"NVIDIA L4","driver_version":"620.70.06","pcie.link.gen.max":"3","pcie.link.gen.current":"1","pcie.link.width.max":"16","pcie.link.width.current":"16"},"pr_sha":"3b43165ad6f28c6a7d8a724be0eed5d4c4d7fc15","vllm_version":"0.35.0rc1.dev40+g5825389b3","swap_paths":[],"opts":{"mode":"both","chats":16,"turns":4,"context":5000,"chunk":0,"sync_load_mb":0.0,"force_dma":false,"profile":false,"backend":"FLEX_ATTENTION","skip_microbench":false,"gpu_util":0.9},"offload_gb":0.0,"gpu_seconds":429.2}
microbench: {"h2d_GBps":12.35,"d2h_GBps":13.14,"forced_none_p50_ms":0.0625,"forced_none_max_ms":2.2316,"forced_none_hits_gt_1ms":1,"forced_h2d_p50_ms":0.0952,"forced_h2d_max_ms":0.1618,"forced_h2d_hits_gt_1ms":0,"forced_d2h_p50_ms":0.0886,"forced_d2h_max_ms":0.1004,"forced_d2h_hits_gt_1ms":0}
transfer paths: none
[concurrent] uploads=44 with_restore_inflight=0 (0.000)
  wait_ms all p50/p99/max=0.0156/0.0781/0.0781 | inflight p50/p99/max=-/-/- | >0.12ms=0 >1ms=0
  restores=0 GiB=0.000 dur_ms p50/max=-/-
  ttft_s turn0 mean=18.405 later mean/p50/p99=20.365/19.945/36.994
[sequential] uploads=64 with_restore_inflight=0 (0.000)
  wait_ms all p50/p99/max=0.0547/0.1016/0.1016 | inflight p50/p99/max=-/-/- | >0.12ms=0 >1ms=0
  restores=0 GiB=0.000 dur_ms p50/max=-/-
  ttft_s turn0 mean=1.931 later mean/p50/p99=2.205/2.254/2.271

## offload_10gb
device: {"gpu":"NVIDIA L4","capability":"8.9","torch":"2.14.0+cu132","torch_cuda":"13.2","async_engine_count":2,"nvidia_smi":{"name":"NVIDIA L4","driver_version":"620.70.06","pcie.link.gen.max":"3","pcie.link.gen.current":"1","pcie.link.width.max":"16","pcie.link.width.current":"16"},"pr_sha":"3b43165ad6f28c6a7d8a724be0eed5d4c4d7fc15","vllm_version":"0.35.0rc1.dev40+g5825389b3","swap_paths":["d2h_store=dma_copy_engine","dma_copy_engine","h2d_restore=dma_copy_engine"],"opts":{"mode":"both","chats":16,"turns":4,"context":5000,"chunk":0,"sync_load_mb":0.0,"force_dma":false,"profile":false,"backend":"FLEX_ATTENTION","skip_microbench":false,"gpu_util":0.9},"offload_gb":10.0,"gpu_seconds":246.0}
microbench: {"h2d_GBps":12.32,"d2h_GBps":13.14,"forced_none_p50_ms":0.0296,"forced_none_max_ms":2.6411,"forced_none_hits_gt_1ms":1,"forced_h2d_p50_ms":0.0937,"forced_h2d_max_ms":0.1126,"forced_h2d_hits_gt_1ms":0,"forced_d2h_p50_ms":0.0983,"forced_d2h_max_ms":0.1556,"forced_d2h_hits_gt_1ms":0}
transfer paths: {'d2h_store:dma_copy_engine': 137, 'h2d_restore:dma_copy_engine': 96}
[concurrent] uploads=24 with_restore_inflight=10 (0.417)
  wait_ms all p50/p99/max=0.0547/0.0685/0.0703 | inflight p50/p99/max=0.0547/0.0625/0.0625 | >0.12ms=0 >1ms=0
  restores=48 GiB=13.453 dur_ms p50/max=26.84/34.39
  ttft_s turn0 mean=18.732 later mean/p50/p99=1.720/1.797/2.495
[sequential] uploads=64 with_restore_inflight=0 (0.000)
  wait_ms all p50/p99/max=0.0547/0.1119/0.1328 | inflight p50/p99/max=-/-/- | >0.12ms=1 >1ms=0
  restores=48 GiB=13.453 dur_ms p50/max=28.31/35.62
  ttft_s turn0 mean=1.981 later mean/p50/p99=0.248/0.206/1.244

## offload_10gb_dma
device: {"gpu":"NVIDIA L4","capability":"8.9","torch":"2.14.0+cu132","torch_cuda":"13.2","async_engine_count":2,"nvidia_smi":{"name":"NVIDIA L4","driver_version":"620.70.06","pcie.link.gen.max":"3","pcie.link.gen.current":"1","pcie.link.width.max":"16","pcie.link.width.current":"16"},"pr_sha":"3b43165ad6f28c6a7d8a724be0eed5d4c4d7fc15","vllm_version":"0.35.0rc1.dev40+g5825389b3","swap_paths":["d2h_store=dma_copy_engine","dma_copy_engine","h2d_restore=dma_copy_engine"],"opts":{"mode":"both","chats":16,"turns":4,"context":5000,"chunk":0,"sync_load_mb":0.0,"force_dma":true,"profile":false,"backend":"FLEX_ATTENTION","skip_microbench":false,"gpu_util":0.9},"offload_gb":10.0,"gpu_seconds":249.5}
microbench: {"h2d_GBps":12.35,"d2h_GBps":13.14,"forced_none_p50_ms":0.0276,"forced_none_max_ms":0.5393,"forced_none_hits_gt_1ms":0,"forced_h2d_p50_ms":0.0963,"forced_h2d_max_ms":0.1516,"forced_h2d_hits_gt_1ms":0,"forced_d2h_p50_ms":0.0952,"forced_d2h_max_ms":0.1393,"forced_d2h_hits_gt_1ms":0}
transfer paths: {'d2h_store:dma_copy_engine': 137, 'h2d_restore:dma_copy_engine': 96}
[concurrent] uploads=24 with_restore_inflight=10 (0.417)
  wait_ms all p50/p99/max=0.0469/0.0625/0.0625 | inflight p50/p99/max=0.0547/0.0625/0.0625 | >0.12ms=0 >1ms=0
  restores=48 GiB=13.453 dur_ms p50/max=28.24/33.23
  ttft_s turn0 mean=18.560 later mean/p50/p99=1.719/1.785/2.515
[sequential] uploads=64 with_restore_inflight=0 (0.000)
  wait_ms all p50/p99/max=0.0508/0.0858/0.0889 | inflight p50/p99/max=-/-/- | >0.12ms=0 >1ms=0
  restores=48 GiB=13.453 dur_ms p50/max=29.40/38.85
  ttft_s turn0 mean=1.971 later mean/p50/p99=0.252/0.210/1.271

=== end ===
```
