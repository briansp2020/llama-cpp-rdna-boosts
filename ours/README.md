# ours: our production stack on top of the current rdna-boosts release (r547)

This branch holds the patch series we run on top of the latest rdna-boosts release: 2x Radeon AI PRO R9700,
ROCm 10.2, Qwen3.8-Flash-Next UD-IQ4_XS with `-sm tensor` and `--host-experts mmap`. It is regenerated for each
release, and patches the release has taken are dropped. It is not a PR. Everything else on this branch is the
release as published; only `ours/` is added.

**Base:** `v20-c4b6890f8-r547` (upstream llama.cpp `c4b6890f8` + this repo's release).

```
git checkout c4b6890f8
bash <path-to-this-repo>/scripts/apply-all.sh .     # the r547 release, branch rdna-boosts
git am <path-to-this-repo>/ours/*.patch              # 27 patches (0001-0027)
```

Result: tree `f04c53787765`.

Also in `ours/`: `bench/llbench.py` (the benchmark below), `deploy/docker-compose.yaml` (our production
compose file, local paths replaced by `./models`) and `tools/mkhead.py` (one step of the draft-head recipe).

## Performance (r440 + 24, 2026-12-06)

One 2x R9700 box in the production configuration (see *Reproducing it*; this run had `MOE_EXPERT_CACHE_PERIOD=128`, which the release's per-call decay clock replaces since r471): 256K
context, 4 slots, MTP speculative decoding (draft n-max 3), greedy requests.

**Coding-agent depth curve** (`bench/llbench.py`, our replica of the local-llm-benchmarks.dev protocol
"deterministic-prime-extend-completions-v1"). At each depth D the first D tokens of a source-code corpus are put in
the slot's cache (untimed); the request then sends those D tokens plus a fresh 2048-token section and generates 256
tokens at temperature 0 with `ignore_eos`. PP = the 2048 uncached tokens over the time to the first token; TG =
generated tokens over decode time. Mean of 2 runs after 1 warm-up, one slot, one request at a time.

| depth | PP (t/s) | TTFT (s) | TG (t/s) |
|---|---|---|---|
| 0 | 2810 | 0.73 | 128 |
| 8K | 3063 | 0.67 | 119 |
| 16K | 3093 | 0.66 | 140 |
| 24K | 3013 | 0.68 | 144 |
| 32K | 2946 | 0.70 | 143 |
| 40K | 2919 | 0.70 | 145 |
| 48K | 2823 | 0.73 | 148 |
| 56K | 2770 | 0.74 | 148 |
| 64K | 2745 | 0.75 | 156 |
| 128K | 2576 | 0.79 | 141 |
| 192K | 2389 | 0.86 | 132 |
| 240K | 2272 | 0.90 | 132 |

TG is MTP-assisted and moves with draft acceptance (55-93 % of drafted tokens accepted per depth here) more than with
depth. Our runner differs from the site's (not public) in three ways: llama-server's native `/completion` with
token-id prompts, `ignore_eos`, and the llama.cpp source tree as the corpus.

## Reproducing it

**Hardware.** 2x AMD Radeon AI PRO R9700 (32 GB each, gfx1201), each on PCIe 5.0 x8; AMD Ryzen 9 9900X;
64 GB DDR5-6000 (2x 32 GB); Ubuntu, Linux 7.0. Most of the routed experts live in host RAM and are read through
`--host-experts mmap`, so the model files should sit on a fast NVMe drive and RAM matters: with 64 GB, the
page cache holds part of the 57.6 GiB of host experts.

**Software.** ROCm 10.2.0. We build and run in `rocm/dev-ubuntu-24.04:10.2.0-full` containers:

```
cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DCMAKE_BUILD_TYPE=Release -DGGML_HIP_GRAPHS=ON \
  -DGGML_NATIVE=ON -DGGML_HIP_RCCL=1 -DGGML_CUDA_NCCL=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON -DLLAMA_OPENSSL=ON
cmake --build build -j
cmake --install build --prefix <stage>/usr/local
```

The production image is `FROM rocm/dev-ubuntu-24.04:10.2.0-full`, plus `curl` and `python3`, with
`<stage>/usr/local` copied to `/usr/local`, `ldconfig`, and `LD_LIBRARY_PATH=/opt/rocm/lib`.

**Model.** Unsloth `unsloth/Qwen3.8-Flash-Next-GGUF`, folder `UD-IQ4_XS` (4 shards, UD 3.1), unmodified:

| file | sha256 |
|---|---|
| Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf | `93ff23a08e5cd7501f24fa16f5b415d5807d0175e04edd3ed6a7a41b601a4eef` |
| Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf | `13d5dc8b93d039e4cfade5a9af7037f10c97f7ec4e53f75bd2e9ae34aae54aeb` |
| Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf | `f6b9b5934908a2043732269dd740155d0f921d0763a1dcdd3452246311651f87` |
| Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf | `5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36` |

**MTP draft head.** The simplest choice is Unsloth's `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` from the same
repository (sha256 `5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6`), used as is. The
numbers above use our variant of it, `mtp-head-expQ4K.gguf` (sha256
`3a8cfd264da3969c2e872e5b1cacd95a80b7cdfa66cd551c43a9d8fda7851893`). In our tests it gives identical output and
4-5 % faster decode, because the draft head's experts take less VRAM and leave more room for the expert cache.
It was made in two steps from the Unsloth head:
1. `tools/mkhead.py` adds a draft-only LM head (`blk.48.nextn.shared_head_head.weight`, the target's
   `output.weight` requantized to Q4_0). Only draft passes use it; verification keeps the target's own head.
2. `llama-quantize --allow-requantize --tensor-type ffn_gate_exps=q4_k --tensor-type ffn_up_exps=q4_k
   --tensor-type ffn_down_exps=q4_k --tensor-type shared_head_head=q4_0 <step-1 file> mtp-head-expQ4K.gguf Q8_0`
   (`ffn_down_exps` falls back to Q5_0: its 640-wide rows are not a multiple of 256).

We made this file some weeks ago and have not re-run the recipe since, so check the sha256. If yours differs, the
Unsloth head is the safe choice; with it, expect decode about 4-5 % lower than in the tables.

**Launch.** `deploy/docker-compose.yaml` is our production service with every setting and environment variable.
The command line is:

```
llama-server -m Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf -c 262144 -ngl 99 \
  -sm tensor --n-cpu-moe 48 --host-experts mmap -ctk q8_0 -ctv q8_0 \
  -cram 10240 -ub 4096 -b 4096 --reasoning-effort low --n-predict 32768 \
  --temp 0.7 --top-k 20 --top-p 0.95 --min-p 0 \
  --spec-type draft-mtp -md mtp-head-expQ4K.gguf -ngld 99 --spec-draft-n-max 3 --spec-draft-p-min 0 \
  -ctkd q8_0 -ctvd q8_0
```

The environment variables in the compose file are part of the configuration: several of them turn on features
that are off by default (KV lending, the even FFN split, the copy-engine all-reduce, prefill prefetch). Without
them, the numbers above do not apply. The first requests after a start are slower while the expert cache sizes
itself and fills; run a few requests before measuring.

**Benchmark.** With the server up:

```
python3 ours/bench/llbench.py --url http://127.0.0.1:8080 --src <llama.cpp>/ggml/src --src <llama.cpp>/src \
  --src <llama.cpp>/tools --src <llama.cpp>/common --src <llama.cpp>/examples --src <llama.cpp>/tests \
  --depths 0,8192,16384,24576,32768,40960,49152,57344,65536,131072,196608,245760 --out res.json
```

It needs llama-server's `/tokenize` and `/completion` endpoints, so it runs against llama.cpp-based servers. To
compare another engine, the depth/PP/TG definitions above are the protocol; local-llm-benchmarks.dev publishes
results for several engines on R9700 cards with its own runner.

## How the series is organised

- **0001** is everything outside `moe-expert-cache.cu` that predates the 2026-12-01 cleanup; **0007** is our
  `--host-experts mmap` expert-cache tier. The release's `moe-expert-cache.cu` stays as released: our code lives in
  `moe-expert-tier.inc` and `moe-expert-tier-state.inc` and runs only for sparse (mmap) tables.
- **0002-0027** each cover one area; a patch lists its changes in the order they were added.
- A fix to one of our patches goes into that patch, not into a new one.
- Every behaviour change has an environment switch. The table gives the value that turns it off (or the opt-in).
  Changes marked bit-identical give the same output on or off.

## Patches

| | what | switch (off) |
|---|---|---|
| 0001 | **everything outside `moe-expert-cache.cu` (scheduler, server, MoE / GDN / shared-expert fusions, dedup, slab allocator, the KV lending hooks, the checkpoint pool, the RDNA2 rows-abreast K loop)**<br>Our strided-upload fallback uses the release's host stream (`ggml_cuda_host_stream()`) | per feature; `GGML_CUDA_MOE_ROWS_ABREAST=0` |
| 0002 | **qwen4exp: gate copy before attention on prefill-sized graphs**<br>The gate copy runs before attention on prefill-sized graphs, so the full Q projection is freed before the attention (-192 MiB at the `-ub 4096` prefill peak). (The qsa3 packs reading the Q8_0 cache directly are in the release since r456.) | `LLAMA_GATE_EARLY=0` |
| 0003 | **decode fusions and mmvq on the Qwen / hyperconnection graph**<br>- the dual-output mmvq fusion skips weights that live in a compute buffer<br>- decode MoE gate+up+GLU fusion also when the GLU output overlaps only the unfilled weight copy<br>- the Q8_1 copy of a layer's input is carried across the routed-MoE graph split, so the routed experts do not quantize it again; bit-identical<br>- mmvq: the dense gate/up + GLU fusion at the verify width (2-8 tokens, RDNA4), the launch also publishing the down projection's Q8_1 input; the shared expert's 3 launches per layer become 1; bit-identical<br>- mmvq-moe (RDNA4): rows per block 8 (8-10 K-blocks) or 4 (11-15) where 2-row blocks leave the last pass partly idle; the Q5_0 MoE down at K 320 goes 48 -> 34 us at 4 tokens; output changes at rounding level (KLD ~0)<br>- hyperconn: hc_combine_norm also writes the Q8_1 MMQ activation of its dense consumer, so that matmul skips its own quantize (prefill, 64+ tokens); 31.5k prefill +1.9 %, 259.6k needle +1.4 %; bit-identical | `GGML_CUDA_FUSION_CHECK_LEAVES=0`; `GGML_MOE_FUSE_COPY_ALIAS=0`; `GGML_CUDA_Q8_1_CARRY=0`; `GGML_CUDA_DENSE_GLU_VERIFY=0`; `GGML_CUDA_MOE_RPB_K=0`; `GGML_CUDA_HC_CN_MMQ_Q8=0` |
| 0004 | **scheduler and meta device: overlap under `-sm tensor` and layer pipelining**<br>- layer split with pipeline parallelism overlaps the devices on ROCm: host inputs go through a pinned per-(backend, copy) ring uploaded on the split's stream; opt-in `LLAMA_KV_N_PAD_PREFILL_POW2=1`<br>- multi-device: `alloc_splits` does not drain before re-pointing a graph when no buffer grows; with `-sm tensor` it drains right after the re-point instead (2K-8K prefill +7-9 %, 34K without its slow mode, decode unchanged), with `-sm layer` not at all (the devices overlap ubatches)<br>- `-sm tensor`: graph inputs in pinned memory (the meta device's first child host buffer type), uploaded asynchronously per device; host compute buffers kept across the drop<br>- meta: the split-input copy of a split host weight is sized at the largest device slice, not the whole tensor<br>- `-sm tensor` ubatch overlap: asynchronous graph-input views, asynchronous CPU-split output upload, deferred input wait<br>- meta (tensor split): cheaper split-state misses -- lean source states, states derived between the allocation and compute lookups (the walk pruned per buffer is the release's since r470, PR #466); agent-turn prompt time -10 %, outputs identical<br>- layer split, pipeline staging: a stage buffer's free event is recorded on the consumer's own backend and a fill waits on its own backend's event. After a refused fill on one GPU the release recorded the other GPU's event ("invalid resource handle" at the first long prompt, `-sm layer` with host experts); `-sm tensor` never pipelines. Offered as rdna-boosts PR #438 | `GGML_SCHED_INPUT_STAGE=0`; `GGML_SCHED_DEFER_ALLOC_SYNC=0` (upstream drain), `=1` (no drain), `=2` (drain after the re-point); `LLAMA_META_HOST_BUFT=0`, `GGML_SCHED_ASYNC_USER_INPUT=0`, `GGML_GALLOC_DROP_HOST=1`; `GGML_META_SLICE_ALLOC=0`; `GGML_SCHED_ASYNC_INPUT_VIEWS=0`, `GGML_SCHED_ASYNC_CPU_OUT=0`, `LLAMA_DEFER_INPUT_WAIT=0`; `GGML_META_SS_LEAN=0`, `GGML_META_SS_DERIVE=0` |
| 0005 | **server / llama: checkpoint and state copies**<br>- server: when the last prompt chunk is the checkpoint tail and has the verify width (draft n_max + 1), all its rows are outputs, so the first verify reuses the tail's graph (agent-style 2K extensions -3.4 % time)<br>- llama-batch: ubatch data blocks that no ubatch references any more are reused instead of freshly allocated (capped at 256 MiB, `LLAMA_UBATCH_REUSE_MIB`), so the MTP draft no longer zero-fills and page-faults ~100 MiB of state rows after every long prompt; server-thread page faults -92 %, 4.2k-token request -20..27 ms; output unchanged<br>- checkpoint and state copies: a checkpoint's state copy is queued before the next batch and finished after it, so the host-side copy overlaps GPU work (agent turns -11..-12 ms); a state copy larger than the pinned stage (`LLAMA_STATE_ASYNC_MAX_MIB`, 256) runs the batched copy in rounds of the stage size instead of tensor by tensor through pageable memory (350 MiB prompt-cache save 52-68 -> 20-37 ms, its load -26..-32 ms); a fresh large prompt-cache buffer (64 MiB or more) gets n/16 of extra capacity, so the next saves of a growing conversation reuse it (120-130K-token agent-turn saves 0.33-0.37 s -> 0.12-0.13 s). Same bytes<br>- r498 removed the release's single-region state stage that the queued checkpoint copy used; with the per-device stage the copy is not queued until it is ported there (two-GPU production already took the per-device copy at r491) | `LLAMA_CKPT_TAIL_OUTPUTS=0`; `LLAMA_UBATCH_REUSE=0`; `LLAMA_CKPT_ASYNC=0`, `LLAMA_STATE_ASYNC_ROUNDS=0`, `LLAMA_SERVER_CACHE_SLACK=0` |
| 0006 | **MMB on RDNA4: NVFP4**<br>mmb: NVFP4 weights take MMB instead of MMQ on RDNA4, dense and routed (the release enables the routed path only with `GGML_CUDA_MMB_ROUTED=1`). Qwen3.8-27B NVFP4 prefill +30-37 %, Inkling-2-Mini +17-37 % (llama-bench pp512/pp2048), decode unchanged; output differs at rounding level (KLD 0.0005 / 0.0020). Other GPUs and other weight types are unchanged. Its MXFP4 register-table dequant (rdna-boosts PR #395) is in the release since r411 | `GGML_CUDA_MMB_NVFP4=0` |
| 0007 | **our `--host-experts mmap` expert-cache tier**<br>- the mmap expert-cache tier: the code in `moe-expert-tier.inc` / `moe-expert-tier-state.inc` (its namespace-scope env flags are initialised by named functions, not lambdas: clang can give lambdas in different reopened anonymous namespaces of one TU the same symbol, so one flag would read another's variable) and the hooks by which the release's `moe-expert-cache.cu` calls it for sparse tables. Also: the device remap and the tier remap predicate refuse a table whose fill failed; identity (fully resident) tables are served in place above the band (warn-once `MOE_INPLACE_MISS` tripwire); a table counts as pool-backed only when the pool was requested; the release's fused prefill and take-over promise work with tier tables (gate/up lanes with different remaps count as mixed)<br>- moe cache: a device-remap call does not re-batch a sibling already taken over in the same round<br>- moe cache: the release's in-place prefill stands down when a sparse table exists (only reachable with a GTT arena and mixed tables; inert on discrete GPUs)<br>- KV segment: under `GGML_MOE_KV_LEND=1`, the lent KV rows past the context in use are an expert-cache tier below the arena (heat-seeded, then demand-filled from the RAM tier); every device lends its own K/V slices under `-sm tensor`. One take-back per request (the server hints the prompt length; the hint returns to 0 when idle) instead of stepwise takes during long prefills; small prefill ubatches (decode band < n < 512) read non-resident experts from their KV copies; per-source counters in the tier report<br>- the mmap tier's heat map: opened in `--host-experts mmap` mode; the persisted-heat seed of a sparse table fills through the tier code (a pinned staging copy, not a pageable copy from the mapping); the staged fill at sizing takes the hottest experts; the release's arena settle skips layers that hold an mmap-tier table (re-sizing such a layer would free the table and turn the RAM tier off)<br>- moe cache: prefill staging -- the prefill prefetch's staging buffer is released right after its last reader, so the RAM-tier fill for the next layer starts a layer earlier (pre-MoE stalls 570 -> 83 ms per GPU at 26K, prefill 8K +2.4 %, the first cold request +20 %); at prefill widths one layer's routed host-expert tables share one graph split, so the gate and up run in one graph_compute and the MMQ gate/up pair fusion can fire in prefill; an unused successor expert is staged only up to the MMQ tail pad (512 bytes), not whole (8 x ~386-token prompts +5 %). Bit-identical<br>- the release's f16 routed-expert GEMM (r494, K-quant expert tables) fills the tier's in-place prefill tables before it reads them, and only for tables it takes | per feature; `MOE_EXPERT_PREFILL_IN_PLACE=0`, `GGML_MOE_POOL_TABLE_REQ=0`; `GGML_MOE_DEVREMAP_REBATCH=1`; opt-in `GGML_MOE_KV_SEG=1`; `GGML_MOE_KV_SEG_TAKE1=0`, `GGML_MOE_KV_SEG_PF=0`; `LLAMA_MMAP_HEAT_OPEN=0`, `GGML_MOE_STAGE_HEAT_RANK=0`, `GGML_MOE_SETTLE_SPARSE=1` (release behaviour); `GGML_MOE_PF_EARLY=0`, `GGML_SCHED_MOE_LAYER_SPLIT_PF=0`, `GGML_MOE_PF_TRIM_SUCC=0` |
| 0008 | **one-token GLU -> Q8_1 (gemma4 decode)**<br>The three gemma4 decode fusions of rdna-boosts PR #402 (attention-tail norm hub, V path, next-layer input norm) are in the release since r428<br>- cuda: one-token GLU -> Q8_1 with the exact bytes of quantize_q8_1: the expert down input on RDNA3_0, the dense gate/up + GLU (gemma4's shared MLP) down input on RDNA3_0 and RDNA4, and gemma4's merged expert gate_up weight through the fused MoE gate/up + GLU kernel (two row views of the same weight); bit-identical. With the release's #396 fusions: gemma-4-26B-A4B decode +12 % on a 7900 XTX, +9.9 % on an R9700 | `GGML_CUDA_GLU_Q8_1_MOE_RDNA3=0`, `GGML_CUDA_DENSE_GLU_Q8_1TOK=0`, `GGML_CUDA_MOE_MERGED_GLU=0` |
| 0009 | **CUDA runtime: graphs, row reads, graph chunks**<br>- CUDA graph eviction counts active time only (idle gaps capped at 1 s); the looked-up graph is never evicted<br>- cuda: queued (async) row-block reads without one copy per row. The device that allocated the pinned destination copies 2-D; another device gathers the rows on the device, copies each 16 MiB chunk once and scatters it from a stream callback. In the release these reads were one copy per row, which under `-sm tensor` made a ~2 GB agent prompt-cache save take 17-20 s; now 0.17-0.38 s<br>- cuda: CUDA graph chunks of 1024 nodes on RDNA3_0 (gfx1100 gemma-4-26B-A4B decode tg128 +0.3 %, Qwen3-30B-A3B +1.2 %); other archs keep 512. Found with AMD Hyperloom KernelForge<br>Its RDNA4-only grid stall pad (rdna-boosts PR #397) is in the release since r413 | `GGML_CUDA_ROWS_ASYNC_GATHER=0`; `GGML_CUDA_GRAPH_CHUNK_SIZE=512` |
| 0010 | **mmvq on RDNA3 / RDNA4**<br>- cuda: on gfx1100, dense mmvq at 2-8 columns uses several rows per block for MXFP4, Q3_K, IQ3_S, IQ2_XXS / XS / S and Q2_K too (each row keeps its thread mapping, K order and reduction). Idea from achyudh/llama.cpp 31e75fe27f; bit-identical<br>- cuda: on RDNA3_0 the 1-token dense Q8_0 gate/up + GLU and the down projection run in one launch (the down blocks wait for each 32-row group of the GLU Q8_1 they read); gemma-4-26B-A4B tg128 +0.6 % on gfx1100; bit-identical. Found with AMD Hyperloom KernelForge<br>- mmvq: RDNA4 dense Q6_K at verify widths (2-8 tokens) issues the next K step's weight loads before this step's dot products and runs two rows per block; bit-identical. Found with AMD Hyperloom KernelForge<br>The gfx1100 wave-stall pad and the RDNA3_0 Q8_0 two-row rule (rdna-boosts PR #429) are in the release since r430; here the two-row rule also stays off for the one-launch dense MLP above, next to the release's dense GLU gate/up exclusion<br>- r435 (issue #432) added the release's own RDNA3_0 two-row rule for IQ3_S / IQ3_XXS / IQ2_S; the rows table here is checked first for one-warp launches and keeps its row counts for IQ3_S and IQ2_S; IQ3_XXS, where both give 2 rows, is left to the release's rule (both exact) | (none; gfx1100 rows table); `GGML_CUDA_GLU_DOWN_1TOK=0` |
| 0011 | **MMQ prefill on RDNA3 / RDNA4**<br>- mmq: the RDNA4 routed compact kernel takes Q5_0 expert tables with the IQ4_NL bands, so prefill reads experts in place instead of gathering the whole table per layer, and skips work that is never written: warps whose rows are all past the tile's live rows, WMMA column groups with no live column (a copy of the loop per live count) and a second K half entirely past the row length (routed MMQ -27 % per launch, prefill +2-3.5 %); bit-identical<br>- mmq: on AMD WMMA (RDNA3 / RDNA4) the int32 accumulator starts at the bits of 1.5 * 2^23 and is read back as a float minus that bias, exact for these sums, replacing v_cvt_f32_i32 (which has no dual-issue form). From achyudh/llama.cpp 74404fd087; MoE prefill +1-2 %, bit-identical<br>- mmq: RDNA4 routed MoE MMQ -- gate/up tile loaders pipelined (raw fetch one K step ahead, half-K x tile, y tile prefetched, 128-bit write-back), down at I = 64 with split J and a one-shot K tail. Found with AMD Hyperloom KernelForge (bit-exact campaigns on the Flash-Next per-GPU shapes), merged by hand and reviewed. Prefill +3.6 % (63K), +2.4 % (4K), decode unchanged; bit-identical<br>- mmq: RDNA4 dense Q6_K -- the x tile one K half at a time, the next K step's raw words prefetched into registers, scales stored as float(sc) * d, a Q6_K tile config with 3 blocks per WGP. Production prefill +2.6 % at 63K, +1.6 % at 4K, decode unchanged; bit-identical. Found with AMD Hyperloom KernelForge<br>- mmq: RDNA4 Q8_0 -- the next K step's x words and y half held in registers across the WMMA work, one K half of the x tile in LDS, dense J=64 / J=112 tiles (with the Q6_K verify-width mmvq in 0010: production prefill +2-2.6 %); bit-identical. Found with AMD Hyperloom KernelForge<br>- mmq: RDNA3_0 routed NVFP4 prefill -- compact tiles (one per expert and 128-column block), the next K tile prefetched into registers, a biased i32 WMMA accumulator, a half-K weight tile with 3 blocks per WGP, the per-expert NVFP4 weight scale in the epilogue; Inkling-2-Mini UD-IQ4_XS pp2048 +20.7 % on a 7900 XTX, tg unchanged; bit-identical. Found with AMD Hyperloom KernelForge | `GGML_MMQ_Q5_0_COMPACT=0`, `GGML_CUDA_MMQ_DEADSKIP=0`; `GGML_CUDA_DISABLE_MMQ_ROUTED=1` (the whole routed compact path) |
| 0012 | **Inkling 2 on RDNA3_0 / RDNA4**<br>- Inkling 2: the short conv fusion reads the conv state in place (the release's graph reads the past from the cell the new state is stored over, so the fusion never formed); the convs with input-dependent taps too, with the tap product and sum as v_mul_f32 / v_add_f32 (HIP clang had contracted them into an FMA, which the unfused ops do not do); -265 launches per Inkling decode token; bit-identical<br>- Inkling 2: on RDNA3_0 and RDNA4 each layer's relative-bias table (a MUL_MAT through MMVF, then the sinks subtraction) runs in one launch (MMVF took ~3 ms per prefill layer, 13.5 % of a 16K prefill); bit-identical. Since r547 the release fuses this table itself (not bit-identical to the unfused ops), and its fusion runs in place of this one<br>- llama: the Inkling 2 relative-position bias index is written in place, from cell positions read once per stream, over up to 8 threads (it was a fresh vector of ~70M entries per ubatch at 2048 tokens and 32K context); the same values; 7900 XTX pp2048 at 16K / 32K +12 % / +11 %<br>- flash attention: on RDNA3_0 and RDNA4 the D = 128 indexed-bias tile runs 64 columns instead of the 8-column HIP cap (upstream #33063), so each K/V tile serves 8x the queries; compiled without register spills (mask, bin index and bias prefetched one step ahead, a packed PV product); Inkling-2-Mini pp2048 at 16K / 32K +31 % / +86 % on a 7900 XTX. R9700 pp2048 at 32K +21 %. Not bit-identical (KLD 0.0020 on gfx1100, 0.0031 on gfx1201, against the 8-column tile); other archs keep the cap<br>- mmvq-moe: on RDNA3_0 a row whose 2-row block leaves the last (row, K-block) pass partly idle takes 4 or 8 rows per block (Inkling NVFP4 gate/up -> 4, down -> 8); Inkling-2-Mini tg128 +4.7 % on a 7900 XTX; bit-identical<br>- RDNA4 NVFP4 MoE prefill on MMB: half-K pipelined tiles with the E2M1 dequant through the FP8 convert, one launch for the big and small routed tiles, a multi-warp ids helper; on the release graph the per-expert weight scale is applied in the MMB epilogue, the merged gate_up GEMM computes SiTU and writes the BF16 input of the down GEMM, and the down GEMM sums the MoE weighted reduction. Inkling-2-Mini pp2048 on an R9700 +15-19 % (+8-10 % at 16-32K); bit-identical. Found with AMD Hyperloom KernelForge, reworked and reviewed by hand<br>- Inkling 2: a depth mix with one query (the SWA layers' attention mix) is its own query column, so the attention inputs reshape it instead of a CONT (about 80 copies per decode token). When the allocator places a fused depth mix over an input it still reads, the fusion writes a scratch copy and moves it over dst; bit-identical<br>- Inkling 2 NVFP4 MoE decode on RDNA3_0: the down launch applies its per-expert weight scale in the MMVQ epilogue, so the MoE down + reduction fold reads the scaled product and the separate scale pass goes (44 launches per decode token); the NVFP4 MoE GEMV loads an item's nibbles, scale and activation at once and decodes UE4M3 without branches; the gate_up launch computes SiTU and writes the down projection's Q8_1 input (42 + 42 launches per decode token); bit-identical<br>- Inkling 2 decode: the adjacent Q / K / V loop controllers of a one-token step in one launch pair, with the graph built in level order so they are adjacent (7900 XTX Inkling-2-Mini decode launches per token 1786 -> 1698); bit-identical. The depth mix with its loads issued up front, the loop controller reading its message in place and the FILL + PAD launch (rdna-boosts PR #429) are in the release since r430 | `GGML_CUDA_INKLING2_CONV_IN_PLACE=0`, `GGML_CUDA_INKLING2_CONV_DYN_IN_PLACE=0`; `GGML_CUDA_INKLING2_REL_TABLE=0`; `GGML_CUDA_FATTN_TILE_BIAS64=0`; `GGML_CUDA_MOE_RPB_PACK=0`; `GGML_CUDA_MMB_SCALE_EPI=0`, `GGML_CUDA_MMB_SITU=0`, `GGML_CUDA_MMB_RED=0`; `GGML_CUDA_INKLING2_MIX_SCRATCH=0` (the fusion declines in that case); `GGML_CUDA_MWR_DOWN_SCALE=0`, `GGML_CUDA_MOE_NVFP4_WALK=0`, `GGML_CUDA_MOE_SITU_EPI=0`; `GGML_CUDA_LOOP_CTRL_BATCH=0`, `LLAMA_INKLING_LEVEL_ORDER=0` |
| 0013 | **Inkling 2 under `-sm tensor` (port of upstream llama.cpp PR #32751)**<br>The open upstream PR's 10 commits (as of 2026-11-28), squashed: Inkling 2 runs under `-sm tensor` with the KV history split and the attention / FFN history mirrored, DSpark drafts included. 2x R9700: KLD 0.0029 against one GPU (IQ4_XS, 2 x 16K), as the PR reports; the one-GPU graph changes are bit-identical here and speed up one-GPU prefill +3-7 %. Local change: the meta buffer's offset scaling takes the immediate source only for a view op; an in-place op such as SET_ROWS scales against its view source as before | (none) |
| 0014 | **graph: conv-state rollback windows -- the replay guard and one slot order per (graph, device)**<br>r438 (TODO #425) restored the rollback windows that r417 had removed, so Inkling 2, LFM2 / LFM3 and Nemotron-H store their short-conv state with a drafter again. On top of the release's restore: a replay context (the delta-net and KDA families, which keep their conv history through the replay) returns before the windows, as in r417 (defensive: no replay arch reaches it today); and the slot order is built once per (graph, device) and shared by every conv layer, instead of three launches per conv layer per graph (issue #291). Depth 0 is unchanged; bit-identical | `LLAMA_SHARE_SLOT_REV=0` (the slot order per layer, as the release builds it) |
| 0015 | **server: the n - 4 checkpoint without a separate pass**<br>- server: short prompt remainders take no separate checkpoint pass: The server runs the last 4 tokens of a prompt as a pass of their own, so it can checkpoint the recurrent state 4 tokens before the end (prefix reuse when a chat template re-renders the tail). That extra pass plus the state copy costs a whole forward pass per request (Qwen4-35B-A3B with MTP on 2x R9700: ~30 ms). When a batch starts with at most 64 prompt tokens left, it is now one pass: the checkpoint taken before the batch serves the restore, and the next turn recomputes at most 64 more tokens. Applies to every checkpointed model. Short prompts: Qwen4-35B-A3B -30 ms, Flash-Next -41..-47 ms per request; their output equals `--ctx-checkpoints 0`<br>- keep-tail: the n - 4 checkpoint without a separate pass (replay memory): For longer prompts on a replay memory (qwen4exp), the prompt's final pass keeps its last 4 tokens pending, the way a short ubatch is kept, so the committed state is the one 4 tokens before the end and the checkpoint is taken right after that pass (a new state flag writes the committed state). The GDN op gets a keep-tail parameter (CUDA commits inside its sequential tail, CPU likewise); the graph reads the kept count from the memory. 2x R9700 with MTP: prompt time -22 ms per request (Qwen4-35B-A3B) and -38..-42 ms (Flash-Next) from 64 words up; decode cost per step unchanged. A restore resumes from the committed state; its continuation logits differ from a state computed in a separate pass only at the rounding level that a different batch split gives. Output changes like any batch-split change | `LLAMA_CKPT_SHORT_TAIL=0`; `LLAMA_CKPT_KEEP_TAIL=0` |
| 0016 | **topk-moe: the fused router + topk launch pads past the gfx1201 grid stall**<br>The router + topk launch is n_experts blocks of 256 threads; at 256 experts that is the gfx1201 dispatch-stall shape, which the unfused router already pads. The fused launch now pads too (the padding block returns before its logit and the counter), and RDNA4 takes the fused launch with 256 experts (it declined above 128 experts) wherever the launch pads. Qwen4-35B-A3B Q4_K_M, 2x R9700 `-sm tensor`: tg128 +0.5-1.0 %; Qwen3.6-35B-A3B +1.0-2.5 % (`-sm tensor` and one GPU); bit-identical | `GGML_CUDA_ROUTER_TOPK=0` (`=2`: on regardless of the RDNA4 gate) |
| 0017 | **concat_non_cont: the few-rows row split steps off the gfx1201 dispatch-stall grid sizes**<br>The release's few-rows concat split (r465, from PR #444) can land a split grid on a gfx1201 dispatch-stall size; it now takes one block less per row instead (the kernel's row index is blockIdx.x / nsplit, so it cannot take a padding block). A copy, so bit-identical | `GGML_CUDA_GRID_STALL_PAD=0` |
| 0018 | **gfx1100: Q8_0 GEMV rows per block at the verify width**<br>RDNA3_0 (gfx1100) Q8_0 mmvq at 2-8 token columns: two rows per 8-warp block from 256 blocks on, one-warp blocks keep one row. Only the row-to-block map changes: bit-identical. Qwen4 MTP-3 decode +1.0 % on a 7900 XTX; gfx1201 does not take this path | build: `GGML_MMVQ_RDNA3_Q8_0_RPB_WIDE=1` |
| 0019 | **router + topk-moe fold: 512 experts, BF16 router weights and the 2..4-token verify columns**<br>The one-launch router MUL_MAT + topk-moe fold took only F32 routers with up to 256 experts and one token. It now also takes 512 experts, BF16 router weights and T = 2..4 token columns (RDNA4; on RDNA3_0 the verify columns, `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY=0` off). mul_mat_vec_f's dot and multi-warp reduction move into two shared device helpers that both kernels run, so the logits keep their bits. Flash-Next MTP-3 decode +0.5-1.5 % | `GGML_CUDA_ROUTER_TOPK=0` |
| 0020 | **the QK rotate reorder takes a VIEW Q and the 2-8 token verify graphs (gated attention)**<br>Gated attention (Flash-Next, Qwen4-35B-A3B) reads Q as a strided VIEW of the merged Q + gate projection, and under MTP its attention runs at 2-8 tokens, so the QK pair fold with the V-FWHT never matched there: the Q chain, V's rotation and the K chain were three launches per attention layer and verify step. The reorder now also takes a VIEW at the projection (graphs of at most 8 tokens) and defers the rotation at 2-8 tokens. Bit-identical; Flash-Next MTP-3 decode +0.25..0.4 % | `GGML_CUDA_QK_ROTATE_VERIFY=0` |
| 0021 | **dense row concat at the MTP verify width (RDNA3_0, Q8_0)**<br>The shared-expert gate / up GEMVs and the attention K / V GEMVs ran as two back-to-back ksplit launches at a verify width. The dense row concat now takes 2..4 tokens on RDNA3_0 for Q8_0 when every segment would take the concatenated launch's configuration: one launch, each block one segment's rows, every row its unchanged dot product. Bit-identical; Qwen4 MTP-2 decode +1.1..2.3 % on gfx1100 | `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0` |
| 0022 | **qwen4exp: `LLAMA_QWEN4EXP_DFLASH_TAP_MIX` taps the post-mix attention input for DFlash drafters**<br>A DFlash drafter trained on the hc model's per-layer attention input (the output of the hc mix) reads the stream mean instead in the release. `LLAMA_QWEN4EXP_DFLASH_TAP_MIX=1` makes the layer-input tap the post-mix tensor for the layers the drafter reads. Default off; output of the target model unchanged | `LLAMA_QWEN4EXP_DFLASH_TAP_MIX=1`: on |
| 0023 | **RDNA4 verify-width row concat for Q6_K (GDN qkv + z, attention q / k / v)**<br>At the MTP verify width (2..4 tokens) on RDNA4, same-activation Q6_K projections run as one ksplit launch: the GDN attn_qkv + attn_gate (z) pair and the attention q / k / v triple. Segments may differ in row count and keep their own column strides; a row's dot product does not depend on the launch's rows per block on RDNA4, so every segment only has to be a multiple of 4 rows. The graph moves z directly in front of attn_qkv at 2..4 tokens. Bit-identical; 59 fewer launches per verify step, Flash-Next MTP-3 decode +0.9..1.6 % on R9700 | `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_RDNA4=0`, `GGML_CUDA_GDN_QKVZ_REORDER=0` |
| 0024 | **RDNA4 shared-expert down projection co-launched with the router + topk launch**<br>At the verify width (4 tokens) of 512-expert MoE layers with an F32 router, the shared expert's Q8_0 down projection runs as extra blocks of the router + topk launch instead of its own launch. Neither half reads the other's output, and each block computes exactly what it computes in its own launch (check mode `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1`, graphs off, compares every output word). Default off. Flash-Next UD-IQ4_XS, 2 x R9700 `-sm tensor`, MTP-3: 48 fewer launches per verify step, decode at 101K context +2.3 %, 4.4K flat; bit-identical | `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=1` turns it on |
| 0025 | **Opt-in per-request n-gram draft gate and draft step log**<br>With `ngram-mod` next to the MTP drafter, `LLAMA_SPEC_NGRAM_GATE=1` verifies an n-gram draft only while n-gram drafts have been beating MTP for this request: each draft is scored as tokens per verify time against the measured MTP rate (EMA, closed after two losses in a row). Skipped drafts are scored against the tokens generated afterwards, so the gate reopens without paying a verify. Active while one sequence is drafting. `LLAMA_SPEC_STEPLOG=1` logs one line per accepted draft. Both default off | `LLAMA_SPEC_NGRAM_GATE=1`, `LLAMA_SPEC_STEPLOG=1`: on |
| 0026 | **Recurrent rollback window sized for ngram-mod drafts**<br>On hybrid recurrent models an ngram-mod draft longer than the rollback window (sized from the MTP n-max) made the server save a host checkpoint of the recurrent state before every such verify and restore + replay it on a partial accept. The window now also covers the ngram-mod draft length, capped before the context is created at the MoE verify band - 1, below the ubatch, and not widened when ngram-mod drafts cannot be that short. Flash-Next 2 x R9700: a 15-token verify 77.5 -> 47.6 ms. Output unchanged for a given draft length | none (applies when ngram-mod is enabled with a model drafter) |
| 0027 | **meta: the last subgraph ends before trailing host views**<br>Under `-sm tensor` the meta device skips views of host-resident tensors when it cuts a graph into subgraphs, but closed the last subgraph only at the graph's last node. A graph that ends on such a view never closed it and hit `GGML_ASSERT(i_start == cgraph->n_nodes)`: since r547 the DSpark input block ends on a view of its host-resident `mask_embd` weight, so Inkling-2-Mini with a DSpark drafter aborted on its first draft. The last subgraph now ends at the last node that is not a host view, and the trailing views fall into it. Graphs that do not end on a host view are unchanged | none (fix) |

## Settings that matter for this series

- `-cram 10240`: 10 GiB of RAM for the prompt cache, so two long-context agents can take turns on the
  GPU and swap their contexts through RAM instead of re-reading their prompts.
- `LLAMA_SERVER_CACHE_HUGEPAGE=0`: 4 KiB pages for the prompt-cache save buffers. With transparent huge pages in
  `madvise` defrag mode and the page cache filling RAM (the mmapped host experts), huge pages made 120-130K-token
  saves stall 2-11 s in direct compaction on our 59 GB host; with 4 KiB pages they take 0.33-0.37 s (0.12-0.13 s
  when 0005 lets them reuse a buffer).
- `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`: the release's lazy idle slots cost 4-6 % decode here; with them off, the release's idle clear-first keeps long agents taking turns from re-processing their prompts.
- `LLAMA_SERVER_KV_ADMIT_RESERVE=16384`: the reply reserve per request of the release's KV admission (its default is
  n_ctx / slots = 64K at 256K and 4 slots), so two long prompts still fit side by side.
- `LLAMA_TP_FFN_EVEN=1`: the release's opt-in even FFN / shared-expert split.
- `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=1`: the shared-expert down / router + topk co-launch (0024).
- `--spec-type ngram-mod --spec-ngram-mod-n-max 7` next to the MTP drafter, with `LLAMA_SPEC_NGRAM_GATE=1` (0025, 0026):
  n-gram drafts of up to 7 tokens, verified while they beat MTP for the request. Verify batches stay at 8 rows, the
  same kernels as MTP, so output is identical to MTP alone. Flash-Next, five prompts (code, edit, JSON, mixed, prose):
  190.9 -> 210.4 t/s greedy, 188.5 -> 210.4 at temperature 0.7; edits gain the most (+32-44 %), the others are flat.
- `GGML_CUDA_MOE_KQ_I8_IQ=0`, `GGML_CUDA_MMB_Q80_I8=0`: the release's exact INT8 prefill paths for routed IQ experts
  (r516) and dense Q8_0 (r517) off. Same output here, but on this configuration (`-ub 4096`, host experts) the routed one
  fills the whole expert table instead of reading the routed experts in place (0007), and the dense one is slower than
  the MMQ path (0011): 4.4K-token prompts 3,370 t/s with both on, 3,464 / 3,662 with one off, 3,793 with both off.
- `GGML_MOE_KV_LEND=1`, `GGML_MOE_KV_SEG=1`: the KV segment (0007).
- `GGML_MOE_PREFILL_INPLACE=1`, `GGML_MOE_PF_PREFETCH=1`: in-place prefill for tier tables, and RAM-tier experts staged one layer ahead.
- `MOE_HOST_POOL_TRANSPORT=map`: pins the host-read transport.
- `GGML_CUDA_ALLREDUCE=ce`, `GGML_CUDA_AR_P2P_LARGE=1`, `GGML_CUDA_AR_SPIN_TIMEOUT_MS=20000`: the copy-engine BF16
  all-reduce, with a timeout long enough for KFD queue stops.
- Slab and pool sizing: `GGML_CUDA_SLAB_HEADROOM_MIB=3072`, `GGML_CUDA_SLAB_WORK_MIN_MIB=2304`,
  `GGML_CUDA_SLAB_RING_PREFILL=0`, `GGML_CUDA_POOL_CACHE_MB=128`, `GGML_COMPUTE_BUFFER_MARGIN_PCT=3`.
- `LLAMA_SERVER_PREFILL_DUTY=32`: up to 31 decode-only steps between prefill steps, so a slot that is decoding runs
  about 1.6x faster while another slot prefills a long prompt (that prompt's first token comes about 20 % later).
  It only matters when requests overlap.

With 57.6 GiB of host experts, the expert cache holds 68.2 % in VRAM.

## Inkling-2-Mini

Inkling-2 support is the release's (upstream llama.cpp's). 0010 and 0012-0014 add RDNA3 / RDNA4 work and `-sm tensor`
on top of it. Unsloth
`Inkling-2-Mini-UD-IQ4_XS.gguf`, one GPU, `llama-bench -fa 1 -ngl 99 -ub 2048 -b 2048`, the plain r403 release ->
r403 + 14 (t/s):

| | 7900 XTX (gfx1100) | R9700 (gfx1201) |
|---|---|---|
| pp2048 | 1843 -> 2764 | 1966 -> 3183 |
| pp2048 at 16K | 1232 -> 2110 | 1391 -> 2216 |
| pp2048 at 32K | 738 -> 1732 | 1087 -> 1734 |
| tg128 | 51.6 -> 64.5 | 56.1 -> 63.8 |

The decode work added since these numbers (in 0010 and 0012) raises tg128 on the R9700 to 76.9 (r420 + 15; 70.7 at
16K, 66.6 at 32K); prefill is unchanged. 0012's 64-column FA tile is not bit-identical to the release's 8-column
tile (KLD 0.0020 on gfx1100, 0.0031 on gfx1201); everything else in 0010 and 0012 is.

## Qwen4-35B-A3B

Qwen4 support is the release's (block 0301, upstream llama.cpp PR #33626). 0017 and 0018 are Qwen4 decode work
(0016 helps it too), 0015 its checkpoint cost; r441 took the former 0015 / 0016 (rdna-boosts PR #437), r465 the
former 0017-0019 (PR #444) and r538 the GDN verify-step folds (former 0018, 0019, 0021, 0022, 0025-0027, 0030;
PR #534). `Qwen4-35B-A3B-Q4_K_M.gguf` (BF16 hc), 2x R9700 `-sm tensor`:
tg128 124.6 (102.7 with the r420 release alone; `llama-bench -ub 2048`), 119.3 at 16K. Server with the MTP head (draft
n-max 3): decode 228 t/s on the 512-token prompt set, prompt 5,380 t/s on 4K prompts, 6,200 t/s at 31.5K.

## Validation (r547 + 27, 2026-12-17)

- Rebased from r545 onto r547 (upstream `c4b6890f8`), 26 patches plus 0027. The release's CUDA header split moved
  code into `common-context.cuh`, `mm.cuh`, `mmq-config.cuh` and `mm.cu`; 0022 is now an override of the release's
  own DFlash layer-input tap.
- Production model in the deploy configuration: greedy, the 30K depth text, the 256K needle (6,358) and the
  Qwen4-35B-A3B hashes equal r545 + 26; the 4.4K prompt set, mid prefill and the 2.8K depth text changed, with
  full-logit KLD 0.000000 against r545 + 26 (same top token 99.992 %, same perplexity); 0 faults. Decode and
  prompt processing equal to r545 + 26 within noise.
- Inkling-2-Mini (`-sm tensor`, UD-Q8_K_XL): the release's relative-bias fusion changes the output, KLD 0.0020
  against r545 + 26 (same top token 98.2 %, perplexity +0.09 %); decode +4-5 % plain, +3-10 % with the DSpark
  drafter (which needs 0027).
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer`
  and `-sm tensor`, Inkling-2-Mini with the new reference): 0 problems, 0 faults. No stress run.

### r545 + 26 (2026-12-17)

- r545 + 24 plus 0025 (n-gram draft gate) and 0026 (rollback window for ngram-mod drafts); the deploy compose turns
  on ngram-mod n-max 7 with the gate.
- Production model in the deploy configuration: every hash equals r545 + 24 (greedy, prompt sets, mid prefill, depth,
  256K needle 6,358), Qwen4-35B-A3B hashes unchanged, 0 faults. Five-prompt decode +10.2 % greedy and +11.6 % at
  temperature 0.7 with identical text; two concurrent requests flat.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer`
  and `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults. No stress run.

### r545 + 24 (2026-12-17)

- Rebased from r542 onto r545 (same upstream `8e821c729`), still 24 patches. r545 (issue #547) gives a continuing
  prompt the room left next to a decoding slot when `-b` equals `-ub`, so 0001 drops its own fallback and the
  `LLAMA_SERVER_WHOLE_UBATCH_ONLY` knob; r545 also removed the extra input copy in the scheduler. r543 (fused indexer
  in the verify band) and r544 (server text reuse) needed no changes here.
- Production model: every hash equals r542 + 24 (greedy, prompt sets, mid prefill, depth, 256K needle 6,358), full-logit
  KLD 0.000000 with the same perplexity, 0 faults; decode and prompt processing equal to r542 + 24 within noise. A 35K
  prompt next to a decoding slot finishes in 15 s while that slot keeps decoding at 73 t/s.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer`
  and `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults. No stress run for this rebase.

### r542 + 24 (2026-12-15)

- Rebased from r534 onto r542 (same upstream `8e821c729`). The release took our eight GDN verify-step folds (rdna-boosts
  PR #534, r538: former 0018, 0019, 0021, 0022, 0025-0027, 0030), so the series is 24 patches; former 0020, 0023, 0024,
  0028, 0029, 0031, 0032 are now 0018-0024.
- r537 (PR #513) stores the Q8_1 block sum as d * sum(q); 0008's non-exact (verify-width) GLU -> Q8_1 arm now stores it
  the same way. This moves decode output on every Q8_1 path: production greedy and prompt-set texts change, full-logit
  KLD against r534 + 32 on the production model is 0.000000 with the same perplexity.
- 0001: r540 (issue #538) gives a continuing hybrid prompt no room next to another slot's decode tokens when `-b` equals
  `-ub` (whole-ubatch rule), which stalled a 35K-token prompt until the decoding slot finished; it now takes the room
  left, as before r540 (`LLAMA_SERVER_WHOLE_UBATCH_ONLY=1` keeps the release rule). The release's seq_compact scratch
  cell is checked against the KV lending line.
- Production model: 256K needle 6,358, 0 faults; decode +4.8 % on 4.4K-token prompts and +2.8 % on 101K, prompt
  processing +2.6 %, against r534 + 32 in the same session.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer`
  and `-sm tensor`, Inkling-2-Mini): 0 faults; hashes moved only on the Q8_1 paths r537 changed, and depth / multi-turn
  comparisons match the stock release. No stress run for this rebase.

### r534 + 32 (2026-12-15)

- Rebased from r527 onto r534 (same upstream `8e821c729`). Only 0006 changed: the release took Q5_0 and IQ3_S out of
  the RDNA4 MMB weight-type and dense sets (their exact INT8 dense prefill, r532 / r533); 0006 keeps those sets and adds
  its NVFP4 term to them as before.
- Production model: greedy, 101K and 4.4K prompts, mid-prompt prefill, depth, co-launch check and the 256K needle
  (6,358) are identical to r527 + 32; full-logit KLD against r527 + 32 is 0.000000 (also with `GGML_CUDA_MMB_Q50_I8=0`);
  Qwen4-35B-A3B Q4_K_M texts identical; 0 faults. Decode on 4.4K-token prompts reads 1.5 % lower than r527 + 32, the
  rest is unchanged.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer`
  and `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults. No stress run for this rebase.

### r527 + 32 (2026-12-15)

- Rebased from r523 onto r527 (same upstream `8e821c729`); all 32 patches unchanged except 0018: the window form is now
  declined where the release's prefill wave conv runs (steps over 16 tokens with the norm fold), since that form reads
  the transposed copy the window form skips. Before, MTP prompts that took it read an unwritten state; plain decode was
  never affected. With the fix the outputs equal `GGML_CUDA_GDN_CONV_REPLAY_WIN=0` on the production model, and
  Qwen4-35B-A3B MTP texts equal its plain texts.
- Production model: greedy, 256K needle (6,358), no-MTP texts and full-logit KLD (0.000000) identical to r523 + 32;
  the long-prompt MTP texts change as above. Without the 0018 change r527 + 32 was identical to r523 + 32 in every
  text, and the validation suites (7-model comparison against the stock release, one-GPU production configuration,
  `-sm layer` and `-sm tensor`, Inkling-2-Mini) gave 0 problems, 0 faults. No stress run for this rebase.

### r523 + 32 (2026-12-14)

- Rebased from r513 onto r523 (same upstream `8e821c729`). 0033 and 0034 were dropped: the release took them in r514
  (PR #516). 0005 keeps its state-copy rounds as the fallback behind the release's banded state streaming (r523, PR #522),
  which now takes states above the stage limit first; 0009's row-block reads sit beside the release's Windows staging.
- Production model: greedy, 101K and 4.4K prompts, mid-prompt prefill, depth, co-launch check and the 256K needle
  (6,358) are identical to r513 + 34; full-logit KLD against r513 + 34 is 0.000000 with the release's INT8 prefill
  paths on, off, and each alone; Qwen4-35B-A3B Q4_K_M texts identical; 0 faults.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer`
  and `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults. No stress run for this rebase.

### r513 + 34 (2026-12-14)

- Rebased from r507 onto r513 (same upstream `8e821c729`). The release moved RDNA-only helpers out of `common.cuh`
  into `common-rdna-host.cuh` / `common-rdna-dev.cuh`: 0003's `ggml_cuda_hc_cn_mmq_q8_mode()` now lives in
  `common-rdna-host.cuh`, and 0023 includes it in `topk-moe.cu`. No other patch changed beyond context.
- Production model: greedy, 101K and 4.4K prompts, mid-prompt prefill, depth, co-launch check and the 256K needle
  (6,358) are identical to r507 + 34; Qwen4-35B-A3B Q4_K_M texts identical; 0 faults.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer`
  and `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults.
- Stress: 2 h 10 min (same four sessions as before): 0 greedy mismatches, 0 faults, every session's greedy hash
  equal to r507 + 34's; cold and heat-map-seeded starts match.

### r507 + 34 (2026-12-14)

- Adds 0033 and 0034 (also offered to the release as rdna-boosts PR #516). Production model, Qwen4-35B-A3B Q4_K_M:
  greedy, 101K and 4.4K prompts, depth, co-launch check and the 256K needle (6,358) are identical to r507 + 32
  (their hc weights are Q8_0 / BF16, which 0034 does not take; 0033 is RDNA3_0 only).
- Qwen4-35B-A3B UD-IQ4_XS, 2 x R9700 `-sm tensor`: decode 103.2 -> 135.7 t/s plain, MTP-3 141.2 -> 167.6 (short prompt)
  and 136.1 -> 161.7 (long prompt), tg128 103.4 -> 135.3; `LLAMA_HC_MIX_Q6K=0` reproduces r507 + 32 exactly; 0 faults.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer`
  and `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults.
- Stress: 2 h 10 min (same four sessions as r507 + 32): 0 greedy mismatches, 0 faults, every session's greedy hash
  equal to r507 + 32's; cold and heat-map-seeded starts match.

### r507 + 32 (2026-12-13)

- Rebased from r491 onto r507 (same upstream `8e821c729`) and added 0032. Our try-fuse hunk follows the release's
  RDNA4 FP8 dense GLU arm; the hc mixer kernel takes the release's NT-store flag; 0007 keeps the release's staged-slot
  pass view (r501) beside our in-place miss path; our RDNA4 F32-split MMB tiles stay first and the release's new
  small tiles serve the other architectures; 0005 drops its hunk in the single-region state stage r498 removed.
- The release's f16 routed-expert GEMM (r494, default on for Q4_K / Q5_K / Q6_K expert tables) read expert tables
  directly, which skipped 0007's in-place prefill fill; 0007 now fills them before that kernel reads them.
- Output: the production model's experts are IQ / Q5_0 / Q2_0, which r494 does not take: greedy, 101K and 4.4K
  prompts, depth and the 256K needle (6,358) are identical to r491 + 31. Qwen3-30B-A3B and Qwen4-35B-A3B (Q4_K_M)
  texts move with r494's default; with `GGML_CUDA_MOE_KQ_F16=0` they reproduce r491 + 31 exactly.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer`
  and `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults; prefill and decode flat against r491 + 31.
- Stress: 2 h 10 min (one-GPU production configuration, `-sm tensor` all-VRAM, pipelined `-sm layer`, two-GPU
  production configuration with the mmap tier): 0 greedy mismatches, 0 faults; cold and heat-map-seeded starts match.

### r491 + 31 (2026-12-12)

- Rebased from r471 onto r491 (same upstream `8e821c729`). The release took the hc mixer pipelining (former 0031,
  rdna-boosts PR #462, r475); 0031 is now the RDNA4 Q6_K verify-width row concat. Our try-fuse hunks moved into the
  release's gate / up pair function; 0005 keeps the release's KV admission fit rule (#482) with our slack, clamped
  to the reservation limit; 0007's tier keeps the release's #471 full-table guard.
- Output: r483's RDNA4 dense Q4_K / Q6_K hipBLASLt route (prompts of 1536+ tokens) is the only production-model
  change: prefill-logit KLD 0.0114 against r471 + 31, 0 with `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0`. r491's exact top-k
  gating sum (8 or fewer experts used) moves Qwen3-30B-A3B and Inkling-2-Mini texts to the unfused chain's answer.
- Production configuration: greedy text identical to r471 + 31; 256K needle 6,358; decode +1.6 %, prefill +4.9 %
  (4K prompt). Validation suites (7-model comparison against the stock release, one-GPU production configuration,
  `-sm layer` and `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults. No stress run on this build.

### r471 + 31 (2026-12-10)

- Rebased from r461 onto r471 (same upstream `8e821c729`). The release took four of our patches: the per-call LFRU
  decay clock (former 0023, rdna-boosts PR #443, r471) and three Qwen4 GDN folds (former 0017-0019, PR #444, r465).
  0007 keeps the decay call on its device-remap path. The release re-ported the few-rows concat split (former 0020);
  0017 now only adds the gfx1201 grid-stall step to it. r470's split-state pre-warm (PR #466) prunes across buffers
  unconditionally, so 0004's `GGML_META_SS_PRUNE_XBUF` switch is gone (same logic). Former 0020-0022 are now
  0017-0019 and former 0024-0035 are now 0020-0031.
- Production configuration: greedy, 512-token set, 4K prompts, depth texts and the 256K needle (6,358) identical to
  r461 + 35. Qwen4-35B-A3B: short and 22K-prompt texts identical, with and without MTP.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults. No stress run on this build.

### r461 + 35 (2026-12-08)

- Rebased from r459 onto r461 (same upstream `8e821c729`). The grouped MTP h norm (former 0033,
  `LLAMA_MTP_HNORM_GROUPED`) is the release's default since r461 (rdna-boosts #454) with the same arithmetic, so the
  patch was dropped; the deploy compose keeps `LLAMA_MTP_HNORM_GROUPED=1`, now the default. Former 0034-0036 are now
  0033-0035. r460's portable `GGML_CUDA_NT_LOAD` replaced `__builtin_nontemporal_load` in the release; 0001's moved
  GLU -> Q8_1 block and 0035's hc mixer loads use it too (the same builtin on AMD).
- Production configuration: greedy, 512-token set, 4K prompts, depth texts and the 256K needle (6,358) identical to
  r459 + 36. Qwen4-35B-A3B: short and 22K-prompt texts identical.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults. No stress run on this build.

### r459 + 36 (2026-12-08)

- Rebased from r452 (via r455) onto r459 (same upstream `8e821c729`). Two parts of ours are in the release now and were
  dropped: 0002's qsa3 packs reading the Q8_0 cache directly (r456 dequantizes Q8_0 in the qsa3 pack kernel) and
  0004's prompt-ubatch graph rebuild under layer pipelining (r456, `LLAMA_PIPELINE_PREFILL_REUSE`). New: 0034 (DFlash
  tap switch), 0035 (GDN gathers in the F32 conv launch), 0036 (RDNA3_0 hc mixer); 0035 and 0036 bit-identical with
  their switch on and off. Small robustness fixes folded into 0001, 0007, 0015 and 0020.
- Production configuration: greedy, 512-token set, 4K prompts, depth texts and the 256K needle (6,358) identical to
  r452 + 33. Qwen4-35B-A3B: short texts identical; the 22K-prompt text moved with the release (r459 without our patches
  gives the same new text), so its reference was re-baselined.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini): 0 problems, 0 faults. No stress run on this build.

### r452 + 33 (2026-12-08)

- Rebased from r441 onto r452 (new upstream `8e821c729`, via r450). Every patch applied; the Inkling 2 short-conv in-place
  read in 0012 now uses upstream's `past_is_cell` alias check in place of ours. New: 0028 (QK rotate reorder at the
  verify width), 0029-0032 (Qwen4-35B-A3B verify-step launch folds), each bit-identical with its switch on and off;
  0033 (grouped MTP h norm switch). The deploy compose adds `GPU_MAX_HW_QUEUES=2` and `LLAMA_MTP_HNORM_GROUPED=1`.
- Production configuration: greedy, 512-token set, 4K prompts, depth texts and the 256K needle (6,358) identical to
  r441 + 27; Qwen4-35B-A3B texts identical. Flash-Next MTP-3 decode equals r441 + 27 with the grouped h norm (without
  it, -4..-6 % at depth from the release's whole-hc_dim norm).
- Inkling-2-Mini: texts moved from r450 on (upstream's vectorised depth_mix sums in a new order; with the old kernel
  forced every reference text returns); answers and speed unchanged, references re-baselined.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini): 0 faults. No stress run on this build.

### r441 + 27 (2026-12-07)

- Rebased from r440 onto r441 (same upstream `81a22ceb7`). r441 took rdna-boosts PR #437 (four Qwen4-35B-A3B decode
  folds), so the former 0015 / 0016 are gone and 0017-0024 are now 0015-0022. New: 0023 (per-call expert-cache decay
  clock; the deploy compose drops `MOE_EXPERT_CACHE_PERIOD=128`), 0024 (gfx1100 Q8_0 verify-width rows), 0025-0027
  (Flash-Next verify-step launch folds). Each new patch is bit-identical with its switch on and off.
- Against r440 + 24: production configuration greedy, 512-token set, 4K prompt and depth texts identical, 256K needle
  6,358; Qwen4-35B-A3B `llama-cli` (with and without MTP) texts identical; Flash-Next MTP-3 decode about +3 % from
  0025-0027 together.
- Nightly: the 7-model comparison against the stock release, the production configuration on one GPU, `-sm layer` and
  `-sm tensor` suites, Inkling-2-Mini, and a 4-session stress run with the 259.6k needle (6,358 every round), each
  session's greedy text constant across its rounds: 0 faults.

### r440 + 24 (2026-12-06)

- Rebased from r435 onto r440 (same upstream `81a22ceb7`). r437 took rdna-boosts PR #436: the GDN direct conv on
  the replay graph, x as a row view of a merged qkv + z projection and the batched pending-input gathers. The PR's
  remaining part (a beta-sigmoid fold with a second reader) never fires -- the release dropped it for that reason,
  and so does this series -- so the former 0016 is gone and 0017-0025 are now 0016-0024. r438 restored the conv-state
  rollback windows, so 0014 keeps only the replay guard and the shared slot order. 0010 leaves IQ3_XXS to the
  release's two-row rule (the same rows).
- Against r435 + 25 (production): multi-turn text of four models identical; Inkling-2-Mini and production-model KLD
  0 (PPL 2.548529); Inkling `-sm tensor` checks PASS; production configuration greedy, 512-token set and 4K prompt
  texts identical, prefill 31.5K 4,310 t/s; Qwen4-35B-A3B `llama-cli` (with and without MTP) and server texts
  identical, server decode 237.6 t/s on the 512-token set; 0 GPU faults.
- Not yet stress-tested (the overnight run comes next).

### r435 + 25 (2026-12-06)

- r435 + 18 plus 0019-0025 (Qwen4 decode and verify folds). Each is bit-identical: greedy Qwen4-35B-A3B texts (Q4_K_M,
  UD-Q4_K_XL, with and without the MTP head) equal with the fold on and off; production-model hashes unchanged.
- Nightly: the 7-model comparison against the stock release, the production configuration on one GPU, `-sm layer` and
  `-sm tensor` suites, Inkling-2-Mini, and a 4-session stress run with the 259.6k needle (6,358 every round): 0 faults.
- The deploy compose now sets `MOE_EXPERT_CACHE_PERIOD=128` (default 32). The expert cache halves its counts every
  period of routed ids; 32 was sized for one-token decode, but an MTP verify call routes ~40 ids, so admissions
  starved and the hit rate fell through a reply (96.3 -> 92.1 %). With 128: decode on the 512-token set +5.2 %, after a
  4.3K prompt +3.3 %, two concurrent chats +1.1 %; prefill unchanged; output unchanged (the period changes residency,
  not arithmetic). 256 is slower (fill cost).

### r435 + 18 (2026-12-05)

- Rebased from r430 onto r435 (same upstream `81a22ceb7`). r432 took two parts of 0015 (issue #433: the combine + mix
  over merged weight views and the rank-256 Q8_0 rows path), so 0015 keeps only the fused BF16 mixer. r435's RDNA3_0
  two-row rule overlaps the rows table in 0010 (see its row). 0004 adds the layer-split pipeline staging fix.
- Against r430 + 18 / r434 + 18: multi-turn text of four models, every production-configuration and Qwen4 server and
  `llama-cli` text identical; Inkling-2-Mini and production-model KLD 0; 0 GPU faults. Production configuration:
  decode 143-147 t/s on the 512-token set, prefill 31.5K ~4,300 t/s. `-sm layer` with host experts and pipeline
  staging no longer aborts.
- Offered to the release: rdna-boosts PR #436 (the GDN replay decode part of 0016), #437 (the Qwen4 decode parts of
  0015 and 0017) and #438 (the layer-split staging fix in 0004).

### r430 + 25 (2026-12-05)

- Rebased from r420 onto r430 (same upstream `81a22ceb7`). The release took our PR #402 at r428 (three gemma4 decode
  fusions; 0008 keeps only its GLU -> Q8_1 part) and our PR #429 at r430 (Inkling 2 decode: the preloading depth mix,
  the in-place loop-controller message and FILL + PAD; the gfx1100 wave-stall pad and Q8_0 two-row rule), so those
  parts are dropped from 0008, 0010 and 0012. New since r420 + 15: the work now in 0015 (beyond the r420 hc
  mixer), 0016-0018. 0002's PLE page-hint part is gone: it was dead code since the r424 rebase kept the release's
  advise-once.
- 0018 changes output: a prompt is split differently around its checkpoint, so short-prompt and multi-turn texts
  differ from r420 + 15 (as with `--ctx-checkpoints 0`). With `LLAMA_CKPT_SHORT_TAIL=0 LLAMA_CKPT_KEEP_TAIL=0` the
  7-model comparison with the release is PASS (12 pairs, 0 mismatches) and Inkling-2-Mini passes its reference texts.
  0015-0017 are bit-identical. Production-model KLD (llama-perplexity, which the server changes do not touch) 0
  against the pre-rebase stack.
- With the defaults: multi-turn text of four models and every production-configuration and Qwen4 server text the
  same as the pre-rebase stack (r427 + 25); 0 GPU faults. A restored checkpoint continues with logits within the
  rounding spread of other batch splits; prefix reuse after a restore unchanged.
- Overnight stress (the production configuration with the 259.6K-token needle every round, 48 rounds): the same
  greedy text every round, the needle answered correctly every round, 0 GPU faults. Production configuration:
  prefill 31.5K ~4,300-4,370 t/s, 159K ~4,095-4,105 t/s.

### r420 + 15 (2026-12-04)

- Rebased from r411 onto r420 (same upstream `81a22ceb7`). The release took our PR #417 at r415 (FP8 GEMMs at BF16,
  the NVFP4 MMVQ scale fold, Inkling 2's K/V rows written by the K clip), so r411's 0013, 0016 and 0017 are dropped;
  r411's 0015 (single-query depth mix) is folded into the Inkling patch (now 0012). r417 replaced the release's GDN
  snapshot engine with upstream's replay, so r411's 0006 (GDN multi-sequence snapshot ubatches) is dropped. New:
  Inkling 2 decode work in 0012, two gfx1100 mmvq changes in 0010, and 0013-0015.
- The 7-model comparison with the release: PASS (0 problems, 0 warnings); 0 GPU faults. Multi-turn text of four
  models the same as r415 + our series; Inkling-2-Mini and the production model KLD 0 against r415 + our series.
  Inkling-2-Mini with DSpark at depth 2 needs 0014: without it, three of its texts differ.
- Production configuration: greedy, the 512-token prompt set and the 4K prompt give the same text as r415 + our
  series; 0 GPU faults. Decode is about 3.5 % slower than r415 + our series (see *Performance*).
- Overnight stress (including the production configuration with the 259.6K-token needle every round): 0 greedy
  mismatches, the needle answered correctly every round, 0 GPU faults. Production configuration: prefill 31.5K
  ~4,240-4,280 t/s, 159K ~4,040-4,050 t/s.

### r411 + 17 (2026-12-03)

- Rebased from r400 onto r411 (same upstream `81a22ceb7`). r403 + 14 was not published: the 51 patches of r400 + 51
  were folded by area into 14 (same tree); r403 fixed two problems in the release that r400 + 51 had patched (the GDN
  direct conv overlap, issue #407; the NVFP4 scale in the dense SWIGLU -> MMQ fold), so those two patches are gone. 0007 drops its MXFP4
  part and 0009 its PR #396 part (both in the release since r411); 0009's per-expert down scale arm is removed (dead on
  this base). New: 0015-0017 (Inkling 2 decode, and the NVFP4 MMVQ scale fold).
- The 7-model comparison with the release: PASS (0 problems); its Inkling-2-Mini `-sm tensor` section did not run
  (the release refuses `-sm tensor` for Inkling 2 since r400); 0 GPU faults. Inkling-2-Mini on one R9700: the same output as r403 + 17
  (KLD 0).
- Production configuration: greedy, the 512-token prompt set and the 4K prompt give the same text as r400 + 51;
  0 GPU faults.
- Overnight stress (four 30-minute sessions, including the production configuration with the 259.6K-token needle
  every round): 0 greedy mismatches, the needle answered correctly every round, 0 GPU faults. Production
  configuration: prefill 31.5K ~4,280-4,320 t/s, 159K ~4,070-4,080 t/s.

### r400 + 51 (2026-12-02)

- Rebased onto r400 (upstream `81a22ceb7`). Upstream now has Inkling 2, so our own Inkling patch and its RDNA4
  NVFP4 MMB prefill are dropped; the other 43 carry over in the same order, and 0043 now
  applies the per-expert NVFP4 weight scale. New: 0044 (GDN direct conv overlap guard, rdna-boosts issue #407),
  0045-0046 (Qwen3.8-27B-NVFP4-QAD: FP8 GEMMs at BF16, the NVFP4 scale in the dense SWIGLU -> MMQ fold), 0047-0051
  (Inkling 2 on RDNA3_0).
- gemma4: the release's MoE down + weighted-reduction fold is not bit-identical to the unfused chain and forms per
  layer by an address test (rdna-boosts issue #408), so the r400 Q / K rotate order moved gemma output under 0031's
  skip-plain pair; that pair is now opt-in (`GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=1`, gemma decode -4.7 % without it).
- The 7-model comparison with the release (Qwen3.8-27B-NVFP4-QAD in place of the NVFP4 GGUF the release no longer
  loads): PASS (0 problems, 0 warnings); 0 GPU faults. Inkling-2-Mini on the R9700: the same output as the release
  with `GGML_CUDA_MMB_NVFP4=0`.
- Production configuration: greedy, the 512-token prompt set and the 4K prompt give the same text as the previous
  series; 0 GPU faults.
- Overnight stress (four 30-minute sessions, including the production configuration with the 259.6K-token needle
  every round): 0 greedy mismatches, the needle answered correctly every round, 0 GPU faults. Production
  configuration: prefill 31.5K ~4,250-4,300 t/s, 159K ~4,045-4,060 t/s.

For earlier releases, see this file's history or the `ours-rNNN` branches.
