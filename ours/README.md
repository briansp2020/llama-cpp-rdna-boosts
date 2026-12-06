# ours: our production stack on top of the current rdna-boosts release (r435)

This branch holds the patch series we run on top of the latest rdna-boosts release: 2x Radeon AI PRO R9700,
ROCm 10.2, Qwen3.8-Flash-Next UD-IQ4_XS with `-sm tensor` and `--host-experts mmap`. It is regenerated for each
release, and patches the release has taken are dropped. It is not a PR. Everything else on this branch is the
release as published; only `ours/` is added.

**Base:** `v18-81a22ceb7-r435` (upstream llama.cpp `81a22ceb7` + this repo's release).

```
git checkout 81a22ceb7
bash <path-to-this-repo>/scripts/apply-all.sh .     # the r435 release, branch rdna-boosts
git am <path-to-this-repo>/ours/*.patch              # 25 patches (0001-0025)
```

Result: tree `4c7c495203c7`.

Also in `ours/`: `bench/llbench.py` (the benchmark below), `deploy/docker-compose.yaml` (our production
compose file, local paths replaced by `./models`) and `tools/mkhead.py` (one step of the draft-head recipe).

## Performance (r403 + 14, 2026-12-02)

Measured on r403 + 14 and not re-measured since. r417 moved the release's GDN rollback to upstream's replay, which
cost about 3.5 % decode in the production configuration (r420 + 15); 0016 makes the replay graph's decode fusions
match again (decode after a 4K prompt 152.4 -> 155.2 t/s, 31.5K prefill +1.3 %). 0018 changes how the server
splits a prompt around its recurrent-state checkpoint, so the text differs from these runs (see
*Validation*).

One 2x R9700 box in the production configuration (see *Reproducing it*): 256K context, 4 slots, MTP speculative
decoding (draft n-max 3), greedy requests.

**Coding-agent depth curve** (`bench/llbench.py`, our replica of the local-llm-benchmarks.dev protocol
"deterministic-prime-extend-completions-v1"). At each depth D the first D tokens of a source-code corpus are put in
the slot's cache (untimed); the request then sends those D tokens plus a fresh 2048-token section and generates 256
tokens at temperature 0 with `ignore_eos`. PP = the 2048 uncached tokens over the time to the first token; TG =
generated tokens over decode time. Mean of 2 runs after 1 warm-up, one slot, one request at a time.

| depth | PP (t/s) | TTFT (s) | TG (t/s) |
|---|---|---|---|
| 0 | 3049 | 0.67 | 130 |
| 8K | 2961 | 0.69 | 130 |
| 16K | 2933 | 0.70 | 140 |
| 24K | 2888 | 0.71 | 151 |
| 32K | 2833 | 0.72 | 146 |
| 40K | 2792 | 0.73 | 145 |
| 48K | 2745 | 0.75 | 152 |
| 56K | 2736 | 0.75 | 151 |
| 64K | 2703 | 0.76 | 151 |
| 128K | 2486 | 0.82 | 137 |
| 192K | 2301 | 0.89 | 128 |
| 240K | 2178 | 0.94 | 125 |

TG is MTP-assisted and moves with draft acceptance (61-94 % of drafted tokens accepted per depth here) more than with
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

- **0001** is everything outside `moe-expert-cache.cu` that predates the r383 cleanup; **0007** is our
  `--host-experts mmap` expert-cache tier. The release's `moe-expert-cache.cu` stays as released: our code lives in
  `moe-expert-tier.inc` and `moe-expert-tier-state.inc` and runs only for sparse (mmap) tables.
- **0002-0018** each cover one area; a patch lists its changes in the order they were added.
- A fix to one of our patches goes into that patch, not into a new one.
- Every behaviour change has an environment switch. The table gives the value that turns it off (or the opt-in).
  Changes marked bit-identical give the same output on or off.

## Patches

| | what | switch (off) |
|---|---|---|
| 0001 | **everything outside `moe-expert-cache.cu` (scheduler, server, MoE / GDN / shared-expert fusions, dedup, slab allocator, the KV lending hooks, the checkpoint pool, the RDNA2 rows-abreast K loop)**<br>Our strided-upload fallback uses the release's host stream (`ggml_cuda_host_stream()`) | per feature; `GGML_CUDA_MOE_ROWS_ABREAST=0` |
| 0002 | **qwen4exp: the qsa3 packs**<br>qwen4exp qsa3: the packs read the Q8_0 cache views directly (one-copy Q8_0 -> F16 packs as the fallback); the gate copy runs before attention on prefill-sized graphs | `LLAMA_QSA3_PACK_Q8=0`, `LLAMA_QSA3_DIRECT_F16=0`, `LLAMA_GATE_EARLY=0` |
| 0003 | **decode fusions and mmvq on the Qwen / hyperconnection graph**<br>- the dual-output mmvq fusion skips weights that live in a compute buffer<br>- decode MoE gate+up+GLU fusion also when the GLU output overlaps only the unfilled weight copy<br>- the Q8_1 copy of a layer's input is carried across the routed-MoE graph split, so the routed experts do not quantize it again; bit-identical<br>- mmvq: the dense gate/up + GLU fusion at the verify width (2-8 tokens, RDNA4), the launch also publishing the down projection's Q8_1 input; the shared expert's 3 launches per layer become 1; bit-identical<br>- mmvq-moe (RDNA4): rows per block 8 (8-10 K-blocks) or 4 (11-15) where 2-row blocks leave the last pass partly idle; the Q5_0 MoE down at K 320 goes 48 -> 34 us at 4 tokens; output changes at rounding level (KLD ~0)<br>- hyperconn: hc_combine_norm also writes the Q8_1 MMQ activation of its dense consumer, so that matmul skips its own quantize (prefill, 64+ tokens); 31.5k prefill +1.9 %, 259.6k needle +1.4 %; bit-identical | `GGML_CUDA_FUSION_CHECK_LEAVES=0`; `GGML_MOE_FUSE_COPY_ALIAS=0`; `GGML_CUDA_Q8_1_CARRY=0`; `GGML_CUDA_DENSE_GLU_VERIFY=0`; `GGML_CUDA_MOE_RPB_K=0`; `GGML_CUDA_HC_CN_MMQ_Q8=0` |
| 0004 | **scheduler and meta device: overlap under `-sm tensor` and layer pipelining**<br>- layer split with pipeline parallelism overlaps the devices on ROCm: prompt ubatches rebuild their graph, and host inputs go through a pinned per-(backend, copy) ring uploaded on the split's stream; opt-in `LLAMA_KV_N_PAD_PREFILL_POW2=1`<br>- multi-device: `alloc_splits` does not drain before re-pointing a graph when no buffer grows; with `-sm tensor` it drains right after the re-point instead (2K-8K prefill +7-9 %, 34K without its slow mode, decode unchanged), with `-sm layer` not at all (the devices overlap ubatches)<br>- `-sm tensor`: graph inputs in pinned memory (the meta device's first child host buffer type), uploaded asynchronously per device; host compute buffers kept across the drop<br>- meta: the split-input copy of a split host weight is sized at the largest device slice, not the whole tensor<br>- `-sm tensor` ubatch overlap: asynchronous graph-input views, asynchronous CPU-split output upload, deferred input wait<br>- meta (tensor split): cheaper split-state misses -- lean source states, states derived between the allocation and compute lookups, and a walk pruned per buffer; agent-turn prompt time -10 %, outputs identical<br>- layer split, pipeline staging: a stage buffer's free event is recorded on the consumer's own backend and a fill waits on its own backend's event. After a refused fill on one GPU the release recorded the other GPU's event ("invalid resource handle" at the first long prompt, `-sm layer` with host experts); `-sm tensor` never pipelines. Offered as rdna-boosts PR #438 | `LLAMA_PP_PREFILL_NO_REUSE=0`, `GGML_SCHED_INPUT_STAGE=0`; `GGML_SCHED_DEFER_ALLOC_SYNC=0` (upstream drain), `=1` (no drain), `=2` (drain after the re-point); `LLAMA_META_HOST_BUFT=0`, `GGML_SCHED_ASYNC_USER_INPUT=0`, `GGML_GALLOC_DROP_HOST=1`; `GGML_META_SLICE_ALLOC=0`; `GGML_SCHED_ASYNC_INPUT_VIEWS=0`, `GGML_SCHED_ASYNC_CPU_OUT=0`, `LLAMA_DEFER_INPUT_WAIT=0`; `GGML_META_SS_LEAN=0`, `GGML_META_SS_DERIVE=0`, `GGML_META_SS_PRUNE_XBUF=0` |
| 0005 | **server / llama: checkpoint and state copies**<br>- server: when the last prompt chunk is the checkpoint tail and has the verify width (draft n_max + 1), all its rows are outputs, so the first verify reuses the tail's graph (agent-style 2K extensions -3.4 % time)<br>- llama-batch: ubatch data blocks that no ubatch references any more are reused instead of freshly allocated (capped at 256 MiB, `LLAMA_UBATCH_REUSE_MIB`), so the MTP draft no longer zero-fills and page-faults ~100 MiB of state rows after every long prompt; server-thread page faults -92 %, 4.2k-token request -20..27 ms; output unchanged<br>- checkpoint and state copies: a checkpoint's state copy is queued before the next batch and finished after it, so the host-side copy overlaps GPU work (agent turns -11..-12 ms); a state copy larger than the pinned stage (`LLAMA_STATE_ASYNC_MAX_MIB`, 256) runs the batched copy in rounds of the stage size instead of tensor by tensor through pageable memory (350 MiB prompt-cache save 52-68 -> 20-37 ms, its load -26..-32 ms); a fresh large prompt-cache buffer (64 MiB or more) gets n/16 of extra capacity, so the next saves of a growing conversation reuse it (120-130K-token agent-turn saves 0.33-0.37 s -> 0.12-0.13 s). Same bytes | `LLAMA_CKPT_TAIL_OUTPUTS=0`; `LLAMA_UBATCH_REUSE=0`; `LLAMA_CKPT_ASYNC=0`, `LLAMA_STATE_ASYNC_ROUNDS=0`, `LLAMA_SERVER_CACHE_SLACK=0` |
| 0006 | **MMB on RDNA4: NVFP4**<br>mmb: NVFP4 weights take MMB instead of MMQ on RDNA4, dense and routed (the release enables the routed path only with `GGML_CUDA_MMB_ROUTED=1`). Qwen3.8-27B NVFP4 prefill +30-37 %, Inkling-2-Mini +17-37 % (llama-bench pp512/pp2048), decode unchanged; output differs at rounding level (KLD 0.0005 / 0.0020). Other GPUs and other weight types are unchanged. Its MXFP4 register-table dequant (rdna-boosts PR #395) is in the release since r411 | `GGML_CUDA_MMB_NVFP4=0` |
| 0007 | **our `--host-experts mmap` expert-cache tier**<br>- the mmap expert-cache tier: the code in `moe-expert-tier.inc` / `moe-expert-tier-state.inc` (its namespace-scope env flags are initialised by named functions, not lambdas: clang can give lambdas in different reopened anonymous namespaces of one TU the same symbol, so one flag would read another's variable) and the hooks by which the release's `moe-expert-cache.cu` calls it for sparse tables. Also: the device remap and the tier remap predicate refuse a table whose fill failed; identity (fully resident) tables are served in place above the band (warn-once `MOE_INPLACE_MISS` tripwire); a table counts as pool-backed only when the pool was requested; the release's fused prefill and take-over promise work with tier tables (gate/up lanes with different remaps count as mixed)<br>- moe cache: a device-remap call does not re-batch a sibling already taken over in the same round<br>- moe cache: the release's in-place prefill stands down when a sparse table exists (only reachable with a GTT arena and mixed tables; inert on discrete GPUs)<br>- KV segment: under `GGML_MOE_KV_LEND=1`, the lent KV rows past the context in use are an expert-cache tier below the arena (heat-seeded, then demand-filled from the RAM tier); every device lends its own K/V slices under `-sm tensor`. One take-back per request (the server hints the prompt length; the hint returns to 0 when idle) instead of stepwise takes during long prefills; small prefill ubatches (decode band < n < 512) read non-resident experts from their KV copies; per-source counters in the tier report<br>- the mmap tier's heat map: opened in `--host-experts mmap` mode; the persisted-heat seed of a sparse table fills through the tier code (a pinned staging copy, not a pageable copy from the mapping); the staged fill at sizing takes the hottest experts; the release's arena settle skips layers that hold an mmap-tier table (re-sizing such a layer would free the table and turn the RAM tier off)<br>- moe cache: prefill staging -- the prefill prefetch's staging buffer is released right after its last reader, so the RAM-tier fill for the next layer starts a layer earlier (pre-MoE stalls 570 -> 83 ms per GPU at 26K, prefill 8K +2.4 %, the first cold request +20 %); at prefill widths one layer's routed host-expert tables share one graph split, so the gate and up run in one graph_compute and the MMQ gate/up pair fusion can fire in prefill; an unused successor expert is staged only up to the MMQ tail pad (512 bytes), not whole (8 x ~386-token prompts +5 %). Bit-identical | per feature; `MOE_EXPERT_PREFILL_IN_PLACE=0`, `GGML_MOE_POOL_TABLE_REQ=0`; `GGML_MOE_DEVREMAP_REBATCH=1`; opt-in `GGML_MOE_KV_SEG=1`; `GGML_MOE_KV_SEG_TAKE1=0`, `GGML_MOE_KV_SEG_PF=0`; `LLAMA_MMAP_HEAT_OPEN=0`, `GGML_MOE_STAGE_HEAT_RANK=0`, `GGML_MOE_SETTLE_SPARSE=1` (release behaviour); `GGML_MOE_PF_EARLY=0`, `GGML_SCHED_MOE_LAYER_SPLIT_PF=0`, `GGML_MOE_PF_TRIM_SUCC=0` |
| 0008 | **one-token GLU -> Q8_1 (gemma4 decode)**<br>The three gemma4 decode fusions of rdna-boosts PR #402 (attention-tail norm hub, V path, next-layer input norm) are in the release since r428<br>- cuda: one-token GLU -> Q8_1 with the exact bytes of quantize_q8_1: the expert down input on RDNA3_0, the dense gate/up + GLU (gemma4's shared MLP) down input on RDNA3_0 and RDNA4, and gemma4's merged expert gate_up weight through the fused MoE gate/up + GLU kernel (two row views of the same weight); bit-identical. With the release's #396 fusions: gemma-4-26B-A4B decode +12 % on a 7900 XTX, +9.9 % on an R9700 | `GGML_CUDA_GLU_Q8_1_MOE_RDNA3=0`, `GGML_CUDA_DENSE_GLU_Q8_1TOK=0`, `GGML_CUDA_MOE_MERGED_GLU=0` |
| 0009 | **CUDA runtime: graphs, row reads, graph chunks**<br>- CUDA graph eviction counts active time only (idle gaps capped at 1 s); the looked-up graph is never evicted<br>- cuda: queued (async) row-block reads without one copy per row. The device that allocated the pinned destination copies 2-D; another device gathers the rows on the device, copies each 16 MiB chunk once and scatters it from a stream callback. Since r364 these reads were one copy per row, which under `-sm tensor` made a ~2 GB agent prompt-cache save take 17-20 s; now 0.17-0.38 s<br>- cuda: CUDA graph chunks of 1024 nodes on RDNA3_0 (gfx1100 gemma-4-26B-A4B decode tg128 +0.3 %, Qwen3-30B-A3B +1.2 %); other archs keep 512. Found with AMD Hyperloom KernelForge<br>Its RDNA4-only grid stall pad (rdna-boosts PR #397) is in the release since r413 | `GGML_CUDA_ROWS_ASYNC_GATHER=0`; `GGML_CUDA_GRAPH_CHUNK_SIZE=512` |
| 0010 | **mmvq on RDNA3 / RDNA4**<br>- cuda: on gfx1100, dense mmvq at 2-8 columns uses several rows per block for MXFP4, Q3_K, IQ3_S, IQ3_XXS, IQ2_XXS / XS / S and Q2_K too (each row keeps its thread mapping, K order and reduction). Idea from achyudh/llama.cpp 31e75fe27f; bit-identical<br>- cuda: on RDNA3_0 the 1-token dense Q8_0 gate/up + GLU and the down projection run in one launch (the down blocks wait for each 32-row group of the GLU Q8_1 they read); gemma-4-26B-A4B tg128 +0.6 % on gfx1100; bit-identical. Found with AMD Hyperloom KernelForge<br>- mmvq: RDNA4 dense Q6_K at verify widths (2-8 tokens) issues the next K step's weight loads before this step's dot products and runs two rows per block; bit-identical. Found with AMD Hyperloom KernelForge<br>The gfx1100 wave-stall pad and the RDNA3_0 Q8_0 two-row rule (rdna-boosts PR #429) are in the release since r430; here the two-row rule also stays off for the one-launch dense MLP above, next to the release's dense GLU gate/up exclusion<br>- r435 (issue #432) added the release's own RDNA3_0 two-row rule for IQ3_S / IQ3_XXS / IQ2_S; the rows table here is checked first for one-warp launches and keeps its row counts, the release's rule serves the rest (both exact) | (none; gfx1100 rows table); `GGML_CUDA_GLU_DOWN_1TOK=0` |
| 0011 | **MMQ prefill on RDNA3 / RDNA4**<br>- mmq: the RDNA4 routed compact kernel takes Q5_0 expert tables with the IQ4_NL bands, so prefill reads experts in place instead of gathering the whole table per layer, and skips work that is never written: warps whose rows are all past the tile's live rows, WMMA column groups with no live column (a copy of the loop per live count) and a second K half entirely past the row length (routed MMQ -27 % per launch, prefill +2-3.5 %); bit-identical<br>- mmq: on AMD WMMA (RDNA3 / RDNA4) the int32 accumulator starts at the bits of 1.5 * 2^23 and is read back as a float minus that bias, exact for these sums, replacing v_cvt_f32_i32 (which has no dual-issue form). From achyudh/llama.cpp 74404fd087; MoE prefill +1-2 %, bit-identical<br>- mmq: RDNA4 routed MoE MMQ -- gate/up tile loaders pipelined (raw fetch one K step ahead, half-K x tile, y tile prefetched, 128-bit write-back), down at I = 64 with split J and a one-shot K tail. Found with AMD Hyperloom KernelForge (bit-exact campaigns on the Flash-Next per-GPU shapes), merged by hand and reviewed. Prefill +3.6 % (63K), +2.4 % (4K), decode unchanged; bit-identical<br>- mmq: RDNA4 dense Q6_K -- the x tile one K half at a time, the next K step's raw words prefetched into registers, scales stored as float(sc) * d, a Q6_K tile config with 3 blocks per WGP. Production prefill +2.6 % at 63K, +1.6 % at 4K, decode unchanged; bit-identical. Found with AMD Hyperloom KernelForge<br>- mmq: RDNA4 Q8_0 -- the next K step's x words and y half held in registers across the WMMA work, one K half of the x tile in LDS, dense J=64 / J=112 tiles (with the Q6_K verify-width mmvq in 0010: production prefill +2-2.6 %); bit-identical. Found with AMD Hyperloom KernelForge<br>- mmq: RDNA3_0 routed NVFP4 prefill -- compact tiles (one per expert and 128-column block), the next K tile prefetched into registers, a biased i32 WMMA accumulator, a half-K weight tile with 3 blocks per WGP, the per-expert NVFP4 weight scale in the epilogue; Inkling-2-Mini UD-IQ4_XS pp2048 +20.7 % on a 7900 XTX, tg unchanged; bit-identical. Found with AMD Hyperloom KernelForge | `GGML_MMQ_Q5_0_COMPACT=0`, `GGML_CUDA_MMQ_DEADSKIP=0`; `GGML_CUDA_DISABLE_MMQ_ROUTED=1` (the whole routed compact path) |
| 0012 | **Inkling 2 on RDNA3_0 / RDNA4**<br>- Inkling 2: the short conv fusion reads the conv state in place (the release's graph reads the past from the cell the new state is stored over, so the fusion never formed); the convs with input-dependent taps too, with the tap product and sum as v_mul_f32 / v_add_f32 (HIP clang had contracted them into an FMA, which the unfused ops do not do); -265 launches per Inkling decode token; bit-identical<br>- Inkling 2: on RDNA3_0 and RDNA4 each layer's relative-bias table (a MUL_MAT through MMVF, then the sinks subtraction) runs in one launch (MMVF took ~3 ms per prefill layer, 13.5 % of a 16K prefill); bit-identical<br>- llama: the Inkling 2 relative-position bias index is written in place, from cell positions read once per stream, over up to 8 threads (it was a fresh vector of ~70M entries per ubatch at 2048 tokens and 32K context); the same values; 7900 XTX pp2048 at 16K / 32K +12 % / +11 %<br>- flash attention: on RDNA3_0 and RDNA4 the D = 128 indexed-bias tile runs 64 columns instead of the 8-column HIP cap (upstream #33063), so each K/V tile serves 8x the queries; compiled without register spills (mask, bin index and bias prefetched one step ahead, a packed PV product); Inkling-2-Mini pp2048 at 16K / 32K +31 % / +86 % on a 7900 XTX. R9700 pp2048 at 32K +21 %. Not bit-identical (KLD 0.0020 on gfx1100, 0.0031 on gfx1201, against the 8-column tile); other archs keep the cap<br>- mmvq-moe: on RDNA3_0 a row whose 2-row block leaves the last (row, K-block) pass partly idle takes 4 or 8 rows per block (Inkling NVFP4 gate/up -> 4, down -> 8); Inkling-2-Mini tg128 +4.7 % on a 7900 XTX; bit-identical<br>- RDNA4 NVFP4 MoE prefill on MMB: half-K pipelined tiles with the E2M1 dequant through the FP8 convert, one launch for the big and small routed tiles, a multi-warp ids helper; on the release graph the per-expert weight scale is applied in the MMB epilogue, the merged gate_up GEMM computes SiTU and writes the BF16 input of the down GEMM, and the down GEMM sums the MoE weighted reduction. Inkling-2-Mini pp2048 on an R9700 +15-19 % (+8-10 % at 16-32K); bit-identical. Found with AMD Hyperloom KernelForge, reworked and reviewed by hand<br>- Inkling 2: a depth mix with one query (the SWA layers' attention mix) is its own query column, so the attention inputs reshape it instead of a CONT (about 80 copies per decode token). When the allocator places a fused depth mix over an input it still reads, the fusion writes a scratch copy and moves it over dst; bit-identical<br>- Inkling 2 NVFP4 MoE decode on RDNA3_0: the down launch applies its per-expert weight scale in the MMVQ epilogue, so the MoE down + reduction fold reads the scaled product and the separate scale pass goes (44 launches per decode token); the NVFP4 MoE GEMV loads an item's nibbles, scale and activation at once and decodes UE4M3 without branches; the gate_up launch computes SiTU and writes the down projection's Q8_1 input (42 + 42 launches per decode token); bit-identical<br>- Inkling 2 decode: the adjacent Q / K / V loop controllers of a one-token step in one launch pair, with the graph built in level order so they are adjacent (7900 XTX Inkling-2-Mini decode launches per token 1786 -> 1698); bit-identical. The depth mix with its loads issued up front, the loop controller reading its message in place and the FILL + PAD launch (rdna-boosts PR #429) are in the release since r430 | `GGML_CUDA_INKLING2_CONV_IN_PLACE=0`, `GGML_CUDA_INKLING2_CONV_DYN_IN_PLACE=0`; `GGML_CUDA_INKLING2_REL_TABLE=0`; `GGML_CUDA_FATTN_TILE_BIAS64=0`; `GGML_CUDA_MOE_RPB_PACK=0`; `GGML_CUDA_MMB_SCALE_EPI=0`, `GGML_CUDA_MMB_SITU=0`, `GGML_CUDA_MMB_RED=0`; `GGML_CUDA_INKLING2_MIX_SCRATCH=0` (the fusion declines in that case); `GGML_CUDA_MWR_DOWN_SCALE=0`, `GGML_CUDA_MOE_NVFP4_WALK=0`, `GGML_CUDA_MOE_SITU_EPI=0`; `GGML_CUDA_LOOP_CTRL_BATCH=0`, `LLAMA_INKLING_LEVEL_ORDER=0` |
| 0013 | **Inkling 2 under `-sm tensor` (port of upstream llama.cpp PR #32751)**<br>The open upstream PR's 10 commits (as of 2026-11-28), squashed: Inkling 2 runs under `-sm tensor` with the KV history split and the attention / FFN history mirrored, DSpark drafts included. 2x R9700: KLD 0.0029 against one GPU (IQ4_XS, 2 x 16K), as the PR reports; the one-GPU graph changes are bit-identical here and speed up one-GPU prefill +3-7 %. Local change: the meta buffer's offset scaling takes the immediate source only for a view op; an in-place op such as SET_ROWS scales against its view source as before | (none) |
| 0014 | **graph: conv-state rollback windows for the SSM-form archs**<br>r417 removed the `n_rs_seq > 0` branch of `build_conv_state_store` with the GDN snapshot engine. The delta-net and KDA families keep their conv history through the replay, but the other rollback-capable archs (Inkling 2, LFM2 / LFM3, Nemotron-H) still store through it, so with a drafter their short-conv state was never stored (Inkling 2 with DSpark at depth 2 gave different text). The r415 branch is restored for exactly those archs; a replay context keeps the r417 no-op, and depth 0 is unchanged | `LLAMA_SHARE_SLOT_REV=0` (the slot order per layer) |
| 0015 | **Qwen4-35B-A3B: the fused BF16 hyper-connection mixer at low rank 256**<br>- Qwen4-35B-A3B: the fused BF16 hc mixer at low rank 256: The fused BF16 hyper-connection mixer (`GGML_OP_HC_MIX`) replayed the unfused chain only at low rank 320 (Flash-Next); Qwen4-35B-A3B (n_embd 2048, hc 4, low rank 256) took the 7-op chain for all 80 mixes per token. The up kernels now take the mmvf block of the chain (160 threads for rank 320, 128 for 256) as a template value; gated on n_embd >= 1024 and hc_dim % 512 == 0. 2x R9700 `-sm tensor`, Q4_K_M: decode launches per token 1536 -> 1127, tg128 102.7 -> 114.6 (+11.6 %), at 16K 99.0 -> 109.9; bit-identical (greedy text with and without the MTP drafter, KLD 0 against the chain)<br>- the combine + mix over merged down / inject views and the rank-256 fused up + collapse rows path are in the release since r432 (issue #433) | `LLAMA_HC_MIX_BF16=0` (the chain); (none; the views compute nothing); `GGML_CUDA_HC_ROWS8=0` |
| 0016 | **GDN replay decode**<br>- GDN replay decode: the direct conv and the beta sigmoid fold take the replay graph: r417's replay graph builds the conv window as CONT(TRANSPOSE(GET_ROWS(history))) and keeps a second reader of the beta sigmoid (the pending-row store), so two decode fusions stopped matching. The direct conv also accepts a CONCAT followed by its SSM_CONV (the replay form); the GDN kernel takes a sigmoid whose second reader is the beta store it folds. Per GDN layer per step the SSM_CONV, the q/k norm pair, the transposed concat and the sigmoid launches go. Production: decode after a 4K prompt 152.4 -> 154.0 t/s, 31.5K prefill 4248 -> 4305 t/s; bit-identical<br>- GDN direct conv with x as a row view of a merged qkv + z projection (Qwen4-35B-A3B): Qwen4-35B-A3B merges the GDN qkv and z projections, so the conv input is a row view at offset 0 of a wider GEMV output; the direct conv read the root and declined in every GDN layer (decode, verify and prefill). It now reads the view with its row stride. Qwen4-35B-A3B Q4_K_M, 2x R9700: tg128 +2.7 % on top of 0017; bit-identical<br>- consecutive GET_ROWS on one index tensor in one launch: The replay GDN layer gathers its pending k / v / gate-beta rows with three GET_ROWS on the same ids; up to four consecutive F32 GET_ROWS sharing their index tensor (views only between them, no overlap, no deferred GDN gather) copy their rows in one kernel. Production: decode after a 4K prompt 153.7 -> 155.2 t/s (+0.9 %); bit-identical | `GGML_CUDA_GDN_CONV_REPLAY=0`; `GGML_CUDA_FUSE_GDN_BETA_SIGMOID_KEEP=0`; (none); `GGML_CUDA_FUSE_GET_ROWS_BATCH=0` |
| 0017 | **qwen4exp decode folds**<br>- PLE conv fusion reads its window from the concat; decode too (qwen4exp): The fused PLE depthwise conv never matched on Qwen4-35B-A3B: the conv-state update writes the state buffer before the first tap. The fusion now reads its window from the concat when that is the only hazard, and its minimum ubatch is 1 token (decode too); BF16 conv weights accepted. 7900 XTX Qwen4-35B-A3B: tg128 +0.8-0.9 %; bit-identical<br>- qwen4exp: the shared-expert gate folded into the hc combine + mix: The shared-expert gate (an F32 [K, 1] GEMV, sigmoid, multiply-add) ran as its own launch per layer; when its sum is the block output of the HC_COMBINE that the next HC_MIX fuses, the combine kernels recompute the gate per block with the replaced launch's arithmetic. 39 of 40 layers fold; 7900 XTX Qwen4-35B-A3B tg128 +1.3-1.8 %; bit-identical<br>- qwen4exp: the merged ssm_beta_alpha gate / beta in one launch: qwen4exp merges the GDN beta and alpha projections into one weight, so its chain escaped the separate-weight gate / beta folds. The existing folds now run over the two row halves of the merged weight (Q8_0 and BF16 / F32), each row computed as the plain launch computes it. 30 launches per token fused; 7900 XTX Qwen4-35B-A3B tg128 +0.8-1.1 %, server MTP +4.1 %; bit-identical | `GGML_CUDA_PLE_CONV_FROM_CONCAT=0`; `GGML_CUDA_PLE_CONV_MIN_T=256` (prefill only, as before); `GGML_CUDA_FUSE_HC_SHEXP_GATE=0`; `GGML_CUDA_FUSE_GATE_BETA_MERGED=0` |
| 0018 | **server: the n - 4 checkpoint without a separate pass**<br>- server: short prompt remainders take no separate checkpoint pass: The server runs the last 4 tokens of a prompt as a pass of their own, so it can checkpoint the recurrent state 4 tokens before the end (prefix reuse when a chat template re-renders the tail). That extra pass plus the state copy costs a whole forward pass per request (Qwen4-35B-A3B with MTP on 2x R9700: ~30 ms). When a batch starts with at most 64 prompt tokens left, it is now one pass: the checkpoint taken before the batch serves the restore, and the next turn recomputes at most 64 more tokens. Applies to every checkpointed model. Short prompts: Qwen4-35B-A3B -30 ms, Flash-Next -41..-47 ms per request; their output equals `--ctx-checkpoints 0`<br>- keep-tail: the n - 4 checkpoint without a separate pass (replay memory): For longer prompts on a replay memory (qwen4exp), the prompt's final pass keeps its last 4 tokens pending, the way a short ubatch is kept, so the committed state is the one 4 tokens before the end and the checkpoint is taken right after that pass (a new state flag writes the committed state). The GDN op gets a keep-tail parameter (CUDA commits inside its sequential tail, CPU likewise); the graph reads the kept count from the memory. 2x R9700 with MTP: prompt time -22 ms per request (Qwen4-35B-A3B) and -38..-42 ms (Flash-Next) from 64 words up; decode cost per step unchanged. A restore resumes from the committed state; its continuation logits differ from a state computed in a separate pass only at the rounding level that a different batch split gives. Output changes like any batch-split change | `LLAMA_CKPT_SHORT_TAIL=0`; `LLAMA_CKPT_KEEP_TAIL=0` |
| 0019 | **topk-moe: the fused router + topk launch pads past the gfx1201 grid stall**<br>The router + topk launch is n_experts blocks of 256 threads; at 256 experts that is the gfx1201 dispatch-stall shape, which the unfused router already pads. The fused launch now pads too (the padding block returns before its logit and the counter), and RDNA4 takes the fused launch with 256 experts (it declined above 128 experts) wherever the launch pads. Qwen4-35B-A3B Q4_K_M, 2x R9700 `-sm tensor`: tg128 +0.5-1.0 %; Qwen3.6-35B-A3B +1.0-2.5 % (`-sm tensor` and one GPU); bit-identical | `GGML_CUDA_ROUTER_TOPK=0` (`=2`: on regardless of the RDNA4 gate) |
| 0020 | **qwen4exp decode: the GDN conv and the merged ssm_beta_alpha gate / beta rows in one launch**<br>On a decode step the direct conv (with its q / k norm fold) and the merged BF16 gate / beta launch are back to back and independent; one kernel now runs both (block ranges for each, the same arithmetic as each launch). One launch less per GDN layer (30 per token on Qwen4-35B-A3B); 7900 XTX tg128 +2.1 %; bit-identical. Q8_0 gate / beta weights keep the mmvq path | `GGML_CUDA_FUSE_GDN_CONV_GATE_BETA=0` |
| 0021 | **qwen4exp decode: the GDN output gated norm produced by the GDN launch**<br>The GDN kernel's CTAs of one head publish their columns, and the last to arrive computes that head's RMS norm, ssm_norm product and SIGMOID(z) gate and writes the ssm_out matmul's Q8_1 input, in the norm kernel's arithmetic (including its select-then-reduce form, which keeps the FMA contraction and so the bits). One launch less per GDN layer; 7900 XTX tg128 +0.9 %; bit-identical | `GGML_CUDA_FUSE_GDN_NG=0` |
| 0022 | **qwen4exp verify: the GDN norm + gate -> Q8_1 kernel at the MTP verify width**<br>At a verify width (2-16 tokens) the gated norm ran as four launches because its gate operand z is a strided view of the merged qkvz projection; the one-launch kernel now takes z's token stride. Three launches less per GDN layer and verify step (90 per step on Qwen4-35B-A3B); 2x R9700 server with the MTP head +2.3-2.8 %; bit-identical | `GGML_CUDA_GDN_NORM_GATE_ZSTRIDE=0` |
| 0023 | **concat_non_cont: a row split over several blocks when there are few rows**<br>The rs_replay conv tail at the verify width is a concat into 6 rows of 8192, one block per row (~7.4 us per GDN layer on gfx1100); under 256 rows each row now goes to up to 256 / rows blocks (1.9 us). A copy, so bit-identical | `GGML_CUDA_CONCAT_SPLIT=0` |
| 0024 | **rs_replay GDN conv: the window read in place**<br>The replay graph builds the conv state as a transposing copy per GDN layer and step; the direct conv now reads that window as its transpose and runs at the copy's node, so the copy, the concat, the SSM_CONV and the SILU launch nothing; bit-identical | `GGML_CUDA_GDN_CONV_REPLAY_WIN=0` |
| 0025 | **rs_replay GDN conv: the tail store written by the window-form conv**<br>The committed conv tail was a concat plus a copy into the cache row per GDN layer and step; the window-form conv launch now writes those columns straight into the cache row, after the same graph and pointer checks at both nodes (a store that was never written aborts). Pure copies, bit-identical | `GGML_CUDA_GDN_CONV_REPLAY_TAIL=0` |

## Settings that matter for this series

- `-cram 10240`: 10 GiB of RAM for the prompt cache, so two long-context agents can take turns on the
  GPU and swap their contexts through RAM instead of re-reading their prompts.
- `LLAMA_SERVER_CACHE_HUGEPAGE=0`: 4 KiB pages for the prompt-cache save buffers. With transparent huge pages in
  `madvise` defrag mode and the page cache filling RAM (the mmapped host experts), huge pages made 120-130K-token
  saves stall 2-11 s in direct compaction on our 59 GB host; with 4 KiB pages they take 0.33-0.37 s (0.12-0.13 s
  when 0005 lets them reuse a buffer).
- `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`: the release's lazy idle slots cost 4-6 % decode here; with them off, the release's idle clear-first (since r380) keeps long agents taking turns from re-processing their prompts.
- `LLAMA_SERVER_KV_ADMIT_RESERVE=16384`: the reply reserve per request of the release's KV admission (its default is
  n_ctx / slots = 64K at 256K and 4 slots), so two long prompts still fit side by side.
- `LLAMA_TP_FFN_EVEN=1`: the release's opt-in even FFN / shared-expert split.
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

Qwen4 support is the release's (block 0301, upstream llama.cpp PR #33626). 0015-0017 and 0020-0025 are Qwen4 decode work
(0019 helps it too), 0018 its checkpoint cost. `Qwen4-35B-A3B-Q4_K_M.gguf` (BF16 hc), 2x R9700 `-sm tensor`:
tg128 124.6 (102.7 with the r420 release alone; `llama-bench -ub 2048`), 119.3 at 16K. Server with the MTP head (draft
n-max 3): decode 228 t/s on the 512-token prompt set, prompt 5,380 t/s on 4K prompts, 6,200 t/s at 31.5K.

## Validation (r435 + 25, 2026-12-06)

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

- Rebased from r383 onto r400 (upstream `81a22ceb7`). Upstream now has Inkling 2, so our Inkling patch (r383 0027)
  and its RDNA4 NVFP4 MMB prefill (r383 0044) are dropped; the other 43 carry over in the same order, and 0043 now
  applies the per-expert NVFP4 weight scale. New: 0044 (GDN direct conv overlap guard, rdna-boosts issue #407),
  0045-0046 (Qwen3.8-27B-NVFP4-QAD: FP8 GEMMs at BF16, the NVFP4 scale in the dense SWIGLU -> MMQ fold), 0047-0051
  (Inkling 2 on RDNA3_0).
- gemma4: the release's MoE down + weighted-reduction fold is not bit-identical to the unfused chain and forms per
  layer by an address test (rdna-boosts issue #408), so the r400 Q / K rotate order moved gemma output under 0031's
  skip-plain pair; that pair is now opt-in (`GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=1`, gemma decode -4.7 % without it).
- The 7-model comparison with the release (Qwen3.8-27B-NVFP4-QAD in place of the NVFP4 GGUF the release no longer
  loads): PASS (0 problems, 0 warnings); 0 GPU faults. Inkling-2-Mini on the R9700: the same output as the release
  with `GGML_CUDA_MMB_NVFP4=0`.
- Production configuration: greedy, the 512-token prompt set and the 4K prompt give the same text as r383 + 45;
  0 GPU faults.
- Overnight stress (four 30-minute sessions, including the production configuration with the 259.6K-token needle
  every round): 0 greedy mismatches, the needle answered correctly every round, 0 GPU faults. Production
  configuration: prefill 31.5K ~4,250-4,300 t/s, 159K ~4,045-4,060 t/s.

### r383 + 45 (2026-12-01)

- Cleanup on r382 first, same tree: each feature that had grown over several patches is now one patch (56 -> 38),
  test-only verify switches removed, commit messages without local notes. Then rebased onto r383, which moves the
  release's code into new files (functionally identical to r382); our conflicts were all moved code, nothing
  dropped. New: 0039-0040 (two RDNA3_0 decode changes), 0041-0043 (RDNA4 Q6_K / Q8_0 GEMMs), 0044 (Inkling NVFP4
  MoE prefill on MMB), 0045 (RDNA3_0 routed NVFP4 MMQ). 0039-0045 were found with AMD Hyperloom KernelForge and
  reworked and reviewed by hand.
- The 7-model comparison with the release: PASS (0 problems, 0 warnings); Inkling-2-Mini the same output as before
  (with and without DSpark), prefill +4-6 % up to 32K; 0 GPU faults.
- Production configuration: greedy, the 512-token prompt set and the 4K prompt give the same text as r382 + 56;
  0 GPU faults.
- Overnight stress (four 30-minute sessions, including the production configuration with the 259.6K-token needle
  every round): 0 greedy mismatches, the needle answered correctly every round, 0 GPU faults. Production
  configuration: prefill 31.5K ~4,230-4,360 t/s, 159K ~4,020-4,110 t/s.

### r382 + 56 (2026-11-30)

- Rebased from r381 onto r382 ; all 45 patches carry over in the same order. New:
  0046-0047 (prefill split / staging), 0048-0053 (gemma4 one-token fusions, measured on RDNA3 and RDNA4), 0054-0055
  (two achyudh/llama.cpp ideas), 0056 (routed MoE MMQ from Hyperloom KernelForge).
- The 7-model comparison with the release: PASS (0 problems, 0 warnings); Inkling-2-Mini the same as before;
  0 GPU faults.
- Production configuration: greedy, the 512-token prompt set and the 4K prompt give the same text as r381 + 45
  (0046-0056 are bit-identical on this model); 0 GPU faults.
- Overnight stress (four 30-minute sessions, including the production configuration with the 259.6K-token needle
  every round): 0 greedy mismatches, the needle answered correctly every round, 0 GPU faults. Production
  configuration: prefill 31.5K ~4,030-4,130 t/s, 159K ~3,890-3,930 t/s.

### r381 + 45 (2026-11-29)

- Rebased from r375 onto r381. The release took two of our patches: the KV full stop (our 0036, PR #372, r377) and
  the idle clear-first (our 0029, PR #380, r380); both are dropped, and the rest are renumbered. Also in the
  release: r376 (PR #362, the padded GQA-6 tile fold), r378 (PR #386, the dense Q6_K VDR-4 dot product), r379
  (the per-device state stage) and r381 (issues #388 / #389). 0037 (Inkling) follows r376's GQA-6 fold kernel
  signature. New: 0039-0045 (dead-work skip, earlier prefetch release, and five RDNA3-measured commits that are
  open as PRs #395-#397).
- The 7-model comparison with the release: PASS (0 problems, 0 warnings); Inkling-2-Mini the same as before;
  0 GPU faults.
- Production configuration: greedy and the 512-token prompt set give the same text as r375 + 40 (0039-0045 are
  bit-identical); 0 GPU faults.
- Overnight stress (four 30-minute sessions, 65 rounds, including the production configuration with the
  259.6K-token needle every round): 0 greedy mismatches, the needle answered correctly every round, 0 GPU faults.
  Production configuration: prefill 31.5K ~3,900 t/s, 159K ~3,700 t/s.

### r375 + 40 (2026-11-28)

- Rebased from r373 onto r375 (r374: issue #382, ctests and three small defects; r375: issue #368, the measured
  stage-or-gather choice and three switches fixed). All 40 patches applied unchanged. The release's staging still
  does not engage in the production configuration (one refusal, as before).
- The 7-model comparison with the release: PASS (0 problems, 0 warnings), with the NVFP4 model matching the release
  when `GGML_CUDA_MMB_NVFP4=0`; Inkling-2-Mini the same as before; 0 GPU faults.
- Production configuration: greedy and the 512-token prompt set give the same text as r373 + 40; prefill 34K
  3,667 t/s and 8K 3,600 t/s; two long agents taking turns 30.0 s for 3 rounds; 0 GPU faults.
- The overnight stress run below was on r373 + 40; r375 was not stress-tested separately.

### r373 + 40 (2026-11-28)

- Rebased from r369 onto r373. r373 takes our former 0038 (the max-min prompt share divides the pass's budget, PR
  #376), so it is dropped and 0039-0041 are now 0038-0040. The other patches applied unchanged. r371 (the shared
  expert's fused epilogue rounds like the unfused chain, issue #377) and r372 (on RDNA4 the FA kernel keeps the stock
  GQA blocking under `-sm tensor` when the group divides, issue #381) are in the release.
- The 7-model comparison with the release differs only on the NVFP4 model (Qwen3.8-27B-NVFP4, with and without MTP),
  which is 0040 (NVFP4 on MMB); with `GGML_CUDA_MMB_NVFP4=0` it now matches the release in the same run. 0 GPU faults.
- Inkling-2-Mini (`-sm tensor`, with and without DSpark): the same output as r369 + 41 and the same speed (within 5 %),
  0 GPU faults.
- Production configuration (Flash-Next): greedy gives the same text as r369 + 41. The 512-token prompt set gives
  different text, which is r372: with `GGML_CUDA_FA_RDNA4_GQA_STOCK=0` it is the same as r369 + 41. Full-logit KLD of
  r372's rule against `=0` on the production model and configuration (wikitext-2, 3 x 8192, `-ub 4096`): mean KLD
  0.000000, same top token 100.000 %, PPL 2.548529 both. Prefill 34K 3,657 t/s and 8K 3,596 t/s (r369 + 41: 3,672 /
  3,566); two long agents taking turns: 30.0 s for 3 rounds (r369 + 41: 30.0 s); 0 GPU faults.
- Overnight stress (four 30-minute server sessions, the production one with the needle test every round): 0 GPU
  faults, 0 greedy mismatches, the needle answer correct in every round.

For earlier releases, see this file's history or the `ours-rNNN` branches.
