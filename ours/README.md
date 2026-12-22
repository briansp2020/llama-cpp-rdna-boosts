# ours: our production stack on top of the current rdna-boosts release (r586)

This branch holds the patch series we run on top of the latest rdna-boosts release: 2x Radeon AI PRO R9700,
ROCm 10.2, Qwen3.8-Flash-Next UD-IQ4_XS with `-sm tensor` and `--host-experts mmap`. It is regenerated for each
release, and patches the release has taken are dropped. It is not a PR. Everything else on this branch is the
release as published; only `ours/` is added.

**Base:** `v20-6a72ead81-r586`, a tag in stew675/llama-cpp-rdna-boosts (upstream llama.cpp `6a72ead81` + the
release). The patches apply to that release, not to the files beside `ours/` on this branch: a GitHub sync can move
those to a newer release, and the release tags are not copied to forks.

```
git clone -b ours https://github.com/briansp2020/llama-cpp-rdna-boosts ours-branch
git clone -b v20-6a72ead81-r586 https://github.com/stew675/llama-cpp-rdna-boosts rdna-boosts
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 6a72ead81
bash ../rdna-boosts/scripts/apply-all.sh . ../rdna-boosts       # the r586 release
git am ../ours-branch/ours/*.patch                               # 41 patches (0001-0041)
git rev-parse HEAD^{tree}                                        # 8e527475af45...
```

Also in `ours/`: `bench/llbench.py` (the benchmark below), `deploy/Dockerfile` (builds our production image, see
*Reproducing it*), `deploy/docker-compose.yaml` (our production compose file, local paths replaced by
`./models`) and `tools/mkhead.py` (one step of the draft-head recipe).

## Performance (r578 + 28, 2026-12-19)

One 2x R9700 box in the production configuration (see *Reproducing it*): 256K context, 4 slots, MTP speculative
decoding (draft n-max 3) with ngram-mod drafts (n-max 7, `LLAMA_SPEC_NGRAM_GATE=1`), greedy requests.

**Coding-agent depth curve** (`bench/llbench.py`, our replica of the local-llm-benchmarks.dev protocol
"deterministic-prime-extend-completions-v1"). At each depth D the first D tokens of a source-code corpus are put in
the slot's cache (untimed); the request then sends those D tokens plus a fresh 2048-token section and generates 256
tokens at temperature 0 with `ignore_eos`. PP = the 2048 uncached tokens over the time to the first token; TG =
generated tokens over decode time. Mean of 2 runs after 1 warm-up, one slot, one request at a time.

| depth | PP (t/s) | TTFT (s) | TG (t/s) |
|---|---|---|---|
| 0 | 2942 | 0.70 | 135 |
| 8K | 3017 | 0.68 | 141 |
| 16K | 2939 | 0.70 | 139 |
| 24K | 3075 | 0.67 | 156 |
| 32K | 3051 | 0.67 | 156 |
| 40K | 2853 | 0.72 | 162 |
| 48K | 2769 | 0.74 | 155 |
| 56K | 2756 | 0.74 | 163 |
| 64K | 2802 | 0.73 | 163 |
| 128K | 2512 | 0.82 | 147 |
| 192K | 2375 | 0.86 | 150 |
| 240K | 2242 | 0.91 | 139 |

TG is draft-assisted and moves with draft acceptance (64-92 % of drafted tokens accepted per depth here) more than with
depth. Our runner differs from the site's (not public) in three ways: llama-server's native `/completion` with
token-id prompts, `ignore_eos`, and the llama.cpp source tree as the corpus.

## Reproducing it

**Hardware.** 2x AMD Radeon AI PRO R9700 (32 GB each, gfx1201), each on PCIe 5.0 x8; AMD Ryzen 9 9900X;
64 GB DDR5-6000 (2x 32 GB); Ubuntu, Linux 7.0. Most of the routed experts live in host RAM and are read through
`--host-experts mmap`, so the model files should sit on a fast NVMe drive and RAM matters: with 64 GB, the
page cache holds part of the 57.6 GiB of host experts.

**Software.** ROCm 10.2.0. `deploy/Dockerfile` builds the production image from a checkout of this branch:

```
docker build -t llama.cpp-rdna-ours -f ours/deploy/Dockerfile ours
```

It does the steps under *Base* in a `rocm/dev-ubuntu-24.04:10.2.0-full` container (the release by its tag, the
patches from the `ours/` it is given), stops if the patched source is not tree `8e527475af45`, builds for gfx1201 with our
cmake options, and copies the install into a fresh `rocm/dev-ubuntu-24.04:10.2.0-full` with `curl` and `python3`. The
compose file runs that image. `GGML_NATIVE=ON` tunes the CPU code for the machine that builds it; `--build-arg
JOBS=8` limits the parallel compile jobs (the default is one per core).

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
  -ctkd q8_0 -ctvd q8_0 --spec-type ngram-mod --spec-ngram-mod-n-max 7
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
- **0002-0041** each cover one area; a patch lists its changes in the order they were added.
- A fix to one of our patches goes into that patch, not into a new one.
- Every behaviour change has an environment switch. The table gives the value that turns it off (or the opt-in).
  Changes marked bit-identical give the same output on or off.

## Patches

| | what | switch (off) |
|---|---|---|
| 0001 | **everything outside `moe-expert-cache.cu` (scheduler, server, MoE / GDN / shared-expert fusions, dedup, slab allocator, the KV lending hooks, the checkpoint pool, the RDNA2 rows-abreast K loop)**<br>Our strided-upload fallback uses the release's host stream (`ggml_cuda_host_stream()`) | per feature; `GGML_CUDA_MOE_ROWS_ABREAST=0` |
| 0002 | **qwen4exp: gate copy before attention on prefill-sized graphs**<br>The gate copy runs before attention on prefill-sized graphs, so the full Q projection is freed before the attention (-192 MiB at the `-ub 4096` prefill peak). | `LLAMA_GATE_EARLY=0` |
| 0003 | **decode fusions and mmvq on the Qwen / hyperconnection graph**<br>- the dual-output mmvq fusion skips weights that live in a compute buffer<br>- decode MoE gate+up+GLU fusion also when the GLU output overlaps only the unfilled weight copy<br>- the Q8_1 copy of a layer's input is carried across the routed-MoE graph split, so the routed experts do not quantize it again; bit-identical<br>- mmvq: the dense gate/up + GLU fusion at the verify width (2-8 tokens, RDNA4), the launch also publishing the down projection's Q8_1 input; the shared expert's 3 launches per layer become 1; bit-identical<br>- mmvq-moe (RDNA4): rows per block 8 (8-10 K-blocks) or 4 (11-15) where 2-row blocks leave the last pass partly idle; the Q5_0 MoE down at K 320 goes 48 -> 34 us at 4 tokens; output changes at rounding level (KLD ~0)<br>- hyperconn: hc_combine_norm also writes the Q8_1 MMQ activation of its dense consumer, so that matmul skips its own quantize (prefill, 64+ tokens); 31.5k prefill +1.9 %, 259.6k needle +1.4 %; bit-identical | `GGML_CUDA_FUSION_CHECK_LEAVES=0`; `GGML_MOE_FUSE_COPY_ALIAS=0`; `GGML_CUDA_Q8_1_CARRY=0`; `GGML_CUDA_DENSE_GLU_VERIFY=0`; `GGML_CUDA_MOE_RPB_K=0`; `GGML_CUDA_HC_CN_MMQ_Q8=0` |
| 0004 | **scheduler and meta device: overlap under `-sm tensor` and layer pipelining**<br>- layer split with pipeline parallelism overlaps the devices on ROCm: host inputs go through a pinned per-(backend, copy) ring uploaded on the split's stream; opt-in `LLAMA_KV_N_PAD_PREFILL_POW2=1`<br>- multi-device: `alloc_splits` does not drain before re-pointing a graph when no buffer grows; with `-sm tensor` it drains right after the re-point instead (2K-8K prefill +7-9 %, 34K without its slow mode, decode unchanged), with `-sm layer` not at all (the devices overlap ubatches)<br>- `-sm tensor`: graph inputs in pinned memory (the meta device's first child host buffer type), uploaded asynchronously per device; host compute buffers kept across the drop<br>- meta: the split-input copy of a split host weight is sized at the largest device slice, not the whole tensor<br>- `-sm tensor` ubatch overlap: asynchronous graph-input views, asynchronous CPU-split output upload, deferred input wait<br>- meta (tensor split): cheaper split-state misses -- lean source states, states derived between the allocation and compute lookups (the walk pruned per buffer is the release's, PR #466); agent-turn prompt time -10 %, outputs identical<br>- layer split, pipeline staging: a stage buffer's free event is recorded on the consumer's own backend and a fill waits on its own backend's event. After a refused fill on one GPU the release recorded the other GPU's event ("invalid resource handle" at the first long prompt, `-sm layer` with host experts); `-sm tensor` never pipelines. Offered as rdna-boosts PR #438 | `GGML_SCHED_INPUT_STAGE=0`; `GGML_SCHED_DEFER_ALLOC_SYNC=0` (upstream drain), `=1` (no drain), `=2` (drain after the re-point); `LLAMA_META_HOST_BUFT=0`, `GGML_SCHED_ASYNC_USER_INPUT=0`, `GGML_GALLOC_DROP_HOST=1`; `GGML_META_SLICE_ALLOC=0`; `GGML_SCHED_ASYNC_INPUT_VIEWS=0`, `GGML_SCHED_ASYNC_CPU_OUT=0`, `LLAMA_DEFER_INPUT_WAIT=0`; `GGML_META_SS_LEAN=0`, `GGML_META_SS_DERIVE=0` |
| 0005 | **server / llama: checkpoint and state copies**<br>- server: when the last prompt chunk is the checkpoint tail and has the verify width (draft n_max + 1), all its rows are outputs, so the first verify reuses the tail's graph (agent-style 2K extensions -3.4 % time)<br>- llama-batch: ubatch data blocks that no ubatch references any more are reused instead of freshly allocated (capped at 256 MiB, `LLAMA_UBATCH_REUSE_MIB`), so the MTP draft no longer zero-fills and page-faults ~100 MiB of state rows after every long prompt; server-thread page faults -92 %, 4.2k-token request -20..27 ms; output unchanged<br>- checkpoint and state copies: a checkpoint's state copy is queued before the next batch and finished after it, so the host-side copy overlaps GPU work (agent turns -11..-12 ms); a state copy larger than the pinned stage (`LLAMA_STATE_ASYNC_MAX_MIB`, 256) runs the batched copy in rounds of the stage size instead of tensor by tensor through pageable memory (350 MiB prompt-cache save 52-68 -> 20-37 ms, its load -26..-32 ms); a fresh large prompt-cache buffer (64 MiB or more) gets n/16 of extra capacity, so the next saves of a growing conversation reuse it (120-130K-token agent-turn saves 0.33-0.37 s -> 0.12-0.13 s). Same bytes<br>- the release stages state per device; the queued checkpoint copy used the single-region stage that replaced, so the copy is not queued until it is ported to the per-device stage | `LLAMA_CKPT_TAIL_OUTPUTS=0`; `LLAMA_UBATCH_REUSE=0`; `LLAMA_CKPT_ASYNC=0`, `LLAMA_STATE_ASYNC_ROUNDS=0`, `LLAMA_SERVER_CACHE_SLACK=0` |
| 0006 | **MMB on RDNA4: NVFP4**<br>mmb: NVFP4 weights take MMB instead of MMQ on RDNA4, dense and routed (the release enables the routed path only with `GGML_CUDA_MMB_ROUTED=1`). Qwen3.8-27B NVFP4 prefill +30-37 %, Inkling-2-Mini +17-37 % (llama-bench pp512/pp2048), decode unchanged; output differs at rounding level (KLD 0.0005 / 0.0020). Other GPUs and other weight types are unchanged. | `GGML_CUDA_MMB_NVFP4=0` |
| 0007 | **our `--host-experts mmap` expert-cache tier**<br>- the mmap expert-cache tier: the code in `moe-expert-tier.inc` / `moe-expert-tier-state.inc` (its namespace-scope env flags are initialised by named functions, not lambdas: clang can give lambdas in different reopened anonymous namespaces of one TU the same symbol, so one flag would read another's variable) and the hooks by which the release's `moe-expert-cache.cu` calls it for sparse tables. Also: the device remap and the tier remap predicate refuse a table whose fill failed; identity (fully resident) tables are served in place above the band (warn-once `MOE_INPLACE_MISS` tripwire); a table counts as pool-backed only when the pool was requested; the release's fused prefill and take-over promise work with tier tables (gate/up lanes with different remaps count as mixed)<br>- moe cache: a device-remap call does not re-batch a sibling already taken over in the same round<br>- moe cache: the release's in-place prefill stands down when a sparse table exists (only reachable with a GTT arena and mixed tables; inert on discrete GPUs)<br>- KV segment: under `GGML_MOE_KV_LEND=1`, the lent KV rows past the context in use are an expert-cache tier below the arena (heat-seeded, then demand-filled from the RAM tier); every device lends its own K/V slices under `-sm tensor`. One take-back per request (the server hints the prompt length; the hint returns to 0 when idle) instead of stepwise takes during long prefills; small prefill ubatches (decode band < n < 512) read non-resident experts from their KV copies; per-source counters in the tier report<br>- the mmap tier's heat map: opened in `--host-experts mmap` mode; the persisted-heat seed of a sparse table fills through the tier code (a pinned staging copy, not a pageable copy from the mapping); the staged fill at sizing takes the hottest experts; the release's arena settle skips layers that hold an mmap-tier table (re-sizing such a layer would free the table and turn the RAM tier off)<br>- moe cache: prefill staging -- the prefill prefetch's staging buffer is released right after its last reader, so the RAM-tier fill for the next layer starts a layer earlier (pre-MoE stalls 570 -> 83 ms per GPU at 26K, prefill 8K +2.4 %, the first cold request +20 %); at prefill widths one layer's routed host-expert tables share one graph split, so the gate and up run in one graph_compute and the MMQ gate/up pair fusion can fire in prefill; an unused successor expert is staged only up to the MMQ tail pad (512 bytes), not whole (8 x ~386-token prompts +5 %). Bit-identical<br>- the release's f16 routed-expert GEMM (K-quant expert tables) fills the tier's in-place prefill tables before it reads them, and only for tables it takes | per feature; `MOE_EXPERT_PREFILL_IN_PLACE=0`, `GGML_MOE_POOL_TABLE_REQ=0`; `GGML_MOE_DEVREMAP_REBATCH=1`; opt-in `GGML_MOE_KV_SEG=1`; `GGML_MOE_KV_SEG_TAKE1=0`, `GGML_MOE_KV_SEG_PF=0`; `LLAMA_MMAP_HEAT_OPEN=0`, `GGML_MOE_STAGE_HEAT_RANK=0`, `GGML_MOE_SETTLE_SPARSE=1` (release behaviour); `GGML_MOE_PF_EARLY=0`, `GGML_SCHED_MOE_LAYER_SPLIT_PF=0`, `GGML_MOE_PF_TRIM_SUCC=0` |
| 0008 | **one-token GLU -> Q8_1 (gemma4 decode)**<br>- cuda: one-token GLU -> Q8_1 with the exact bytes of quantize_q8_1: the expert down input on RDNA3_0, the dense gate/up + GLU (gemma4's shared MLP) down input on RDNA3_0 and RDNA4, and gemma4's merged expert gate_up weight through the fused MoE gate/up + GLU kernel (two row views of the same weight); bit-identical. With the release's #396 fusions: gemma-4-26B-A4B decode +12 % on a 7900 XTX, +9.9 % on an R9700 | `GGML_CUDA_GLU_Q8_1_MOE_RDNA3=0`, `GGML_CUDA_DENSE_GLU_Q8_1TOK=0`, `GGML_CUDA_MOE_MERGED_GLU=0` |
| 0009 | **CUDA runtime: graphs, row reads, graph chunks**<br>- CUDA graph eviction counts active time only (idle gaps capped at 1 s); the looked-up graph is never evicted<br>- cuda: queued (async) row-block reads without one copy per row. The device that allocated the pinned destination copies 2-D; another device gathers the rows on the device, copies each 16 MiB chunk once and scatters it from a stream callback. In the release these reads were one copy per row, which under `-sm tensor` made a ~2 GB agent prompt-cache save take 17-20 s; now 0.17-0.38 s<br>- cuda: CUDA graph chunks of 1024 nodes on RDNA3_0 (gfx1100 gemma-4-26B-A4B decode tg128 +0.3 %, Qwen3-30B-A3B +1.2 %); other archs keep 512. Found with AMD Hyperloom KernelForge | `GGML_CUDA_ROWS_ASYNC_GATHER=0`; `GGML_CUDA_GRAPH_CHUNK_SIZE=512` |
| 0010 | **mmvq on RDNA3 / RDNA4**<br>- cuda: on gfx1100, dense mmvq at 2-8 columns uses several rows per block for MXFP4, Q3_K, IQ3_S, IQ2_XXS / XS / S and Q2_K too (each row keeps its thread mapping, K order and reduction). Idea from achyudh/llama.cpp 31e75fe27f; bit-identical<br>- cuda: on RDNA3_0 the 1-token dense Q8_0 gate/up + GLU and the down projection run in one launch (the down blocks wait for each 32-row group of the GLU Q8_1 they read); gemma-4-26B-A4B tg128 +0.6 % on gfx1100; bit-identical. Found with AMD Hyperloom KernelForge<br>- mmvq: RDNA4 dense Q6_K at verify widths (2-8 tokens) issues the next K step's weight loads before this step's dot products and runs two rows per block; bit-identical. Found with AMD Hyperloom KernelForge<br>The release's RDNA3_0 Q8_0 two-row rule stays off for the one-launch dense MLP above, next to the release's dense GLU gate/up exclusion<br>- the release has its own RDNA3_0 two-row rule for IQ3_S / IQ3_XXS / IQ2_S (issue #432); the rows table here is checked first for one-warp launches and keeps its row counts for IQ3_S and IQ2_S; IQ3_XXS, where both give 2 rows, is left to the release's rule (both exact) | (none; gfx1100 rows table); `GGML_CUDA_GLU_DOWN_1TOK=0` |
| 0011 | **MMQ prefill on RDNA3 / RDNA4**<br>- mmq: the RDNA4 routed compact kernel takes Q5_0 expert tables with the IQ4_NL bands, so prefill reads experts in place instead of gathering the whole table per layer, and skips work that is never written: warps whose rows are all past the tile's live rows, WMMA column groups with no live column (a copy of the loop per live count) and a second K half entirely past the row length (routed MMQ -27 % per launch, prefill +2-3.5 %); bit-identical<br>- mmq: on AMD WMMA (RDNA3 / RDNA4) the int32 accumulator starts at the bits of 1.5 * 2^23 and is read back as a float minus that bias, exact for these sums, replacing v_cvt_f32_i32 (which has no dual-issue form). From achyudh/llama.cpp 74404fd087; MoE prefill +1-2 %, bit-identical. The release has it for RDNA4 since r553; this extends it to RDNA3 and adds `GGML_CUDA_MMQ_ACC_BIAS=0` (build) to turn it off<br>- mmq: RDNA4 routed MoE MMQ -- gate/up tile loaders pipelined (raw fetch one K step ahead, half-K x tile, y tile prefetched, 128-bit write-back), down at I = 64 with split J and a one-shot K tail. Found with AMD Hyperloom KernelForge (bit-exact campaigns on the Flash-Next per-GPU shapes), merged by hand and reviewed. Prefill +3.6 % (63K), +2.4 % (4K), decode unchanged; bit-identical<br>- mmq: RDNA4 dense Q6_K -- the x tile one K half at a time, the next K step's raw words prefetched into registers, scales stored as float(sc) * d, a Q6_K tile config with 3 blocks per WGP. Production prefill +2.6 % at 63K, +1.6 % at 4K, decode unchanged; bit-identical. Found with AMD Hyperloom KernelForge<br>- mmq: RDNA4 Q8_0 -- the next K step's x words and y half held in registers across the WMMA work, one K half of the x tile in LDS, dense J=64 / J=112 tiles (with the Q6_K verify-width mmvq in 0010: production prefill +2-2.6 %); bit-identical. Found with AMD Hyperloom KernelForge<br>- mmq: RDNA3_0 routed NVFP4 prefill -- compact tiles (one per expert and 128-column block), the next K tile prefetched into registers, a biased i32 WMMA accumulator, a half-K weight tile with 3 blocks per WGP, the per-expert NVFP4 weight scale in the epilogue; Inkling-2-Mini UD-IQ4_XS pp2048 +20.7 % on a 7900 XTX, tg unchanged; bit-identical. Found with AMD Hyperloom KernelForge | `GGML_MMQ_Q5_0_COMPACT=0`, `GGML_CUDA_MMQ_DEADSKIP=0`; `GGML_CUDA_DISABLE_MMQ_ROUTED=1` (the whole routed compact path) |
| 0012 | **Inkling 2 on RDNA3_0 / RDNA4**<br>- Inkling 2: the short conv fusion reads the conv state in place (the release's graph reads the past from the cell the new state is stored over, so the fusion never formed); the convs with input-dependent taps too, with the tap product and sum as v_mul_f32 / v_add_f32 (HIP clang had contracted them into an FMA, which the unfused ops do not do); -265 launches per Inkling decode token; bit-identical<br>- Inkling 2: on RDNA3_0 and RDNA4 each layer's relative-bias table (a MUL_MAT through MMVF, then the sinks subtraction) runs in one launch (MMVF took ~3 ms per prefill layer, 13.5 % of a 16K prefill); bit-identical. Since r547 the release fuses this table itself (not bit-identical to the unfused ops), and its fusion runs in place of this one<br>- llama: the Inkling 2 relative-position bias index is written in place, from cell positions read once per stream, over up to 8 threads (it was a fresh vector of ~70M entries per ubatch at 2048 tokens and 32K context); the same values; 7900 XTX pp2048 at 16K / 32K +12 % / +11 %<br>- flash attention: on RDNA3_0 and RDNA4 the D = 128 indexed-bias tile runs 64 columns instead of the 8-column HIP cap (upstream #33063), so each K/V tile serves 8x the queries; compiled without register spills (mask, bin index and bias prefetched one step ahead, a packed PV product); Inkling-2-Mini pp2048 at 16K / 32K +31 % / +86 % on a 7900 XTX. R9700 pp2048 at 32K +21 %. Not bit-identical (KLD 0.0020 on gfx1100, 0.0031 on gfx1201, against the 8-column tile); other archs keep the cap<br>- mmvq-moe: on RDNA3_0 a row whose 2-row block leaves the last (row, K-block) pass partly idle takes 4 or 8 rows per block (Inkling NVFP4 gate/up -> 4, down -> 8); Inkling-2-Mini tg128 +4.7 % on a 7900 XTX; bit-identical<br>- RDNA4 NVFP4 MoE prefill on MMB: half-K pipelined tiles with the E2M1 dequant through the FP8 convert, one launch for the big and small routed tiles, a multi-warp ids helper (idle since r557: the routed launcher now passes its destination so that skipped slots are zeroed, and the multi-warp helper runs only without one); on the release graph the per-expert weight scale is applied in the MMB epilogue, the merged gate_up GEMM computes SiTU and writes the BF16 input of the down GEMM, and the down GEMM sums the MoE weighted reduction. Inkling-2-Mini pp2048 on an R9700 +15-19 % (+8-10 % at 16-32K); bit-identical. Found with AMD Hyperloom KernelForge, reworked and reviewed by hand<br>- Inkling 2: a depth mix with one query (the SWA layers' attention mix) is its own query column, so the attention inputs reshape it instead of a CONT (about 80 copies per decode token). When the allocator places a fused depth mix over an input it still reads, the fusion writes a scratch copy and moves it over dst; bit-identical<br>- Inkling 2 NVFP4 MoE decode on RDNA3_0: the down launch applies its per-expert weight scale in the MMVQ epilogue, so the MoE down + reduction fold reads the scaled product and the separate scale pass goes (44 launches per decode token); the NVFP4 MoE GEMV loads an item's nibbles, scale and activation at once and decodes UE4M3 without branches; the gate_up launch computes SiTU and writes the down projection's Q8_1 input (42 + 42 launches per decode token); bit-identical<br>- Inkling 2 decode: the adjacent Q / K / V loop controllers of a one-token step in one launch pair, with the graph built in level order so they are adjacent (7900 XTX Inkling-2-Mini decode launches per token 1786 -> 1698); bit-identical. The batch declines under `GGML_CUDA_GRAPH_OPT=1` branch streams, which can place the units on different streams. | `GGML_CUDA_INKLING2_CONV_IN_PLACE=0`, `GGML_CUDA_INKLING2_CONV_DYN_IN_PLACE=0`; `GGML_CUDA_INKLING2_REL_TABLE=0`; `GGML_CUDA_FATTN_TILE_BIAS64=0`; `GGML_CUDA_MOE_RPB_PACK=0`; `GGML_CUDA_MMB_SCALE_EPI=0`, `GGML_CUDA_MMB_SITU=0`, `GGML_CUDA_MMB_RED=0`; `GGML_CUDA_INKLING2_MIX_SCRATCH=0` (the fusion declines in that case); `GGML_CUDA_MWR_DOWN_SCALE=0`, `GGML_CUDA_MOE_NVFP4_WALK=0`, `GGML_CUDA_MOE_SITU_EPI=0`; `GGML_CUDA_LOOP_CTRL_BATCH=0`, `LLAMA_INKLING_LEVEL_ORDER=0` |
| 0013 | **Inkling 2 under `-sm tensor` (port of upstream llama.cpp PR #32751)**<br>The open upstream PR's 10 commits (as of 2026-11-28), squashed: Inkling 2 runs under `-sm tensor` with the KV history split and the attention / FFN history mirrored, DSpark drafts included. 2x R9700: KLD 0.0029 against one GPU (IQ4_XS, 2 x 16K), as the PR reports; the one-GPU graph changes are bit-identical here and speed up one-GPU prefill +3-7 %. Local change: the meta buffer's offset scaling takes the immediate source only for a view op; an in-place op such as SET_ROWS scales against its view source as before | (none) |
| 0014 | **graph: conv-state rollback windows -- the replay guard and one slot order per (graph, device)**<br>The release's rollback windows (TODO #425) let Inkling 2, LFM2 / LFM3 and Nemotron-H store their short-conv state with a drafter. On top of the release's restore: a replay context (the delta-net and KDA families, which keep their conv history through the replay) returns before the windows (defensive: no replay arch reaches it today); and the slot order is built once per (graph, device) and shared by every conv layer, instead of three launches per conv layer per graph (issue #291). Depth 0 is unchanged; bit-identical | `LLAMA_SHARE_SLOT_REV=0` (the slot order per layer, as the release builds it) |
| 0015 | **server: the n - 4 checkpoint without a separate pass**<br>- server: short prompt remainders take no separate checkpoint pass: The server runs the last 4 tokens of a prompt as a pass of their own, so it can checkpoint the recurrent state 4 tokens before the end (prefix reuse when a chat template re-renders the tail). That extra pass plus the state copy costs a whole forward pass per request (Qwen4-35B-A3B with MTP on 2x R9700: ~30 ms). When a batch starts with at most 64 prompt tokens left, it is now one pass: the checkpoint taken before the batch serves the restore, and the next turn recomputes at most 64 more tokens. Applies to every checkpointed model. Short prompts: Qwen4-35B-A3B -30 ms, Flash-Next -41..-47 ms per request; their output equals `--ctx-checkpoints 0`<br>- keep-tail: the n - 4 checkpoint without a separate pass (replay memory): For longer prompts on a replay memory (qwen4exp), the prompt's final pass keeps its last 4 tokens pending, the way a short ubatch is kept, so the committed state is the one 4 tokens before the end and the checkpoint is taken right after that pass (a new state flag writes the committed state). The GDN op gets a keep-tail parameter (CUDA commits inside its sequential tail, CPU likewise); the graph reads the kept count from the memory. 2x R9700 with MTP: prompt time -22 ms per request (Qwen4-35B-A3B) and -38..-42 ms (Flash-Next) from 64 words up; decode cost per step unchanged. A restore resumes from the committed state; its continuation logits differ from a state computed in a separate pass only at the rounding level that a different batch split gives. Output changes like any batch-split change | `LLAMA_CKPT_SHORT_TAIL=0`; `LLAMA_CKPT_KEEP_TAIL=0` |
| 0016 | **topk-moe: the fused router + topk launch pads past the gfx1201 grid stall**<br>The router + topk launch is n_experts blocks of 256 threads; at 256 experts that is the gfx1201 dispatch-stall shape, which the unfused router already pads. The fused launch now pads too (the padding block returns before its logit and the counter), and RDNA4 takes the fused launch with 256 experts (it declined above 128 experts) wherever the launch pads. Qwen4-35B-A3B Q4_K_M, 2x R9700 `-sm tensor`: tg128 +0.5-1.0 %; Qwen3.6-35B-A3B +1.0-2.5 % (`-sm tensor` and one GPU); bit-identical | `GGML_CUDA_ROUTER_TOPK=0` (`=2`: on regardless of the RDNA4 gate) |
| 0017 | **concat_non_cont: the few-rows row split steps off the gfx1201 dispatch-stall grid sizes**<br>The release's few-rows concat split (from PR #444) can land a split grid on a gfx1201 dispatch-stall size; it now takes one block less per row instead (the kernel's row index is blockIdx.x / nsplit, so it cannot take a padding block). A copy, so bit-identical | `GGML_CUDA_GRID_STALL_PAD=0` |
| 0018 | **gfx1100: Q8_0 GEMV rows per block at the verify width**<br>RDNA3_0 (gfx1100) Q8_0 mmvq at 2-8 token columns: two rows per 8-warp block from 256 blocks on, one-warp blocks keep one row. Only the row-to-block map changes: bit-identical. Qwen4 MTP-3 decode +1.0 % on a 7900 XTX; gfx1201 does not take this path | build: `GGML_MMVQ_RDNA3_Q8_0_RPB_WIDE=1` |
| 0019 | **router + topk-moe fold: 512 experts, BF16 router weights and the 2..4-token verify columns**<br>The one-launch router MUL_MAT + topk-moe fold took only F32 routers with up to 256 experts and one token. It now also takes 512 experts, BF16 router weights and T = 2..4 token columns (RDNA4; on RDNA3_0 the verify columns, `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY=0` off). mul_mat_vec_f's dot and multi-warp reduction move into two shared device helpers that both kernels run, so the logits keep their bits. Flash-Next MTP-3 decode +0.5-1.5 % | `GGML_CUDA_ROUTER_TOPK=0` |
| 0020 | **the QK rotate reorder takes a VIEW Q and the 2-8 token verify graphs (gated attention)**<br>Gated attention (Flash-Next, Qwen4-35B-A3B) reads Q as a strided VIEW of the merged Q + gate projection, and under MTP its attention runs at 2-8 tokens, so the QK pair fold with the V-FWHT never matched there: the Q chain, V's rotation and the K chain were three launches per attention layer and verify step. The reorder now also takes a VIEW at the projection (graphs of at most 8 tokens) and defers the rotation at 2-8 tokens. Bit-identical; Flash-Next MTP-3 decode +0.25..0.4 % | `GGML_CUDA_QK_ROTATE_VERIFY=0` |
| 0021 | **dense row concat at the MTP verify width (RDNA3_0, Q8_0)**<br>The shared-expert gate / up GEMVs and the attention K / V GEMVs ran as two back-to-back ksplit launches at a verify width. The dense row concat now takes 2..4 tokens on RDNA3_0 for Q8_0 when every segment would take the concatenated launch's configuration: one launch, each block one segment's rows, every row its unchanged dot product. Bit-identical; Qwen4 MTP-2 decode +1.1..2.3 % on gfx1100 | `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0` |
| 0022 | **qwen4exp: `LLAMA_QWEN4EXP_DFLASH_TAP_MIX` taps the post-mix attention input for DFlash drafters**<br>A DFlash drafter trained on the hc model's per-layer attention input (the output of the hc mix) reads the stream mean instead in the release. `LLAMA_QWEN4EXP_DFLASH_TAP_MIX=1` makes the layer-input tap the post-mix tensor for the layers the drafter reads. Default off; output of the target model unchanged | `LLAMA_QWEN4EXP_DFLASH_TAP_MIX=1`: on |
| 0023 | **RDNA4 verify-width row concat for Q6_K (GDN qkv + z, attention q / k / v)**<br>At the MTP verify width (2..4 tokens) on RDNA4, same-activation Q6_K projections run as one ksplit launch: the GDN attn_qkv + attn_gate (z) pair and the attention q / k / v triple. Segments may differ in row count and keep their own column strides; a row's dot product does not depend on the launch's rows per block on RDNA4, so every segment only has to be a multiple of 4 rows. The graph moves z directly in front of attn_qkv at 2..4 tokens. Bit-identical; 59 fewer launches per verify step, Flash-Next MTP-3 decode +0.9..1.6 % on R9700 | `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_RDNA4=0`, `GGML_CUDA_GDN_QKVZ_REORDER=0` |
| 0024 | **RDNA4 shared-expert down projection co-launched with the router + topk launch**<br>At the verify width (4 tokens) of 512-expert MoE layers with an F32 router, the shared expert's Q8_0 down projection runs as extra blocks of the router + topk launch instead of its own launch. Neither half reads the other's output, and each block computes exactly what it computes in its own launch (check mode `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1`, graphs off, compares every output word). Default off. Flash-Next UD-IQ4_XS, 2 x R9700 `-sm tensor`, MTP-3: 48 fewer launches per verify step, decode at 101K context +2.3 %, 4.4K flat; bit-identical | `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=1` turns it on |
| 0025 | **Opt-in per-request n-gram draft gate and draft step log**<br>With `ngram-mod` next to the MTP drafter, `LLAMA_SPEC_NGRAM_GATE=1` verifies an n-gram draft only while n-gram drafts have been beating MTP for this request: each draft is scored as tokens per verify time against the measured MTP rate (EMA, closed after two losses in a row). Skipped drafts are scored against the tokens generated afterwards, so the gate reopens without paying a verify. Active while one sequence is drafting. `LLAMA_SPEC_STEPLOG=1` logs one line per accepted draft. Both default off | `LLAMA_SPEC_NGRAM_GATE=1`, `LLAMA_SPEC_STEPLOG=1`: on |
| 0026 | **Recurrent rollback window sized for ngram-mod drafts**<br>On hybrid recurrent models an ngram-mod draft longer than the rollback window (sized from the MTP n-max) made the server save a host checkpoint of the recurrent state before every such verify and restore + replay it on a partial accept. The window now also covers the ngram-mod draft length, capped before the context is created at the MoE verify band - 1, below the ubatch, and not widened when ngram-mod drafts cannot be that short. Flash-Next 2 x R9700: a 15-token verify 77.5 -> 47.6 ms. Output unchanged for a given draft length | none (applies when ngram-mod is enabled with a model drafter) |
| 0027 | **kv park: check for an already compact sequence with one pass over the cell arrays**<br>Since r540 the solo slot is compacted on every request launch (unified KV). Usually the sequence already sits in cells [0, n) in position order, but `can_compact`, `seq_compact` and the hybrid `attn_idx_in_step` each walked the set of (position, cell) pairs to find that out, about eight walks per launch on a hybrid model with an indexer cache: ~95 ms per request at 245K context before the prompt is evaluated. `llama_kv_cells::seq_is_compact` checks the same layout in one pass over the cell arrays (every cell in [0, n) non-empty, holding only this sequence, positions strictly increasing); the three callers return early on it with the result the walks would give, and any other layout takes the old path. Nothing moves or changes value. Flash-Next time to first token outside prompt eval 62 -> 20 ms at 128K, 125 -> 38 ms at 240K<br>- hybrid: `seq_compact` leaves the pool layout and the derived pool rows alone when both caches are already compact, and a state restore that rewrites cells drops the derived pool rows itself (they stayed valid over the old contents; the per-launch drop had hidden that for a solo slot only) | none |
| 0028 | **Muse Glimmer sandwich norms: post norm + residual + next input norm in one launch**<br>Muse Glimmer's post-attention and post-FFN norms (RMS_NORM MUL ADD) are each followed by the next input norm (RMS_NORM MUL) whose output feeds a quantized GEMV. `rms_norm_post_pre_f32` does both in one launch (decode and the speculative verify band, up to 8 rows); each half is the code of the launch it replaces, so the outputs and the Q8_1 rows are bit-identical. On by default on RDNA3_0 and RDNA4 (bit-compared there). Muse-Glimmer-1.5-30B UD-Q4_K_XL decode: R9700 +2.2 % (+1.3-1.4 % with the DFlash-2 drafter), 7900 XTX +1.4 to +2.3 %. Never matches on Qwen3.8-Flash-Next, Qwen4-35B-A3B or gemma-4 (their output is unchanged) | `GGML_CUDA_FUSE_NORM_PP=0` |
| 0029 | **ggml-cuda: the GDN conv claim follows the one-token fold rule**<br>At one token the release's direct GDN conv fold also needs the q / k l2 norm pair after the conv, but the claim that stands upstream's conv-state and prologue node gathers down used the structural pattern alone. Where the pair does not match (Mistral NemoChonk) the chain was claimed, the fold declined at every compute and the plain CONCAT / SSM_CONV / CPY chain ran. The claim now adds the structural part of the decode rule; the alloc deps keep the pattern. NemoChonk decode +1.4 %, bit-identical; Qwen-family graphs have the pair and do not change. | none (bit-identical) |
| 0030 | **ggml-cuda / sched: the graph token count skips hyper-connection stream mixes**<br>The CUDA graph path read the token count from the first matmul with a constant 2-D weight; on Mistral NemoChonk that is the hyper-connection read (hc weights {n_stream} times streams [n_stream, n_embd*n_tokens]), so every one-token decode counted as n_embd tokens and no graph was ever captured. A constant weight with K <= 16 is now skipped; after a skip a count is taken only where it is proven (a MUL_MAT_ID whose ne[2] divides the skipped width, or an [n_embd, n_tokens] activation), otherwise the old over-report stays, so no graph gets a smaller count than before. The scheduler's staging width uses a copy of the same rule for any split that holds such a matmul, so the two widths agree. NemoChonk decode +4.7 %, bit-identical; the production model never meets such a matmul (`GGML_CUDA_GRAPH_TRACE=1` counters read 0). | none (bit-identical) |
| 0031 | **NemoChonk: `-sm tensor` (GDN heads split, MTP and recurrent rollback, shared expert split)**<br>The GDN layers split by whole heads. Their k, v and beta are laid out [r][h][x] (three householder steps outermost), so every GDN tensor is segmented with the same head boundary in each segment and each device keeps the same layout with its share of heads; the boundary is placed in heads, so `-ts` rounds every segment alike. Recurrent rollback: the pending k / v / gate-beta caches split like k, and every column of the replay conv row is two segments (k and v heads differ in width), so on a tensor split the rollback window is clamped to 4 drafts and the server caps its drafts at it (`llama_n_rs_seq_lowered`; a longer draft would take the checkpoint path, which is not exact for NemoChonk). The MTP head (separate or embedded) uses the release's rules. Meta backend: a concat of two sources split on the concat axis is split on that axis (it used to abort), and `ggml_set_split_hint` gives the split dim of a VIEW / RESHAPE whose head axis sits inside an outer step axis (set by NemoChonk only). The single-KV-head attention layers keep the release's rules (each layer on one device); experts, dense FFN, the shared expert and the vocab head split. NemoChonk-Nano decode with MTP +27-34 % over `-sm layer` + MTP (141.6 vs 107.7 t/s at depth 0), without MTP 77 vs 60 t/s. | `-sm layer` and other models: none; NemoChonk `-sm tensor` is new (KLD 0.0015 against `-sm layer`); shared expert split: `LLAMA_NC_TP_SHEXP=0` |
| 0032 | **NemoChonk: hyper-connection mixer on a tiny-K F32 matmul kernel, write and read fused**<br>NemoChonk's hyper-connection read ({3} x streams) and write (mix {3,3} x streams + w {1,3} x u) are F32 matmuls with K and M of 1 or 3 over n_embd x n_tokens columns; through BLAS they took ~750 us of each decoded token (244 calls). A one-thread-per-column kernel takes F32 matmuls with K and M in {1, 3} and at least 64 columns; it sums like hipBLASLt's sgemm (fmaf from +0 over ascending k) and is bit-identical to it on every call checked. The graph builds the write's update product before the stream mix (the sum is the same either way), and the backend fuses update product, stream mix, their sum and the next read into one kernel. NemoChonk-Nano decode `-sm tensor` 76.7 -> 83.4 t/s (+9 %), `-sm layer` 60 -> 64 t/s (+7 %), with MTP +6-9 %; prefill +28-72 % (NemoChonk section). Also avoids a rocBLAS sgemm bug (columns from 2^22 on left unwritten, `ROCBLAS_USE_HIPBLASLT=0` only) at the 2K-prefill shape. | bit-identical; kernel: `GGML_CUDA_TINY_K_MM=0`; fusion: `GGML_CUDA_HC_WRITE_FUSE=0`; `GGML_CUDA_TINY_K_MM=2` checks every call against BLAS and reports at exit |
| 0033 | **NemoChonk: GDN decode folds (projection groups, gate / beta epilogue, q / k / v into the concat, tail and front kernels)**<br>At one token a GDN layer ran ~30 launches, half of them 1-2 us helpers. The graph expands the projections of x in launch-group order (wg, ssm_alpha, ssm_beta with their gate / beta chains, then wq, wk, wv before their concats), so the row concat runs {wg, alpha, beta} and {q, k, v} as one launch each; the release's GDN gate / beta epilogue also takes chains that read the matmul directly with more beta than alpha rows, and Q8_0 for that form; the {q, k, v} launch writes straight into the concat buffer. One kernel runs the output tail (last-step copy, SiLU gate, per-head RMS norm, norm weight, Q8_1 for the output projection) and one the front (q / k l2 norms and the q, value and gate pads), each with the arithmetic of the launches it replaces. -15 launches per GDN layer (1582 -> 1105 kernels per token under `-sm tensor`). NemoChonk-Nano decode `-sm tensor` 83.4 -> 95.4 t/s (+14 %), `-sm layer` 64 -> 70 t/s (+10 %); MTP verify widths and prefill keep their paths. | bit-identical (the top-20 log-probabilities of every decoded position identical); order: `LLAMA_NC_GDN_ORDER=0`; epilogue: `GGML_CUDA_GDN_EPI_DIRECT=0`; concat: `GGML_CUDA_MMVQ_ROW_CONCAT_CAT=0`; kernels: `GGML_CUDA_NC_GDN_TAIL=0`, `GGML_CUDA_NC_GDN_FRONT=0` |
| 0034 | **NemoChonk: FFN activation chain and the down projection's Q8_1 input in one kernel**<br>NemoChonk's routed and shared experts use a clamped squared ReLU (SCALE(1/16) -> TANH -> SCALE(16) -> RELU -> SQR) before the down projection: three launches per site at decode, two sites per MoE layer. On RDNA4 (wave32) that chain feeding an MMVQ matmul (MUL_MAT, RESHAPE + MUL_MAT, or MUL_MAT_ID under the GLU -> Q8_1 hand-off's conditions) runs as one kernel that writes the SQR output and the matmul's Q8_1 input, with the expressions of the softcap and relu_sqr kernels and quantize_q8_1's block quantize (contiguous rows, a multiple of 512 wide, both SCALE biases 0). NemoChonk-Nano decode `-sm tensor` 94.7-95.6 -> 97.5-98.3 t/s, `-sm layer` 69.8-70.7 -> 71.2-72.2, tensor + MTP 131-134 -> 133-136. | bit-identical; `GGML_CUDA_FFN_ACT_Q8_1=0` |
| 0035 | **NemoChonk: hyper-connection read folded into the following rms_norm + Q8_1 kernel**<br>About 70 hyper-connection reads per token (a K = 3, M = 1 matmul of the streams) ran as their own tiny-K launch in front of the RMS norm + norm weight + Q8_1 kernel. On RDNA4 one kernel now computes the read as the tiny-K kernel does (fmaf chain from +0 over ascending k), writes it, and runs the norm kernel's arithmetic on it line for line; it takes the read exactly where the norm + Q8_1 fusion would, with range checks against every input, rows of at least 1024 columns, and declines when a Q8_1 cache entry exists. The graph keeps the read's inputs allocated until the MUL. NemoChonk-Nano decode `-sm tensor` 97.9-98.7 -> 99.8-100.5 t/s, `-sm layer` 71.3-72.3 -> 72.4-73.4. | bit-identical; `GGML_CUDA_HC_READ_NORM=0` |
| 0036 | **RDNA4: mul_mat_vec_f grid-stall pad of 8 block rows**<br>The gfx1201 dispatch-stall pad added one block row to a mul_mat_vec_f grid at a multiple of 256 blocks. At 513 blocks of 256 threads (a 512-row F32 GEMV: NemoChonk's 512-expert router) about half of the launches still stalled (10 vs 21 us in a standalone repro); +8 is clean. The pad helper now gets the real number of added blocks. Padding blocks return before any memory access. NemoChonk-Nano decode `-sm tensor` 97.4-98.3 -> 100.7-101.5 t/s. | bit-identical; `GGML_CUDA_MMVF_STALL_PAD=1` (the old pad) |
| 0037 | **NemoChonk: hyper-connection write, read, rms_norm and Q8_1 in one kernel**<br>A hyper-connection write (new streams = w x u + mix x old streams) is followed by the read of those streams and its RMS norm, norm weight and Q8_1 quantize; about half of the writes declined to take the read on allocation, a second launch per write. On RDNA4 one kernel runs the write's per-column body (fmaf chains, the ADD's operand order), keeps the new streams in registers for the read, and is 0035's kernel line for line after that, with strict disjointness checks of every output against every input. The write's checks are shared with the existing write fusion, which runs when this one declines. NemoChonk-Nano decode `-sm tensor` 101.6 -> 102.1-102.2 t/s, `-sm layer` 73.8 -> 75.0, MTP 137.3 -> 138.6. | bit-identical; `GGML_CUDA_HC_WRITE_READ_NORM=0` (also off with `GGML_CUDA_HC_WRITE_FUSE=0` or `GGML_CUDA_HC_READ_NORM=0`) |
| 0038 | **RDNA4: MoE down + weighted-reduction fold at 4 rows per block when 8 leaves the GPU short of blocks**<br>The fold runs 8 rows per block to quarter its counter atomics. A small down (NemoChonk-Nano's MXFP4 down under `-sm tensor`: 768 rows x 10 experts) gave 960 blocks, fewer than 32 per multiprocessor on an R9700; RDNA4 now takes 4 rows per block when 8 would leave fewer than 32 blocks per multiprocessor (Flash-Next's larger down keeps 8). Every row keeps its K-blocks in the same lanes and order. NemoChonk-Nano decode `-sm tensor` 101.9-102.2 -> 102.8-102.9 t/s, `-sm layer` 75.1 -> 76.4. | bit-identical; `GGML_CUDA_MOE_RED_RPB=0` (previous rule; 2 / 4 / 8 force a value) |
| 0039 | **NemoChonk: GDN front and tail folds at MTP verify width (2-4 tokens)**<br>0033's GDN front (q / k l2 norms, scale, the q, value and gate pads) and tail (gated SiLU, RMS norm, norm weight, Q8_1 for the output projection) kernels take the token as a grid dimension, so a 2-4 token verify pass runs them as one launch each instead of 5 launches each per GDN layer (256 fewer launches per verify pass). Per-row arithmetic unchanged; the tail's Q8_1 rows follow quantize_q8_1's multi-column layout. NemoChonk-Nano `-sm tensor` + MTP n-max 3 138.8 -> 144.4 t/s (+4.0 %), n-max 1 114.6 -> 120.2, `-ts 5,6` + MTP 114.3 -> 118.4. | bit-identical; `GGML_CUDA_NC_GDN_VERIFY=0` (one token only) |
| 0040 | **RDNA4: Q8_0 row concat at MTP verify width (2-4 tokens)**<br>On RDNA4 the dense row concat (several matmuls over one activation in one launch) took Q6_K only at 2-4 tokens; NemoChonk's GDN projections are Q8_0, so a verify pass ran them as separate launches. A Q8_0 row's dot product on RDNA4 does not depend on the launch's row count or rows per block, so the Q6_K rule carries over (segments a multiple of 4 rows, each with its own column stride). NemoChonk-Nano `-sm tensor` + MTP n-max 3 144.5 -> 148.5 t/s (+2.7 %), n-max 1 -> 125.5, `-ts 5,6` + MTP 118.4 -> 121.1. | bit-identical; `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_RDNA4_Q8=0` |
| 0041 | **NemoChonk: wg / alpha / beta gate and beta epilogue and q / k / v concat elision at MTP verify width (2-4 tokens)**<br>0033's two one-token folds of the row concat (the gate / beta epilogue on {wg, alpha, beta} and q / k / v written straight into their concat) at 2-4 tokens, Q8_0, K < 4096: the epilogue takes 1..T columns (dt and ssm_a are per head, so each column takes the one-token expression), and each q / k / v segment writes its rows at the concat's column stride. The graph expands the q / k / v concats right after wv, ahead of the replay path's conv-state gathers, so the elision also fires at one token under recurrent rollback (node order only). -4 launches per GDN layer per verify pass. NemoChonk-Nano `-sm tensor` + MTP n-max 3 148.3-148.9 -> 151.0-151.9 t/s (+2.0 %), n-max 1 125.5 -> 128.1, n-max 2 148.5 -> 152.0. | bit-identical; `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS=0` (one token only) |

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
  and dense Q8_0 off. Same output here, but on this configuration (`-ub 4096`, host experts) the routed one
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
on top of it. Unsloth `Inkling-2-Mini-UD-Q8_K_XL.gguf`, 2x R9700
`-sm tensor`, measured on r547 + 27 (r551 changes the output and raises PP, see *Validation*), llama-server `-fa on -ub 2048 -b 2048 -c 135168`, `bench/llbench.py` (2048 new tokens, 256
generated) at each depth; DSpark = `dspark-Inkling-2-Mini-Q8_0.gguf` with draft n-max 2 (t/s):

| depth | PP | TG | PP, DSpark | TG, DSpark |
|---|---|---|---|---|
| 0 | 2575 | 53.9 | 2395 | 92.4 |
| 8K | 2362 | 52.9 | 2214 | 89.2 |
| 16K | 2206 | 52.2 | 2049 | 91.5 |
| 32K | 1914 | 51.0 | 1794 | 90.2 |
| 64K | 1505 | 48.6 | 1417 | 83.4 |
| 128K | 1063 | 44.6 | 1024 | 69.8 |

0012's 64-column FA tile is not bit-identical to the release's 8-column tile (KLD 0.0020 on gfx1100, 0.0031 on
gfx1201); everything else in 0010 and 0012 is.

## Qwen4-35B-A3B

Qwen4 support is the release's (block 0301, upstream llama.cpp PR #33626). 0017 and 0018 are Qwen4 decode work
(0016 helps it too), 0015 its checkpoint cost. `Qwen4-35B-A3B-Q4_K_M.gguf` (BF16 hc), 2x R9700 `-sm tensor`, r547 + 27,
`llama-cli -fa on -c 32768`, 256 greedy tokens: decode 128.3 t/s after a short prompt and 118.6 at a 22K prompt; with
the MTP head 166.3 and 158.1.

## Mistral NemoChonk-Nano

NemoChonk support is upstream llama.cpp's, carried by the release since its move to upstream `6a72ead81` (our cherry-picked copies are dropped); 0029-0041 are ours. Unsloth `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`, 2x R9700, llama-server `-fa on -c 81920 -ub 2048 -b 2048`, `bench/llbench.py` (2048 new tokens, 256 generated) at each depth; MTP = `--spec-type draft-mtp -md mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --spec-draft-n-max 3` (PP / TG, t/s):

| depth | `-sm layer` + MTP | `-sm tensor` + MTP | `-sm tensor` |
|---|---|---|---|
| 0 | 3196 / 114.5 | 4241 / 152.7 | 4615 / 89.9 |
| 8K | 2874 / 88.3 | 3837 / 115.1 | 4092 / 88.4 |
| 32K | 2263 / 86.4 | 2832 / 116.8 | 3004 / 84.1 |
| 64K | 1806 / 71.4 | 2138 / 91.9 | 2353 / 79.2 |

`-sm layer` without MTP decodes 70 t/s at depth 0. The table was measured on r578 + 36 (0001-0033 of this numbering); 0034-0041 add about 8 % decode and 14 % MTP decode at depth 0 (`-sm tensor` 95 -> 103 t/s, `-sm tensor` + MTP n-max 3 131-134 -> 151-152 t/s; see the patch rows), not yet re-measured with `bench/llbench.py`. With MTP (and MTP + `ngram-mod`) the greedy text equals the text without it in each split mode. `-sm tensor` against `-sm layer`: full-logit KLD 0.0015, same top token 98.2 % (wikitext, 4 x 2048), the size of the release-vs-upstream difference on this model; `-ts 5,6` gives the same. A slot saved under one split mode restores under the other (byte-identical re-save). With `ngram-mod` and no model drafter (rollback window 0) every draft takes the server's checkpoint path, which is not exact for NemoChonk in either split mode.

## Validation (r586 + 41, 2026-12-22)

- Rebased from r578 onto r586, which moves to upstream `6a72ead81` (was `c4b6890f8`). The release now carries
  upstream's NemoChonk support, so our cherry-picked copies (the former 0031-0033) are dropped and the former 0034-0036
  are now 0031-0033. Conflicts in llama-bench's usage text, llama-context's input setup, the MMQ q2_K vec-dot (removed
  upstream), inkling2's SWA inputs and the architecture test list were resolved by hand; four places where the release
  changed code our patches use (the MMQ Q8_1 layout helper's new signature, the ubatch embedding tensor, the server's
  slot preemption checkpoint index, the MTP stash row width) were fixed inside the patches they belong to.
- NemoChonk: every check gives the result of the same 40 patches on r578 (MTP text and draft acceptance at n-max 1 / 2 / 3, greedy text and
  top-20 log-probabilities under `-sm tensor` and `-sm layer`, the ~30K-token text); speed unchanged.
- 0034-0041 (NemoChonk / RDNA4 decode and MTP verify folds) are bit-identical, each checked on its own: greedy,
  prefill, MTP n-max 1 / 2 / 3 texts and draft acceptance, `-ts 5,6`, rollback windows 3 / 4, MTP + `ngram-mod` and
  the top-20 log-probabilities of every decoded position (256 tokens, two prompts) identical with and without it; the
  production model's hashes and KLD are the same with and without them.
- Production model: the output moves with the new release base. The stock r586 build cannot load this configuration
  on our 59 GB host (its expert loaders pin the 57.6 GiB expert set in RAM), so the move was traced on models stock runs:
  stock r578 -> stock r586 moves the hyper-connection test models' texts, and Qwen4-35B-A3B's long-prompt text equals
  stock r586 exactly; the release notes for the new base also report a 2-device Flash-Next text change. New
  references: greedy `d7a351727c4d` (157.8 t/s), the 4.4K prompt set `48c8dc8d1949`, mid prefill `1997f40e8a3c`, depth
  texts `8bb1a8df2fa9` / `1eef80d2cd8b`, 256K needle 6,358; full-logit KLD 0.008292 against r578 + 30 (same top token
  97.25 %, PPL 2.5507 vs 2.5557); 0 faults. Qwen4-35B-A3B (Q4_K_M): short / MTP `883dd2a237df`, long / long MTP
  `8474808ebf1b`.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini plain and DSpark): PASS (0 problems, 0 warnings), with the hyper-connection test
  models' references moved to the r586 texts.
- Stress (2 h, 2026-12-22): one-GPU production configuration, then 2-GPU `-sm tensor` all-VRAM, pipelined `-sm layer`
  and the 2-GPU production configuration, 30 min each: 0 faults; every round of a session gives the same greedy hash
  (the production configuration's is the r586 greedy reference), and the needle answer is 6,358. Cold and seeded
  heat-map starts give the production greedy and 4.4K prompt-set references, 0 faults.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `8e527475af45`.

### r578 + 36 (2026-12-21)

- 0036 (NemoChonk GDN decode folds) is bit-identical: the top-20 log-probabilities of every position of two 256-token
  greedy decodes are identical to r578 + 35 under `-sm tensor` and `-sm layer`; NemoChonk greedy text, the 2K-prefill
  text, tensor + MTP, tensor + MTP + `ngram-mod`, `-ts 5,6` + MTP and rollback windows 3 / 4 give the r578 + 35 hashes;
  0 faults.  Each of the four folds fires (one-time logs) and has its own switch.
- Production model: no 0036 path fires.  Greedy, the 4.4K prompt set, mid prefill, both depth texts and the 256K
  needle (6,358) give the r578 + 30 hashes; full-logit KLD 0.000000 against r578 + 30; 0 faults.  Qwen4-35B-A3B
  (Q4_K_M): the r578 + 28 hashes.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini plain and DSpark): PASS (0 problems, 0 warnings).  No stress run.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `3a5911b85c67`.

### r578 + 35 (2026-12-20)

- 0035 (NemoChonk hyper-connection mixer on a tiny-K F32 kernel, write and read fused) is bit-identical to the
  release's hipBLASLt path: with `GGML_CUDA_TINY_K_MM=2` the server compared 316,050 (`-sm tensor`) and 158,025
  (`-sm layer`) matmuls of decode and a 2K prefill against BLAS, 0 differ. NemoChonk greedy text, the 2K-prefill text,
  tensor + MTP, tensor + MTP + `ngram-mod` and `-ts 5,6` + MTP give the r578 + 34 hashes; KLD against `-sm layer`
  unchanged (0.0015, the same statistics); `-sm layer` KLD 0.000000 against r578 + 34; 0 faults.
- Production model: the kernel does not fire (0 launches). Greedy, the 4.4K prompt set, mid prefill, both depth texts
  and the 256K needle (6,358) give the r578 + 30 hashes; full-logit KLD 0.000000 against r578 + 30; 0 faults.
  Qwen4-35B-A3B (Q4_K_M): the r578 + 28 hashes.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini plain and DSpark): PASS (0 problems, 0 warnings). No stress run.
- With `ROCBLAS_USE_HIPBLASLT=0` the release's rocBLAS sgemm leaves output columns from 2^22 on unwritten at
  NemoChonk's 2K-prefill hyper-connection shape (6,279,168 columns), so without 0035 the prefill text is wrong there;
  0035 handles these shapes itself and gives the hipBLASLt text.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `b88b56417171`.

### r578 + 34, 0034 with MTP (2026-12-20)

- 0034 now also covers NemoChonk recurrent rollback and MTP under `-sm tensor` and splits its shared expert (see the
  NemoChonk section): tensor + MTP n2 / n3 / n4 and MTP + `ngram-mod` n-max 7 give the no-draft text; rollback windows
  3 / 4 / 8 (8 clamped to 4) give the plain text; `-ts 5,6` + MTP = `-ts 5,6`; slot save / restore byte-identical and
  portable between split modes; KLD against `-sm layer` 0.0015 (unchanged by the shared expert split); `-sm layer`
  output unchanged.
- Production model: greedy, the 4.4K prompt set, mid prefill, both depth texts and the 256K needle (6,358) give the
  r578 + 30 hashes; full-logit KLD 0.000000 (100 % same top token) against r578 + 30; 0 faults. Qwen4-35B-A3B (Q4_K_M): the r578 + 28 hashes.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini plain and DSpark): PASS (0 problems, 0 warnings). Performance section: r578 + 28 (the production model's
  graphs do not change). No stress run.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `81cc0b92fdeb`.

### r578 + 34, first 0034 (2026-12-20)

- r578 + 30 plus 0031-0033 (upstream's NemoChonk commits, cherry-picked) and 0034 (NemoChonk `-sm tensor`):
  NemoChonk-Nano `-sm tensor` decode 74.7-75.3 t/s against 59.1-60.3 with `-sm layer` (same binary; the `-sm layer`
  text is unchanged); KLD against `-sm layer` 0.0015, same top token 98.1 % (`-ts 5,6`: 0.0016 / 98.5 %).
- Production model: greedy, the 4.4K prompt set, mid prefill, both depth texts and the 256K needle (6,358) give the
  r578 + 30 hashes; full-logit KLD 0.000000 (PPL 2.555718) against r578 + 30; 0 faults. Qwen4-35B-A3B (Q4_K_M): the r578 + 28 hashes.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini plain and DSpark): PASS (0 problems, 0 warnings). Performance section: r578 + 28 (the production model's
  graphs do not change). No stress run.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `b1de9253f86d`.

### r578 + 30 (2026-12-20)

- r578 + 29 plus 0030: the graph token count skips hyper-connection stream mixes (constant weights with K <= 16) and
  takes a later count only where it is proven, in the CUDA graph path and in the scheduler's staging width alike.
  Mistral NemoChonk decode (upstream's model commits ported): every one-token graph had been counted as n_embd tokens
  and never captured; now captured and replayed, +4.7 % (60.2 vs 57.5 t/s, same text).
- Production model: greedy, the 4.4K prompt set, mid prefill, both depth texts and the 256K needle (6,358) give the
  r578 + 29 hashes; full-logit KLD 0.000000 (PPL 2.555718) against r578 + 29; 0 faults. With `GGML_CUDA_GRAPH_TRACE=1` the new
  counters read 0 on both GPUs and in the scheduler (no production graph meets such a matmul), and the captured
  widths are the same as r578 + 29. Qwen4-35B-A3B (Q4_K_M): the r578 + 28 hashes.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini plain and DSpark): PASS (0 problems, 0 warnings). Performance section: r578 + 28 (the production model's
  graphs do not change). No stress run.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `a6ed1f78d4f6`.

### r578 + 29 (2026-12-20)

- r578 + 28 plus 0029: the GDN conv claim follows the one-token fold rule, so a chain the release's decode fold
  cannot take keeps upstream's conv-state fusion (Mistral NemoChonk decode +1.4 % with upstream's model commits
  ported, same text).
- Production model: greedy, the 4.4K prompt set, mid prefill, both depth texts and the 256K needle (6,358) give the
  r578 + 28 hashes; full-logit KLD 0.000000 against r578 + 28 (same top token 100 %); 0 faults. Qwen4-35B-A3B
  (Q4_K_M): the r578 + 28 hashes.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini plain and DSpark): every reference hash, 0 faults. Performance section: r578 + 28
  (the production model's graphs do not change). No stress run.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `d9317e33cd52`.

### r578 + 28 (2026-12-19)

- Rebased from r566 onto r578 (same upstream `c4b6890f8`). r574 reworked the expert cache's take-over promises (a
  lock-free pending-promise count, a locked table lookup, promises consumed only when both fused lanes commit);
  0001 and 0007 were adapted to it: our mmap tier now clears and makes promises through the release's setter, the
  in-place-miss check runs after the release's repair, and the mmap staging branch zeroes the r573 padding tail.
  The other 26 patches apply unchanged.
- Production model: greedy, the 4.4K prompt set, mid prefill, both depth texts and the 256K needle (6,358) give the
  r566 + 28 hashes; full-logit KLD 0.000000 against r566 + 28 (same top token 100 %); 0 faults; no host-staged peer
  copies, no re-filled skipped copies, no in-place misses in the log.
- Qwen4-35B-A3B (Q4_K_M) long-prompt output moves with r578; the stock r578 build gives the same hash. Short prompts
  and MTP are unchanged.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini plain and DSpark): every reference hash, 0 faults. Depth curve: within the run-to-run
  spread of r566 + 27 (one run). No stress run.
- `deploy/Dockerfile` was not rebuilt from scratch for r578; the source it builds (release tag + `apply-all.sh` +
  `git am`, from a fresh clone) is tree `833907e0beb2`.

### r566 + 28 (2026-12-19)

- 0028 is new (the Muse Glimmer sandwich-norm fold); 0001-0027 are unchanged.
- Production model: 0028 never matches (its census logs no fused chain); greedy and the 4.4K prompt set give the
  r566 + 27 hashes; 0 faults.
- Muse-Glimmer-1.5-30B UD-Q4_K_XL on one R9700, 0028 on vs off: logits, greedy chat hashes, DFlash-2 acceptance and
  a 2K-context depth test identical. Qwen4-35B-A3B (with its MTP head) and gemma-4-26B never match; hashes unchanged.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `2f19432eae76`.

### r566 + 27 (2026-12-18)

- Rebased from r560 onto r566 (same upstream `c4b6890f8`); the 27 patches apply unchanged.
- r566 makes the DSV4 hyper-connection pre/post kernels round each multiply and add on its own (the release's "exact"
  change). That moves the production model's output: greedy, the 4.4K prompt set, mid prefill and both depth texts
  give new hashes; the 256K needle is still 6,358; full-logit KLD 0.0108 against r560 + 27 (same top token 96.9 %,
  PPL 2.5557 vs 2.5522 +/- 0.04); 0 faults. The same 27 patches on r565 reproduce every r560 + 27 hash, so the move
  is r566's, not the rebase's.
- Qwen4-35B-A3B (Q4_K_M) changes output with r566 as well; the stock r566 build moves the same way (its long-prompt
  hash equals ours).
- Inkling-2-Mini (plain and DSpark) equals r560 + 27. Validation suites (7-model comparison against the stock release,
  one-GPU production configuration, `-sm layer` and `-sm tensor`): 0 faults; only the hyper-connection models' hashes
  differ. Depth curve: within the run-to-run spread of r560 + 27 (one run each). No stress run.
- `deploy/Dockerfile` was not rebuilt from scratch for r566; the source it builds (release tag + `apply-all.sh` +
  `git am`, from a fresh clone) is tree `e3690c10974b`.

### r560 + 27 (2026-12-18)

- Rebased from r551 onto r560 (same upstream `c4b6890f8`), still 27 patches. r553 took 0011's int32 accumulator bias
  for RDNA4; 0011 keeps it on RDNA3 too. Since r557 the routed MMB launcher passes its destination to the ids helper
  so that skipped expert slots are zeroed; 0012 keeps that, which leaves its multi-warp ids helper unused.
- Production model in the deploy configuration: greedy, the 4.4K prompt set, mid prefill, both depth texts and the
  256K needle (6,358) equal r551 + 27; full-logit KLD 0.000000 against r551 + 27 (same top token 99.992 %); 0 faults.
  Depth curve: decode equal; prompt processing 2-5 % lower at 0-128K and equal at 192K / 240K (one run each, about
  the run-to-run spread).
- Qwen4-35B-A3B and Qwen3-30B-A3B (Q4_K_M) change output: r555 made the f16 routed-expert GEMM for Q4_K / Q5_K / Q6_K
  opt-in again. With `GGML_CUDA_MOE_KQ_F16=1` the r551 hashes return, and the stock r560 build moves the same way.
- Inkling-2-Mini (plain and DSpark) equals r551 + 27. Validation suites (7-model comparison against the stock
  release, one-GPU production configuration, `-sm layer` and `-sm tensor`): 0 faults; only the Q4_K_M hashes above
  differ. No stress run.
- `deploy/Dockerfile` built from scratch gives tree `ac3f3cb05f64`, and that image gives the production greedy and
  4.4K prompt set hashes at the same speed.

### r551 + 27 (2026-12-18)

- Rebased from r547 onto r551 (same upstream `c4b6890f8`). The former 0027 (meta: the last subgraph ends before
  trailing host views) is dropped: since r548 the meta device no longer skips host views when it cuts subgraphs,
  and Inkling-2-Mini with a DSpark drafter runs under `-sm tensor` without it. 0003's dual-output MMVQ pairing takes
  r550's concurrent-branch rule, and 0012's MMB wrappers drop r549's FP8 activation cache entry for the tensor they
  write. 0027 is new.
- Follow-ups (folded into 0012 and 0027): the restore fix and the compact-skip above, and the branch-stream guard on
  0012's controller batch. Production model hashes, the needle and the Qwen4 hashes unchanged; request times on a
  128K / 240K cached prefix equal (this model has no derived indexer pool).
- Production model in the deploy configuration: greedy, the 4.4K prompt set, mid prefill, both depth texts, the
  256K needle (6,358) and the Qwen4-35B-A3B hashes equal r547 + 27; full-logit KLD 0.000000 against r547 + 27 (same
  top token 99.992 %); 0 faults. Decode equal within noise; prompt processing at 128K / 192K / 240K depth +9 % / +9 %
  / +11 % against r547 + 27, mostly 0027.
- Inkling-2-Mini (`-sm tensor`, UD-Q8_K_XL): r548's reduce placement changes the output, KLD 0.0022 against
  r547 + 27 (same top token 98.3 %, perplexity within 0.03 %); prompt processing +9-27 %.
- Validation suites (7-model comparison against the stock release, one-GPU production configuration, `-sm layer`
  and `-sm tensor`, Inkling-2-Mini with the new reference): 0 problems, 0 faults. No stress run.

### r547 + 27 (2026-12-17)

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
