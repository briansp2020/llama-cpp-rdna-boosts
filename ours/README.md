# ours: our production stack on top of the current rdna-boosts release (r400)

This branch holds the patch series we run on top of the latest rdna-boosts release: 2x Radeon AI PRO R9700,
ROCm 10.2, Qwen3.8-Flash-Next UD-IQ4_XS with `-sm tensor` and `--host-experts mmap`. Since r368 it also runs
Inkling-2-Mini (see *Inkling-2-Mini* below). It is regenerated for each
release, and patches the release has taken are dropped. It is not a PR. Everything else on this branch is the
release as published; only `ours/` is added.

**Base:** `v18-81a22ceb7-r400` (upstream llama.cpp `81a22ceb7` + this repo's release).

```
git checkout 81a22ceb7
bash <path-to-this-repo>/scripts/apply-all.sh .     # the r400 release, branch rdna-boosts
git am <path-to-this-repo>/ours/*.patch              # 51 patches (0001-0051)
```

Result: tree `6ede67c6b9b7`. This is our production build from 2026-12-02 (r400).

Also in `ours/`: `bench/llbench.py` (the benchmark below), `deploy/docker-compose.yaml` (our production
compose file, local paths replaced by `./models`) and `tools/mkhead.py` (one step of the draft-head recipe).

## Performance (r368 + 41, 2026-11-27)

Everything below is one 2x R9700 box running the production configuration (see *Reproducing it*): 256K
context, 4 slots, MTP speculative decoding (draft n-max 3), greedy requests. Measured on r368 + 41. r369-r400 and NVFP4 on MMB do not
change these; 0028, 0032, 0036, 0037, 0040 and 0042 raise prefill (1-5 % each, not re-measured here); 0044 lowers it 1.2-1.5 %; the r369 + 41 change to 0007 raises 2K-8K prefill by 7-9 % (not re-measured here, see *Validation*).

**Coding-agent depth curve.** This is our replica of the local-llm-benchmarks.dev protocol
"deterministic-prime-extend-completions-v1" (`bench/llbench.py`). At each depth D, the first D tokens of a
source-code corpus are put in the slot's cache (untimed). The request then sends those D tokens plus a fresh
2048-token section and generates 256 tokens at temperature 0 with `ignore_eos`. PP is the 2048 uncached tokens
over the time to the first token; TG is generated tokens over decode time. Each row is the mean of 2 measured
runs after 1 warm-up, one slot, one request at a time.

| depth | PP (t/s) | TTFT (s) | TG (t/s) |
|---|---|---|---|
| 0 | 2285 | 0.90 | 130 |
| 8K | 2669 | 0.77 | 133 |
| 16K | 2641 | 0.78 | 137 |
| 24K | 2622 | 0.78 | 151 |
| 32K | 2469 | 0.83 | 148 |
| 40K | 2450 | 0.84 | 148 |
| 48K | 2476 | 0.83 | 134 |
| 56K | 2391 | 0.86 | 152 |
| 64K | 2436 | 0.84 | 151 |
| 128K | 2264 | 0.90 | 139 |
| 192K | 2111 | 0.97 | 126 |
| 240K | 2023 | 1.01 | 126 |

TG is MTP-assisted, so it moves with draft acceptance (54-100 % of drafted tokens accepted per run on this corpus) more than
with depth: single runs at the same depth range from 120 to 156 t/s. The site's own runner is not public; ours
differs in three ways: it uses llama-server's native `/completion` with token-id prompts (not
`/v1/completions`), it sets `ignore_eos`, and the corpus is this repository's source files.

**Other measurements on the same server:**

| | |
|---|---|
| one 31.5K-token prompt, cold | 3,744 t/s prefill (8.4 s) |
| one 150K-token prompt, cold | 3,150-3,510 t/s prefill (43-48 s; varies between runs), then 125 t/s decode |
| one 259.6K-token prompt (a needle question over the whole context) | 3,372 t/s prefill (77 s), then 125 t/s decode |
| one 4.4K-token prompt | 2,884 t/s prefill, 155 t/s decode |
| greedy 512-token answer, short prompt | 131-153 t/s |
| agent turn (append a tool result to a long conversation, short answer) | 777 ms median, 432 ms of it prompt |
| two short requests at once | 114 + 113 t/s (one alone: 125 t/s) |
| two ~100K-token prompts at once | both done in 66 s (1,571-1,615 t/s prefill each) |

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

- **0001** is everything outside `moe-expert-cache.cu`.
- **0002** is our `--host-experts mmap` expert cache. The release's `moe-expert-cache.cu` stays as released.
  Our code lives in two included files, `moe-expert-tier.inc` and `moe-expert-tier-state.inc`, and runs only for
  sparse (mmap) tables. Pool and pinned tables run the release's own code. The tier code covers the RAM tier, the
  pin budget, KV lending, the fill fence, batched admissions and the device remap for sparse tables.
- **0003-0051** are one feature each, in the order they were added. Since r383 a feature that
  grew over several patches is one patch (r382's 56 became 38), and the test-only verify switches are gone.
- A fix to one of our patches goes into that patch, not into a new one. A later patch that touches an earlier
  one's code adds a feature of its own, with its own switch.
- Every behaviour change has an environment switch. The table gives the value that turns it off (or the opt-in).
  Patches marked bit-identical give the same output on or off.

## Patches

| | what | switch (off) |
|---|---|---|
| 0001 | everything outside `moe-expert-cache.cu`: scheduler, server, MoE / GDN / shared-expert fusions, dedup, slab allocator, the KV lending hooks in llama, the checkpoint pool (`common_state_data`, pages touched by the pool thread), and the RDNA2 rows-abreast K loop in our MoE kernel. Our strided-upload fallback uses the release's host stream (`ggml_cuda_host_stream()`) | per feature; `GGML_CUDA_MOE_ROWS_ABREAST=0` |
| 0002 | the mmap expert-cache tier: the code in `moe-expert-tier.inc` / `moe-expert-tier-state.inc` (its namespace-scope env flags are initialised by named functions, not lambdas: clang can give lambdas in different reopened anonymous namespaces of one TU the same symbol, so one flag would read another's variable) and the hooks by which the release's `moe-expert-cache.cu` calls it for sparse tables. Also: the device remap and the tier remap predicate refuse a table whose fill failed; identity (fully resident) tables are served in place above the band (warn-once `MOE_INPLACE_MISS` tripwire); a table counts as pool-backed only when the pool was requested; the release's fused prefill and take-over promise work with tier tables (gate/up lanes with different remaps count as mixed) | per feature; `MOE_EXPERT_PREFILL_IN_PLACE=0`, `GGML_MOE_POOL_TABLE_REQ=0` |
| 0003 | layer split with pipeline parallelism overlaps the devices on ROCm: prompt ubatches rebuild their graph, and host inputs go through a pinned per-(backend, copy) ring uploaded on the split's stream; opt-in `LLAMA_KV_N_PAD_PREFILL_POW2=1` | `LLAMA_PP_PREFILL_NO_REUSE=0`, `GGML_SCHED_INPUT_STAGE=0` |
| 0004 | the dual-output mmvq fusion skips weights that live in a compute buffer | `GGML_CUDA_FUSION_CHECK_LEAVES=0` |
| 0005 | CUDA graph eviction counts active time only (idle gaps capped at 1 s); the looked-up graph is never evicted | - |
| 0006 | qwen4exp: PLE page hints (`MADV_WILLNEED`) only when a `mincore` sample says the table is cold (~13 ms per 4096-token ubatch) | `LLAMA_PLE_ADVISE=1` (always advise) |
| 0007 | multi-device: `alloc_splits` does not drain before re-pointing a graph when no buffer grows; with `-sm tensor` it drains right after the re-point instead (2K-8K prefill +7-9 %, 34K without its slow mode, decode unchanged), with `-sm layer` not at all (the devices overlap ubatches) | `GGML_SCHED_DEFER_ALLOC_SYNC=0` (upstream drain), `=1` (no drain), `=2` (drain after the re-point) |
| 0008 | `-sm tensor`: graph inputs in pinned memory (the meta device's first child host buffer type), uploaded asynchronously per device; host compute buffers kept across the drop | `LLAMA_META_HOST_BUFT=0`, `GGML_SCHED_ASYNC_USER_INPUT=0`, `GGML_GALLOC_DROP_HOST=1` |
| 0009 | meta: the split-input copy of a split host weight is sized at the largest device slice, not the whole tensor | `GGML_META_SLICE_ALLOC=0` |
| 0010 | moe cache: a device-remap call does not re-batch a sibling already taken over in the same round | `GGML_MOE_DEVREMAP_REBATCH=1` |
| 0011 | qwen4exp qsa3: the packs read the Q8_0 cache views directly (one-copy Q8_0 -> F16 packs as the fallback); the gate copy runs before attention on prefill-sized graphs | `LLAMA_QSA3_PACK_Q8=0`, `LLAMA_QSA3_DIRECT_F16=0`, `LLAMA_GATE_EARLY=0` |
| 0012 | `-sm tensor` ubatch overlap: asynchronous graph-input views, asynchronous CPU-split output upload, deferred input wait | `GGML_SCHED_ASYNC_INPUT_VIEWS=0`, `GGML_SCHED_ASYNC_CPU_OUT=0`, `LLAMA_DEFER_INPUT_WAIT=0` |
| 0013 | decode MoE gate+up+GLU fusion also when the GLU output overlaps only the unfilled weight copy | `GGML_MOE_FUSE_COPY_ALIAS=0` |
| 0014 | moe cache: the release's in-place prefill stands down when a sparse table exists (only reachable with a GTT arena and mixed tables; inert on discrete GPUs) | - |
| 0015 | KV segment: under `GGML_MOE_KV_LEND=1`, the lent KV rows past the context in use are an expert-cache tier below the arena (heat-seeded, then demand-filled from the RAM tier); every device lends its own K/V slices under `-sm tensor`. One take-back per request (the server hints the prompt length; the hint returns to 0 when idle) instead of stepwise takes during long prefills; small prefill ubatches (decode band < n < 512) read non-resident experts from their KV copies; per-source counters in the tier report | opt-in `GGML_MOE_KV_SEG=1`; `GGML_MOE_KV_SEG_TAKE1=0`, `GGML_MOE_KV_SEG_PF=0` |
| 0016 | the mmap tier's heat map: opened in `--host-experts mmap` mode; the persisted-heat seed of a sparse table fills through the tier code (a pinned staging copy, not a pageable copy from the mapping); the staged fill at sizing takes the hottest experts; the release's arena settle skips layers that hold an mmap-tier table (re-sizing such a layer would free the table and turn the RAM tier off) | `LLAMA_MMAP_HEAT_OPEN=0`, `GGML_MOE_STAGE_HEAT_RANK=0`, `GGML_MOE_SETTLE_SPARSE=1` (release behaviour) |
| 0017 | the Q8_1 copy of a layer's input is carried across the routed-MoE graph split, so the routed experts do not quantize it again; bit-identical | `GGML_CUDA_Q8_1_CARRY=0` |
| 0018 | server: when the last prompt chunk is the checkpoint tail and has the verify width (draft n_max + 1), all its rows are outputs, so the first verify reuses the tail's graph (agent-style 2K extensions -3.4 % time) | `LLAMA_CKPT_TAIL_OUTPUTS=0` |
| 0019 | mmvq: the dense gate/up + GLU fusion at the verify width (2-8 tokens, RDNA4), the launch also publishing the down projection's Q8_1 input; the shared expert's 3 launches per layer become 1; bit-identical | `GGML_CUDA_DENSE_GLU_VERIFY=0` |
| 0020 | mmvq-moe (RDNA4): rows per block 8 (8-10 K-blocks) or 4 (11-15) where 2-row blocks leave the last pass partly idle; the Q5_0 MoE down at K 320 goes 48 -> 34 us at 4 tokens; output changes at rounding level (KLD ~0) | `GGML_CUDA_MOE_RPB_K=0` |
| 0021 | hyperconn: hc_combine_norm also writes the Q8_1 MMQ activation of its dense consumer, so that matmul skips its own quantize (prefill, 64+ tokens); 31.5k prefill +1.9 %, 259.6k needle +1.4 %; bit-identical | `GGML_CUDA_HC_CN_MMQ_Q8=0` |
| 0022 | llama-batch: ubatch data blocks that no ubatch references any more are reused instead of freshly allocated (capped at 256 MiB, `LLAMA_UBATCH_REUSE_MIB`), so the MTP draft no longer zero-fills and page-faults ~100 MiB of state rows after every long prompt; server-thread page faults -92 %, 4.2k-token request -20..27 ms; output unchanged | `LLAMA_UBATCH_REUSE=0` |
| 0023 | meta (tensor split): cheaper split-state misses -- lean source states, states derived between the allocation and compute lookups, and a walk pruned per buffer; agent-turn prompt time -10 %, outputs identical | `GGML_META_SS_LEAN=0`, `GGML_META_SS_DERIVE=0`, `GGML_META_SS_PRUNE_XBUF=0` |
| 0024 | checkpoint and state copies: a checkpoint's state copy is queued before the next batch and finished after it, so the host-side copy overlaps GPU work (agent turns -11..-12 ms); a state copy larger than the pinned stage (`LLAMA_STATE_ASYNC_MAX_MIB`, 256) runs the batched copy in rounds of the stage size instead of tensor by tensor through pageable memory (350 MiB prompt-cache save 52-68 -> 20-37 ms, its load -26..-32 ms); a fresh large prompt-cache buffer (64 MiB or more) gets n/16 of extra capacity, so the next saves of a growing conversation reuse it (120-130K-token agent-turn saves 0.33-0.37 s -> 0.12-0.13 s). Same bytes | `LLAMA_CKPT_ASYNC=0`, `LLAMA_STATE_ASYNC_ROUNDS=0`, `LLAMA_SERVER_CACHE_SLACK=0` |
| 0025 | cuda: queued (async) row-block reads without one copy per row. The device that allocated the pinned destination copies 2-D; another device gathers the rows on the device, copies each 16 MiB chunk once and scatters it from a stream callback. Since r364 these reads were one copy per row, which under `-sm tensor` made a ~2 GB agent prompt-cache save take 17-20 s; now 0.17-0.38 s | `GGML_CUDA_ROWS_ASYNC_GATHER=0` |
| 0026 | cuda: GDN -- a prefill ubatch holding several sequences with snapshot slots (MTP) takes the chunked prefix + sequential tail per sequence, as a single sequence does, instead of the whole sequential kernel; two concurrent fresh prefills -2.5 to -3.5 % wall, single requests unchanged | `GGML_CUDA_GDN_MULTISEQ_TAIL=0` |
| 0027 | mmb: NVFP4 weights take MMB instead of MMQ on RDNA4, dense and routed (the release enables the routed path only with `GGML_CUDA_MMB_ROUTED=1`). Builds on the release's NVFP4 MMB dequant (rdna-boosts PR #379). Qwen3.8-27B NVFP4 prefill +30-37 %, Inkling-2-Mini +17-37 % (llama-bench pp512/pp2048), decode unchanged; output differs at rounding level (KLD 0.0005 / 0.0020). Other GPUs and other weight types are unchanged | `GGML_CUDA_MMB_NVFP4=0` |
| 0028 | mmq: the RDNA4 routed compact kernel takes Q5_0 expert tables with the IQ4_NL bands, so prefill reads experts in place instead of gathering the whole table per layer, and skips work that is never written: warps whose rows are all past the tile's live rows, WMMA column groups with no live column (a copy of the loop per live count) and a second K half entirely past the row length (routed MMQ -27 % per launch, prefill +2-3.5 %); bit-identical | `GGML_MMQ_Q5_0_COMPACT=0`, `GGML_CUDA_MMQ_DEADSKIP=0` |
| 0029 | mmb: MXFP4 dequant with the E2M1 table in registers (the NVFP4 recipe of 0027). An E8M0 x E2M1 product is exact in BF16, so bit-identical (as rdna-boosts PR #395) | `GGML_CUDA_MMB_FP4_PERM=0` |
| 0030 | cuda: the gfx1201 grid stall pad (one extra block at multiples of 256) is applied on RDNA4 only by default; on gfx1100 the extra block can cost a whole tail round (gemma4 decode +2.2 % on a 7900 XTX). Launch shapes only, bit-identical (as PR #397) | `GGML_CUDA_GRID_STALL_PAD=1` (every arch, the old default), `=0` (nowhere) |
| 0031 | cuda: three gemma4 decode fusions (as PR #396): at one token the MoE down + weighted-reduction fold reads a per-expert down scale (`ffn_down_exps_s`) through the expert ids, instead of REPEAT + GET_ROWS + an unfused reduction; the Q / K norm+rope pair looks past a plain RMS_NORM (the V norm) between the two chains, so it also forms on the sliding-window layers; the three chained RMS norms at the end of each layer, with the layer-scale MUL, run in one launch. gemma-4-26B-A4B MXFP4 decode +2.1 % and +3.7 % on a 7900 XTX; bit-identical | `GGML_CUDA_MWR_SCALE_IDS=0`, opt-in `GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=1` (since r400), `GGML_CUDA_FUSE_NORM3=0` |
| 0032 | moe cache: prefill staging -- the prefill prefetch's staging buffer is released right after its last reader, so the RAM-tier fill for the next layer starts a layer earlier (pre-MoE stalls 570 -> 83 ms per GPU at 26K, prefill 8K +2.4 %, the first cold request +20 %); at prefill widths one layer's routed host-expert tables share one graph split, so the gate and up run in one graph_compute and the MMQ gate/up pair fusion can fire in prefill; an unused successor expert is staged only up to the MMQ tail pad (512 bytes), not whole (8 x ~386-token prompts +5 %). Bit-identical | `GGML_MOE_PF_EARLY=0`, `GGML_SCHED_MOE_LAYER_SPLIT_PF=0`, `GGML_MOE_PF_TRIM_SUCC=0` |
| 0033 | cuda: three more gemma4 decode fusions at one token (as PR #402): the attention tail (post-attention norm + residual, router input norm and the two FFN input norms with their Q8_1 rows) in one launch instead of five; the V path (the plain V RMS_NORM deferred behind the Q chain so V, K and Q run as one row-concat GEMV, the V norm in the Q / K norm+rope launch); the next layer's input norm (+ Q8_1) in the rms_norm3 launch of 0031; bit-identical | `GGML_CUDA_FUSE_NORM_HUB=0`, `GGML_CUDA_QK_DEFER_PLAIN=0`, `GGML_CUDA_QK_PAIR_VNORM=0`, `GGML_CUDA_FUSE_NORM4=0` |
| 0034 | cuda: one-token GLU -> Q8_1 with the exact bytes of quantize_q8_1: the expert down input on RDNA3_0, the dense gate/up + GLU (gemma4's shared MLP) down input on RDNA3_0 and RDNA4, and gemma4's merged expert gate_up weight through the fused MoE gate/up + GLU kernel (two row views of the same weight); bit-identical. 0031, 0033 and 0034: gemma-4-26B-A4B decode +12 % on a 7900 XTX, +9.9 % on an R9700 | `GGML_CUDA_GLU_Q8_1_MOE_RDNA3=0`, `GGML_CUDA_DENSE_GLU_Q8_1TOK=0`, `GGML_CUDA_MOE_MERGED_GLU=0` |
| 0035 | cuda: on gfx1100, dense mmvq at 2-8 columns uses several rows per block for MXFP4, Q3_K, IQ3_S, IQ3_XXS, IQ2_XXS / XS / S and Q2_K too (each row keeps its thread mapping, K order and reduction). Idea from achyudh/llama.cpp 31e75fe27f; bit-identical | (none; gfx1100 rows table) |
| 0036 | mmq: on AMD WMMA (RDNA3 / RDNA4) the int32 accumulator starts at the bits of 1.5 * 2^23 and is read back as a float minus that bias, exact for these sums, replacing v_cvt_f32_i32 (which has no dual-issue form). From achyudh/llama.cpp 74404fd087; MoE prefill +1-2 %, bit-identical | (none) |
| 0037 | mmq: RDNA4 routed MoE MMQ -- gate/up tile loaders pipelined (raw fetch one K step ahead, half-K x tile, y tile prefetched, 128-bit write-back), down at I = 64 with split J and a one-shot K tail. Found with AMD Hyperloom KernelForge (bit-exact campaigns on the Flash-Next per-GPU shapes), merged by hand and reviewed. Prefill +3.6 % (63K), +2.4 % (4K), decode unchanged; bit-identical | `GGML_CUDA_DISABLE_MMQ_ROUTED=1` (the whole routed compact path) |
| 0038 | cuda: CUDA graph chunks of 1024 nodes on RDNA3_0 (gfx1100 gemma-4-26B-A4B decode tg128 +0.3 %, Qwen3-30B-A3B +1.2 %); other archs keep 512. Found with AMD Hyperloom KernelForge | `GGML_CUDA_GRAPH_CHUNK_SIZE=512` |
| 0039 | cuda: on RDNA3_0 the 1-token dense Q8_0 gate/up + GLU and the down projection run in one launch (the down blocks wait for each 32-row group of the GLU Q8_1 they read); gemma-4-26B-A4B tg128 +0.6 % on gfx1100; bit-identical. Found with AMD Hyperloom KernelForge | `GGML_CUDA_GLU_DOWN_1TOK=0` |
| 0040 | mmq: RDNA4 dense Q6_K -- the x tile one K half at a time, the next K step's raw words prefetched into registers, scales stored as float(sc) * d, a Q6_K tile config with 3 blocks per WGP. Production prefill +2.6 % at 63K, +1.6 % at 4K, decode unchanged; bit-identical. Found with AMD Hyperloom KernelForge | (none) |
| 0041 | mmvq: RDNA4 dense Q6_K at verify widths (2-8 tokens) issues the next K step's weight loads before this step's dot products and runs two rows per block; bit-identical. Found with AMD Hyperloom KernelForge | (none) |
| 0042 | mmq: RDNA4 Q8_0 -- the next K step's x words and y half held in registers across the WMMA work, one K half of the x tile in LDS, dense J=64 / J=112 tiles (with 0041: production prefill +2-2.6 %); bit-identical. Found with AMD Hyperloom KernelForge | (none) |
| 0043 | mmq: RDNA3_0 routed NVFP4 prefill -- compact tiles (one per expert and 128-column block), the next K tile prefetched into registers, a biased i32 WMMA accumulator, a half-K weight tile with 3 blocks per WGP, the per-expert NVFP4 weight scale in the epilogue; Inkling-2-Mini UD-IQ4_XS pp2048 +20.7 % on a 7900 XTX, tg unchanged; bit-identical. Found with AMD Hyperloom KernelForge | (none) |
| 0044 | cuda: the release's GDN direct conv declines when its output shares memory with x or the conv state, and the kernel's state pointer drops `__restrict__` (an in-place snapshot destination may alias it); the PLE conv gets the same guard. Under `-sm tensor` the conv output was placed over x, the 128-token tiles raced and two identical runs gave different logits (rdna-boosts issue #407). The plain chain runs instead, with the output of `GGML_CUDA_DISABLE_CONV_FUSION=1`; `-sm layer` keeps the fold. Prefill under `-sm tensor` -1.2 to -1.5 % | (none) |
| 0045 | cuda: an FP8 (E4M3) weight GEMM without a native FP8 path (all of HIP) runs cuBLAS / hipBLAS at BF16 instead of F16: the per-tensor scale comes after the GEMM, and the unscaled E4M3 values overflowed F16 (Qwen3.8-27B-NVFP4-QAD, whose attention is E4M3: NaN logits on prompts past the MMVF band) | `GGML_CUDA_CUBLAS_COMPUTE_TYPE` overrides |
| 0046 | cuda: the release's dense SWIGLU -> MMQ fold applies the NVFP4 per-tensor weight scale of the down projection in the MMQ epilogue (it was skipped: Qwen3.8-27B-NVFP4-QAD perplexity in the millions); any other scale form stands the fold down | (none) |
| 0047 | Inkling 2: the short conv fusion reads the conv state in place (the release's graph reads the past from the cell the new state is stored over, so the fusion never formed); the convs with input-dependent taps keep the unfused ops; bit-identical | `GGML_CUDA_INKLING2_CONV_IN_PLACE=0` |
| 0048 | Inkling 2: on RDNA3_0 each layer's relative-bias table (a MUL_MAT through MMVF, then the sinks subtraction) runs in one launch (MMVF took ~3 ms per prefill layer, 13.5 % of a 16K prefill); bit-identical | `GGML_CUDA_INKLING2_REL_TABLE=0` |
| 0049 | llama: the Inkling 2 relative-position bias index is written in place, from cell positions read once per stream, over up to 8 threads (it was a fresh vector of ~70M entries per ubatch at 2048 tokens and 32K context); the same values; 7900 XTX pp2048 at 16K / 32K +12 % / +11 % | (none) |
| 0050 | flash attention: on RDNA3_0 the D = 128 indexed-bias tile runs 64 columns instead of the 8-column HIP cap (upstream #33063), so each K/V tile serves 8x the queries; Inkling-2-Mini pp2048 at 16K / 32K +9 % / +49 % on a 7900 XTX. Not bit-identical (KLD 0.0020 against the 8-column tile); other archs keep the cap | `GGML_CUDA_FATTN_TILE_BIAS64=0` |
| 0051 | mmvq-moe: on RDNA3_0 a row whose 2-row block leaves the last (row, K-block) pass partly idle takes 4 or 8 rows per block (Inkling NVFP4 gate/up -> 4, down -> 8); Inkling-2-Mini tg128 +4.7 % on a 7900 XTX; bit-identical | `GGML_CUDA_MOE_RPB_PACK=0` |

## Settings that matter for this series

- `-cram 10240`: 10 GiB of RAM for the prompt cache, so two long-context agents can take turns on the
  GPU and swap their contexts through RAM instead of re-reading their prompts.
- `LLAMA_SERVER_CACHE_HUGEPAGE=0`: 4 KiB pages for the prompt-cache save buffers. With transparent huge pages in
  `madvise` defrag mode and the page cache filling RAM (the mmapped host experts), huge pages made 120-130K-token
  saves stall 2-11 s in direct compaction on our 59 GB host; with 4 KiB pages they take 0.33-0.37 s (0.12-0.13 s
  when 0024 lets them reuse a buffer).
- `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`: the release's lazy idle slots cost 4-6 % decode here; with them off, the release's idle clear-first (our former
  0029, in the release since r380) keeps long agents taking turns from re-processing their prompts.
- `LLAMA_SERVER_KV_ADMIT_RESERVE=16384`: the reply reserve per request of the release's KV admission (its default is
  n_ctx / slots = 64K at 256K and 4 slots), so two long prompts still fit side by side.
- `LLAMA_TP_FFN_EVEN=1`: the release's opt-in even FFN / shared-expert split.
- `GGML_MOE_KV_LEND=1`, `GGML_MOE_KV_SEG=1`: the KV segment (0015).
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

Since r400 Inkling-2 support is the release's (upstream llama.cpp's Inkling 2). Our r383 Inkling patch (0027) and
its RDNA4 NVFP4 MMB prefill (0044) are dropped; 0047-0051 carry part of that work over, measured on RDNA3_0. On a
7900 XTX (one GPU) r400 + 51 against the plain r400 release: tg128 47.8 -> 64.4 t/s, pp2048 2021 -> 2537,
pp2048 at 16K 1288 -> 1698, at 32K 765 -> 1295 (r383 + 45 in an earlier session on the same card: 90.1 / 3065 /
2560 / 2229). The rest of this section was measured on r368 + 42 with the dropped patch and is not re-measured on
r400.

r368 + 42: same box; `-sm tensor` over both GPUs, all weights in VRAM.

**Model.** Unsloth `unsloth/Inkling-2-Mini-GGUF`, unmodified: `Inkling-2-Mini-UD-Q8_K_XL.gguf` (sha256 `2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68`)
and, for speculative decoding, the DSpark drafter `dspark-Inkling-2-Mini-Q8_0.gguf` from the repository root
(sha256 `3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0`).

**Launch.**

```
llama-server -m Inkling-2-Mini-UD-Q8_K_XL.gguf -c 135168 -ngl 99 -sm tensor -fa on -ub 2048 -b 2048 --jinja -np 1
# with DSpark, add:
  -md dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 2
```

No environment variables were needed: that patch's Inkling settings were on by default. KV cache F16.

**Depth curve** (`bench/llbench.py`, same protocol as above, one slot):

| depth | PP (t/s) | TG (t/s) | PP with DSpark | TG with DSpark |
|---|---|---|---|---|
| 0 | 2460 | 69.9 | 2303 | 120.6 |
| 8K | 2319 | 69.3 | 2169 | 117.9 |
| 16K | 2140 | 68.1 | 1988 | 118.1 |
| 32K | 1841 | 65.9 | 1727 | 117.8 |
| 64K | 1444 | 62.4 | 1378 | 110.1 |
| 128K | 1015 | 56.2 | 985 | 90.2 |

VRAM peak 15.9 + 15.5 GB (17.5 + 17.1 GB with DSpark). With `-ub 512`, prefill is 18-27 % lower; decode is the same.
Greedy text with DSpark is not byte-identical to greedy text without it: the drafted tokens are verified in one batch,
which rounds differently from one token at a time (on a 7900 XTX: next-token KLD 0.0015, 98.6 % same top token), so
compare the two by KLD, not by hashes.

## Validation (r400 + 51, 2026-12-02)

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
