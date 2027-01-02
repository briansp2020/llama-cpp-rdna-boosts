# ours: our production stack on top of the current rdna-boosts release (r735)

This branch holds the patch series we run on top of the latest rdna-boosts release: 2x Radeon AI PRO R9700,
ROCm 10.2, Mistral NemoChonk-Nano-95B-A7B UD-Q4_K_XL with `-sm tensor`, all in VRAM. Until 2026-12-28 we ran
Qwen3.8-Flash-Next UD-IQ4_XS with `--host-experts mmap`; most of the series is work for that model, and its setup is kept here. It is regenerated for each
release, and patches the release has taken are dropped. It is not a PR. Everything else on this branch is the
release as published; only `ours/` is added.

**Base:** `v20-2836c22f3-r735`, a tag in stew675/llama-cpp-rdna-boosts (upstream llama.cpp `2836c22f3` + the
release). The patches apply to that release, not to the files beside `ours/` on this branch: a GitHub sync can move
those to a newer release, and the release tags are not copied to forks.

```
git clone -b ours https://github.com/briansp2020/llama-cpp-rdna-boosts ours-branch
git clone -b v20-2836c22f3-r735 https://github.com/stew675/llama-cpp-rdna-boosts rdna-boosts
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 2836c22f3
bash ../rdna-boosts/scripts/apply-all.sh . ../rdna-boosts       # the r735 release
git am ../ours-branch/ours/*.patch                               # 18 patches (0001-0018)
git rev-parse HEAD^{tree}                                        # f6b8097c1a4f...
```

Also in `ours/`: `bench/llbench.py` (the benchmark below), `deploy/Dockerfile` (builds our production image, see
*Reproducing it*), `deploy/docker-compose.yaml` (our production compose file, local paths replaced by
`./models`), `deploy/docker-compose.qwen3.8-flash-next.yaml` (the one before it) and `tools/mkhead.py` (one step of the draft-head recipe).

## Performance: NemoChonk-Nano (2026-12-28)

2x R9700, `deploy/docker-compose.yaml` (384K context shared by 4 slots, Q8_0 KV, MTP drafts n-max 3), here with `-c 262144`. One greedy request per depth: a
maintenance log with three hidden codes, then a reply of 2,000-3,000 tokens; all codes found. One run.

| prompt | prefill (t/s) | decode (t/s) | per verify step (ms) |
|---|---|---|---|
| 31K | 5521 | 136 | 19.8 |
| 130K | 5220 | 128 | 21.3 |
| 253K | 4946 | 127 | 22.1 |

Peak VRAM 30,967 of 32,624 MiB per GPU. With the file's 384K context a 253K prompt reads at 4,940 t/s and a 378K prompt at
4,777 t/s, peak 31,857 MiB. At 256K, two 110K prompts at once also fit (31,100 MiB). The server loads in about 30 s and needs
no warm-up.

## Performance: Qwen3.8-Flash-Next (r665 + 25, 2026-12-27)

One 2x R9700 box with `deploy/docker-compose.qwen3.8-flash-next.yaml` (see *Reproducing it*): 256K context, 4 slots, MTP speculative
decoding (draft n-max 3) with ngram-mod drafts (n-max 7, with the per-request gate we carried until r707), greedy requests.

**Coding-agent depth curve** (`bench/llbench.py`, our replica of the local-llm-benchmarks.dev protocol
"deterministic-prime-extend-completions-v1"). At each depth D the first D tokens of a source-code corpus are put in
the slot's cache (untimed); the request then sends those D tokens plus a fresh 2048-token section and generates 256
tokens at temperature 0 with `ignore_eos`. PP = the 2048 uncached tokens over the time to the first token; TG =
generated tokens over decode time. Mean of 2 runs after 1 warm-up, one slot, one request at a time.

| depth | PP (t/s) | TTFT (s) | TG (t/s) |
|---|---|---|---|
| 0 | 3008 | 0.68 | 138 |
| 8K | 3211 | 0.64 | 150 |
| 16K | 3110 | 0.66 | 143 |
| 24K | 3073 | 0.67 | 163 |
| 32K | 2906 | 0.70 | 153 |
| 40K | 2878 | 0.71 | 159 |
| 48K | 2801 | 0.73 | 158 |
| 56K | 2928 | 0.70 | 162 |
| 64K | 2823 | 0.73 | 165 |
| 128K | 2645 | 0.77 | 145 |
| 192K | 2329 | 0.88 | 143 |
| 240K | 2201 | 0.93 | 136 |

TG is draft-assisted and moves with draft acceptance (61-92 % of drafted tokens accepted per depth here) more than with
depth. Our runner differs from the site's (not public) in three ways: llama-server's native `/completion` with
token-id prompts, `ignore_eos`, and the llama.cpp source tree as the corpus.

## Reproducing it

**Hardware.** 2x AMD Radeon AI PRO R9700 (32 GB each, gfx1201), each on PCIe 5.0 x8; AMD Ryzen 9 9900X;
64 GB DDR5-6000 (2x 32 GB); Ubuntu, Linux 7.0. With Qwen3.8-Flash-Next most of the routed experts live in host RAM and are read through
`--host-experts mmap`, so the model files should sit on a fast NVMe drive and RAM matters: with 64 GB, the
page cache holds part of the 56.2 GiB of host experts.

**Software.** ROCm 10.2.0. `deploy/Dockerfile` builds the production image from a checkout of this branch:

```
docker build -t llama.cpp-rdna-ours -f ours/deploy/Dockerfile ours
```

It does the steps under *Base* in a `rocm/dev-ubuntu-24.04:10.2.0-full` container (the release by its tag, the
patches from the `ours/` it is given), stops if the patched source is not tree `f6b8097c1a4f`, builds for gfx1201 with our
cmake options, and copies the install into a fresh `rocm/dev-ubuntu-24.04:10.2.0-full` with `curl` and `python3`. The
compose file runs that image. `GGML_NATIVE=ON` tunes the CPU code for the machine that builds it; `--build-arg
JOBS=8` limits the parallel compile jobs (the default is one per core).

**NemoChonk-Nano.** Unsloth `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, unmodified (the model from the folder `UD-Q4_K_XL`):

| file | sha256 |
|---|---|
| NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf | `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d` |
| NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf | `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4` |
| mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf (draft head) | `634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce` |

`deploy/docker-compose.yaml` has the whole command line and its six environment settings. The rest of this section is the
Qwen3.8-Flash-Next setup.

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

**Launch.** `deploy/docker-compose.qwen3.8-flash-next.yaml` is the service with every setting and environment variable.
The command line is:

```
llama-server -m Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf -c 262144 -ngl 99 \
  -sm tensor --n-cpu-moe 48 --host-experts mmap -ctk q8_0 -ctv q8_0 \
  -cram 10240 -ub 4096 -b 4096 --reasoning-effort low --n-predict 32768 \
  --temp 0.7 --top-k 20 --top-p 0.95 --min-p 0 \
  --spec-type draft-mtp -md mtp-head-expQ4K.gguf -ngld 99 --spec-draft-n-max 3 --spec-draft-p-min 0 \
  --spec-draft-sampling probabilistic -ctkd q8_0 -ctvd q8_0 --spec-type ngram-mod --spec-ngram-mod-n-max 7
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

- **0001** is everything outside `moe-expert-cache.cu` that predates the 2026-12-01 cleanup; **0005** is our
  `--host-experts mmap` expert-cache tier. The release's `moe-expert-cache.cu` stays as released: our code lives in
  `moe-expert-tier.inc` and `moe-expert-tier-state.inc` and runs only for sparse (mmap) tables.
- **0002-0018** each cover one area; a patch lists its changes in the order they were added.
- A fix to one of our patches goes into that patch, not into a new one.
- Every behaviour change has an environment switch. The table gives the value that turns it off (or the opt-in).
  Changes marked bit-identical give the same output on or off.

## Patches

| | what | switch (off) |
|---|---|---|
| 0001 | **everything outside `moe-expert-cache.cu` (scheduler, server, MoE / GDN / shared-expert fusions, dedup, slab allocator, the KV lending hooks, the checkpoint pool, the RDNA2 rows-abreast K loop)**<br>Our strided-upload fallback uses the release's host stream (`ggml_cuda_host_stream()`)<br>- the release's asynchronous host inputs (r720) keep the wait for the GPU while the prefill prefetch (0005) is on: without it a 101K-token prompt on one GPU read 20 % slower (2,070 vs 2,598 t/s); output unchanged | per feature; `GGML_CUDA_MOE_ROWS_ABREAST=0` |
| 0002 | **decode fusions and mmvq on the Qwen / hyperconnection graph**<br>- the dual-output mmvq fusion skips weights that live in a compute buffer<br>- decode MoE gate+up+GLU fusion also when the GLU output overlaps only the unfilled weight copy<br>- the Q8_1 copy of a layer's input is carried across the routed-MoE graph split, so the routed experts do not quantize it again; bit-identical<br>- mmvq: the dense gate/up + GLU fusion at the verify width (2-8 tokens, RDNA4), the launch also publishing the down projection's Q8_1 input; the shared expert's 3 launches per layer become 1; bit-identical<br>- mmvq-moe (RDNA4): rows per block 8 (8-10 K-blocks) or 4 (11-15) where 2-row blocks leave the last pass partly idle; the Q5_0 MoE down at K 320 goes 48 -> 34 us at 4 tokens; output changes at rounding level (KLD ~0)<br>- hyperconn: hc_combine_norm also writes the Q8_1 MMQ activation of its dense consumer, so that matmul skips its own quantize (prefill, 64+ tokens); 31.5k prefill +1.9 %, 259.6k needle +1.4 %; bit-identical | `GGML_CUDA_FUSION_CHECK_LEAVES=0`; `GGML_MOE_FUSE_COPY_ALIAS=0`; `GGML_CUDA_Q8_1_CARRY=0`; `GGML_CUDA_DENSE_GLU_VERIFY=0`; `GGML_CUDA_MOE_RPB_K=0`; `GGML_CUDA_HC_CN_MMQ_Q8=0` |
| 0003 | **scheduler and meta device: overlap under `-sm tensor` and layer pipelining**<br>- layer split with pipeline parallelism overlaps the devices on ROCm: host inputs go through a pinned per-(backend, copy) ring uploaded on the split's stream; opt-in `LLAMA_KV_N_PAD_PREFILL_POW2=1`<br>- multi-device: `alloc_splits` does not drain before re-pointing a graph when no buffer grows; with `-sm tensor` it drains right after the re-point instead (2K-8K prefill +7-9 %, 34K without its slow mode, decode unchanged), with `-sm layer` not at all (the devices overlap ubatches)<br>- `-sm tensor`: graph inputs in pinned memory (the meta device's first child host buffer type), uploaded asynchronously per device; host compute buffers kept across the drop<br>- meta: the split-input copy of a split host weight is sized at the largest device slice, not the whole tensor<br>- `-sm tensor` ubatch overlap: asynchronous graph-input views, asynchronous CPU-split output upload, deferred input wait<br>- asynchronous graph inputs: a split waits for its GPU once, before its first input, not before every input (about 28 small inputs per NemoChonk-Nano step, each waited for the one before; 2-3 % less time per step); output unchanged<br>- meta (tensor split): cheaper split-state misses -- lean source states, states derived between the allocation and compute lookups (the walk pruned per buffer is the release's, PR #466); agent-turn prompt time -10 %, outputs identical<br>- layer split, pipeline staging: a stage buffer's free event is recorded on the consumer's own backend and a fill waits on its own backend's event. After a refused fill on one GPU the release recorded the other GPU's event ("invalid resource handle" at the first long prompt, `-sm layer` with host experts); `-sm tensor` never pipelines. Offered as rdna-boosts PR #438 | `GGML_SCHED_INPUT_STAGE=0`; `GGML_SCHED_DEFER_ALLOC_SYNC=0` (upstream drain), `=1` (no drain), `=2` (drain after the re-point); `LLAMA_META_HOST_BUFT=0`, `GGML_SCHED_ASYNC_USER_INPUT=0`, `GGML_GALLOC_DROP_HOST=1`; `GGML_META_SLICE_ALLOC=0`; `GGML_SCHED_ASYNC_INPUT_VIEWS=0`, `GGML_SCHED_ASYNC_CPU_OUT=0`, `LLAMA_DEFER_INPUT_WAIT=0`; `GGML_SCHED_INPUT_SYNC_ONCE=0`; `GGML_META_SS_LEAN=0`, `GGML_META_SS_DERIVE=0` |
| 0004 | **server / llama: checkpoint and state copies**<br>- server: when the last prompt chunk is the checkpoint tail and has the verify width (draft n_max + 1), all its rows are outputs, so the first verify reuses the tail's graph (agent-style 2K extensions -3.4 % time)<br>- llama-batch: ubatch data blocks that no ubatch references any more are reused instead of freshly allocated (capped at 256 MiB, `LLAMA_UBATCH_REUSE_MIB`), so the MTP draft no longer zero-fills and page-faults ~100 MiB of state rows after every long prompt; server-thread page faults -92 %, 4.2k-token request -20..27 ms; output unchanged<br>- state copies: a state copy larger than the pinned stage (`LLAMA_STATE_ASYNC_MAX_MIB`, 256) runs the batched copy in rounds of the stage size instead of tensor by tensor through pageable memory (350 MiB prompt-cache save 52-68 -> 20-37 ms, its load -26..-32 ms); a fresh large prompt-cache buffer (64 MiB or more) gets n/16 of extra capacity, so the next saves of a growing conversation reuse it (120-130K-token agent-turn saves 0.33-0.37 s -> 0.12-0.13 s). Same bytes | `LLAMA_CKPT_TAIL_OUTPUTS=0`; `LLAMA_UBATCH_REUSE=0`; `LLAMA_STATE_ASYNC_ROUNDS=0`, `LLAMA_SERVER_CACHE_SLACK=0` |
| 0005 | **our `--host-experts mmap` expert-cache tier**<br>- the mmap expert-cache tier: the code in `moe-expert-tier.inc` / `moe-expert-tier-state.inc` (its namespace-scope env flags are initialised by named functions, not lambdas: clang can give lambdas in different reopened anonymous namespaces of one TU the same symbol, so one flag would read another's variable) and the hooks by which the release's `moe-expert-cache.cu` calls it for sparse tables. Also: the device remap and the tier remap predicate refuse a table whose fill failed; identity (fully resident) tables are served in place above the band (warn-once `MOE_INPLACE_MISS` tripwire); a table counts as pool-backed only when the pool was requested; the release's fused prefill and take-over promise work with tier tables (gate/up lanes with different remaps use the release's separate gate ids at decode, and count as mixed elsewhere); a layer allocated again with fewer slots during the sizing pass rebuilds only its own RAM tier<br>- moe cache: a device-remap call does not re-batch a sibling already taken over in the same round<br>- moe cache: the release's in-place prefill stands down when a sparse table exists (only reachable with a GTT arena and mixed tables; inert on discrete GPUs)<br>- KV segment: under `GGML_MOE_KV_LEND=1`, the lent KV rows past the context in use are an expert-cache tier below the arena (heat-seeded, then demand-filled from the RAM tier); every device lends its own K/V slices under `-sm tensor`. One take-back per request (the server hints the prompt length; the hint returns to 0 when idle) instead of stepwise takes during long prefills; small prefill ubatches (decode band < n < 512) read non-resident experts from their KV copies; per-source counters in the tier report<br>- the mmap tier's heat map: opened in `--host-experts mmap` mode; the persisted-heat seed of a sparse table fills through the tier code (a pinned staging copy, not a pageable copy from the mapping); the staged fill at sizing takes the hottest experts; the release's arena settle skips layers that hold an mmap-tier table (re-sizing such a layer would free the table and turn the RAM tier off)<br>- moe cache: prefill staging -- the prefill prefetch's staging buffer is released right after its last reader, so the RAM-tier fill for the next layer starts a layer earlier (pre-MoE stalls 570 -> 83 ms per GPU at 26K, prefill 8K +2.4 %, the first cold request +20 %); at prefill widths one layer's routed host-expert tables share one graph split, so the gate and up run in one graph_compute and the MMQ gate/up pair fusion can fire in prefill; an unused successor expert is staged only up to the MMQ tail pad (512 bytes), not whole (8 x ~386-token prompts +5 %). Bit-identical<br>- the release's f16 routed-expert GEMM (K-quant expert tables) fills the tier's in-place prefill tables before it reads them, and only for tables it takes<br>- r604: the release's prefill L1 zero-copy (r599, `MOE_PREFILL_ZERO_COPY_L1`) and sub-mirror remap (`GGML_MOE_DEVREMAP_SUBMIRROR`) do not take mmap-tier tables (a sub-mirror remap of such a table keeps the tier path and its fences); every MUL_MAT_ID consumer resolves the tier's prefill fill before the L1 zero-copy materializes or reads its slots (in 0001), and in the routed MMQ launch the tier's in-place prefill and the L1 zero-copy are exclusive. The production compose file turns the L1 zero-copy off | per feature; `MOE_EXPERT_PREFILL_IN_PLACE=0`, `GGML_MOE_POOL_TABLE_REQ=0`; `GGML_MOE_DEVREMAP_REBATCH=1`; opt-in `GGML_MOE_KV_SEG=1`; `GGML_MOE_KV_SEG_TAKE1=0`, `GGML_MOE_KV_SEG_PF=0`; `LLAMA_MMAP_HEAT_OPEN=0`, `GGML_MOE_STAGE_HEAT_RANK=0`, `GGML_MOE_SETTLE_SPARSE=1` (release behaviour); `GGML_MOE_PF_EARLY=0`, `GGML_SCHED_MOE_LAYER_SPLIT_PF=0`, `GGML_MOE_PF_TRIM_SUCC=0` |
| 0006 | **one-token GLU -> Q8_1 (gemma4 decode)**<br>- cuda: one-token GLU -> Q8_1 with the exact bytes of quantize_q8_1: the expert down input on RDNA3_0, the dense gate/up + GLU (gemma4's shared MLP) down input on RDNA3_0 and RDNA4, and gemma4's merged expert gate_up weight through the fused MoE gate/up + GLU kernel (two row views of the same weight); bit-identical. With the release's #396 fusions: gemma-4-26B-A4B decode +12 % on a 7900 XTX, +9.9 % on an R9700 | `GGML_CUDA_GLU_Q8_1_MOE_RDNA3=0`, `GGML_CUDA_DENSE_GLU_Q8_1TOK=0`, `GGML_CUDA_MOE_MERGED_GLU=0` |
| 0007 | **CUDA runtime: graphs, row reads, graph chunks**<br>- CUDA graph eviction counts active time only (idle gaps capped at 1 s); the looked-up graph is never evicted<br>- cuda: queued (async) row-block reads without one copy per row. The device that allocated the pinned destination copies 2-D; another device gathers the rows on the device, copies each 16 MiB chunk once and scatters it from a stream callback. In the release these reads were one copy per row, which under `-sm tensor` made a ~2 GB agent prompt-cache save take 17-20 s; now 0.17-0.38 s<br>- cuda: CUDA graph chunks of 1024 nodes on RDNA3_0 (gfx1100 gemma-4-26B-A4B decode tg128 +0.3 %, Qwen3-30B-A3B +1.2 %); other archs keep 512. Found with AMD Hyperloom KernelForge | `GGML_CUDA_ROWS_ASYNC_GATHER=0`; `GGML_CUDA_GRAPH_CHUNK_SIZE=512` |
| 0008 | **mmvq on RDNA3 / RDNA4**<br>- cuda: on gfx1100, dense mmvq at 2-8 columns uses several rows per block for MXFP4, Q3_K, IQ3_S, IQ2_00S / XS / S and Q2_K too (each row keeps its thread mapping, K order and reduction). Idea from achyudh/llama.cpp 31e75fe27f; bit-identical<br>- cuda: on RDNA3_0 the 1-token dense Q8_0 gate/up + GLU and the down projection run in one launch (the down blocks wait for each 32-row group of the GLU Q8_1 they read); gemma-4-26B-A4B tg128 +0.6 % on gfx1100; bit-identical. Found with AMD Hyperloom KernelForge<br>- mmvq: RDNA4 dense Q6_K at verify widths (2-8 tokens) issues the next K step's weight loads before this step's dot products and runs two rows per block; bit-identical. Found with AMD Hyperloom KernelForge<br>The release's RDNA3_0 Q8_0 two-row rule stays off for the one-launch dense MLP above, next to the release's dense GLU gate/up exclusion<br>- the release has its own RDNA3_0 two-row rule for IQ3_S / IQ3_00S / IQ2_S (issue #432); the rows table here is checked first for one-warp launches and keeps its row counts for IQ3_S and IQ2_S; IQ3_00S, where both give 2 rows, is left to the release's rule (both exact) | (none; gfx1100 rows table); `GGML_CUDA_GLU_DOWN_1TOK=0` |
| 0009 | **MMQ prefill on RDNA3 / RDNA4**<br>- mmq: the RDNA4 routed compact kernel takes Q5_0 expert tables with the IQ4_NL bands, so prefill reads experts in place instead of gathering the whole table per layer, and skips work that is never written: warps whose rows are all past the tile's live rows, WMMA column groups with no live column (a copy of the loop per live count) and a second K half entirely past the row length (routed MMQ -27 % per launch, prefill +2-3.5 %); bit-identical<br>- mmq: on AMD WMMA (RDNA3 / RDNA4) the int32 accumulator starts at the bits of 1.5 * 2^23 and is read back as a float minus that bias, exact for these sums, replacing v_cvt_f32_i32 (which has no dual-issue form). From achyudh/llama.cpp 74404fd087; MoE prefill +1-2 %, bit-identical. The release has it for RDNA4 since r553; this extends it to RDNA3 and adds `GGML_CUDA_MMQ_ACC_BIAS=0` (build) to turn it off<br>- mmq: RDNA4 routed MoE MMQ -- gate/up tile loaders pipelined (raw fetch one K step ahead, half-K x tile, y tile prefetched, 128-bit write-back), down at I = 64 with split J and a one-shot K tail. Found with AMD Hyperloom KernelForge (bit-exact campaigns on the Flash-Next per-GPU shapes), merged by hand and reviewed. Prefill +3.6 % (63K), +2.4 % (4K), decode unchanged; bit-identical<br>- mmq: RDNA4 dense Q6_K -- the x tile one K half at a time, the next K step's raw words prefetched into registers, scales stored as float(sc) * d, a Q6_K tile config with 3 blocks per WGP. Production prefill +2.6 % at 63K, +1.6 % at 4K, decode unchanged; bit-identical. Found with AMD Hyperloom KernelForge<br>- mmq: RDNA4 Q8_0 -- the next K step's x words and y half held in registers across the WMMA work, one K half of the x tile in LDS, dense J=64 / J=112 tiles (with the Q6_K verify-width mmvq in 0008: production prefill +2-2.6 %); bit-identical. Found with AMD Hyperloom KernelForge<br>- mmq: RDNA3_0 routed NVFP4 prefill -- compact tiles (one per expert and 128-column block), the next K tile prefetched into registers, a biased i32 WMMA accumulator, a half-K weight tile with 3 blocks per WGP, the per-expert NVFP4 weight scale in the epilogue; Inkling-2-Mini UD-IQ4_XS pp2048 +20.7 % on a 7900 XTX, tg unchanged; bit-identical. Found with AMD Hyperloom KernelForge | `GGML_MMQ_Q5_0_COMPACT=0`, `GGML_CUDA_MMQ_DEADSKIP=0`; `GGML_CUDA_DISABLE_MMQ_ROUTED=1` (the whole routed compact path) |
| 0010 | **Inkling 2 on RDNA3_0 / RDNA4**<br>- Inkling 2: the short convs with input-dependent taps compute the tap product and sum as v_mul_f32 / v_add_f32 (HIP clang had contracted them into an FMA, which the unfused ops do not do); bit-identical. Reading the conv state in place is upstream's since #33504 (its past_is_cell replaced our in-place read and its switches)<br>- Inkling 2: on RDNA3_0 and RDNA4 each layer's relative-bias table (a MUL_MAT through MMVF, then the sinks subtraction) runs in one launch (MMVF took ~3 ms per prefill layer, 13.5 % of a 16K prefill); bit-identical. Since r547 the release fuses this table itself (not bit-identical to the unfused ops), and its fusion runs in place of this one<br>- llama: the Inkling 2 relative-position bias index is written in place, from cell positions read once per stream, over up to 8 threads (it was a fresh vector of ~70M entries per ubatch at 2048 tokens and 32K context); the same values; 7900 XTX pp2048 at 16K / 32K +12 % / +11 %<br>- flash attention: on RDNA3_0 and RDNA4 the D = 128 indexed-bias tile runs 64 columns instead of the 8-column HIP cap (upstream #33063), so each K/V tile serves 8x the queries; compiled without register spills (mask, bin index and bias prefetched one step ahead, a packed PV product); Inkling-2-Mini pp2048 at 16K / 32K +31 % / +86 % on a 7900 XTX. R9700 pp2048 at 32K +21 %. Not bit-identical (KLD 0.0020 on gfx1100, 0.0031 on gfx1201, against the 8-column tile); other archs keep the cap<br>- mmvq-moe: on RDNA3_0 a row whose 2-row block leaves the last (row, K-block) pass partly idle takes 4 or 8 rows per block (Inkling NVFP4 gate/up -> 4, down -> 8); Inkling-2-Mini tg128 +4.7 % on a 7900 XTX; bit-identical<br>- RDNA4 NVFP4 dense MMB tiles: the E2M1 dequant through the FP8 convert (the same values), split over all threads, weight and activation slices prefetched two K steps ahead, a half-K LDS tile for the 128x128 tile, and the F32 router GEMM prefetches the next K step; bit-identical. Found with AMD Hyperloom KernelForge, reworked and reviewed by hand. The routed NVFP4 MMB half (one launch for the big and small routed tiles, the per-expert scale, SiTU and weighted-reduction epilogues) was dropped at r604: the release removed the BF16 routed MMB family it was built on (TODO #474), so Inkling's routed NVFP4 prefill runs on the release's MMQ, and its +15-19 % pp2048 on an R9700 no longer applies<br>- Inkling 2: a depth mix with one query (the SWA layers' attention mix) is its own query column, so the attention inputs reshape it instead of a CONT (about 80 copies per decode token). When the allocator places a fused depth mix over an input it still reads, the fusion writes a scratch copy and moves it over dst; bit-identical<br>- Inkling 2 NVFP4 MoE decode on RDNA3_0: the down launch applies its per-expert weight scale in the MMVQ epilogue, so the MoE down + reduction fold reads the scaled product and the separate scale pass goes (44 launches per decode token); the NVFP4 MoE GEMV loads an item's nibbles, scale and activation at once and decodes UE4M3 without branches; the gate_up launch computes SiTU and writes the down projection's Q8_1 input (42 + 42 launches per decode token); bit-identical<br>- Inkling 2 decode: the adjacent Q / K / V loop controllers of a one-token step in one launch pair, with the graph built in level order so they are adjacent (7900 XTX Inkling-2-Mini decode launches per token 1786 -> 1698); bit-identical. The batch declines under `GGML_CUDA_GRAPH_OPT=1` branch streams, which can place the units on different streams. | `GGML_CUDA_INKLING2_REL_TABLE=0`; `GGML_CUDA_FATTN_TILE_BIAS64=0`; `GGML_CUDA_MOE_RPB_PACK=0`; `GGML_CUDA_INKLING2_MIX_SCRATCH=0` (the fusion declines in that case); `GGML_CUDA_MWR_DOWN_SCALE=0`, `GGML_CUDA_MOE_NVFP4_WALK=0`, `GGML_CUDA_MOE_SITU_EPI=0`; `GGML_CUDA_LOOP_CTRL_BATCH=0`, `LLAMA_INKLING_LEVEL_ORDER=0` |
| 0011 | **Inkling 2 under `-sm tensor` (port of upstream llama.cpp PR #32751)**<br>The open upstream PR's 10 commits (as of 2026-11-28), squashed: Inkling 2 runs under `-sm tensor` with the KV history split and the attention / FFN history mirrored, DSpark drafts included. 2x R9700: KLD 0.0029 against one GPU (IQ4_XS, 2 x 16K), as the PR reports; the one-GPU graph changes are bit-identical here and speed up one-GPU prefill +3-7 %. Local change: the meta buffer's offset scaling takes the immediate source only for a view op; an in-place op such as SET_ROWS scales against its view source as before | (none) |
| 0012 | **graph: conv-state rollback windows -- the replay guard and one slot order per (graph, device)**<br>The release's rollback windows (TODO #425) let Inkling 2, LFM2 / LFM3 and Nemotron-H store their short-conv state with a drafter. On top of the release's restore: a replay context (the delta-net and KDA families, which keep their conv history through the replay) returns before the windows (defensive: no replay arch reaches it today); and the slot order is built once per (graph, device) and shared by every conv layer, instead of three launches per conv layer per graph (issue #291). Depth 0 is unchanged; bit-identical | `LLAMA_SHARE_SLOT_REV=0` (the slot order per layer, as the release builds it) |
| 0013 | **server: the n - 4 checkpoint without a separate pass**<br>- server: short prompt remainders take no separate checkpoint pass: The server runs the last 4 tokens of a prompt as a pass of their own, so it can checkpoint the recurrent state 4 tokens before the end (prefix reuse when a chat template re-renders the tail). That extra pass plus the state copy costs a whole forward pass per request (Qwen4-35B-A3B with MTP on 2x R9700: ~30 ms). When a batch starts with at most 64 prompt tokens left, it is now one pass: the checkpoint taken before the batch serves the restore, and the next turn recomputes at most 64 more tokens. Applies to every checkpointed model. Short prompts: Qwen4-35B-A3B -30 ms, Flash-Next -41..-47 ms per request; their output equals `--ctx-checkpoints 0`<br>- keep-tail: the n - 4 checkpoint without a separate pass (replay memory): For longer prompts on a replay memory (qwen4exp), the prompt's final pass keeps its last 4 tokens pending, the way a short ubatch is kept, so the committed state is the one 4 tokens before the end and the checkpoint is taken right after that pass (a new state flag writes the committed state). The GDN op gets a keep-tail parameter (CUDA commits inside its sequential tail, CPU likewise); the graph reads the kept count from the memory. 2x R9700 with MTP: prompt time -22 ms per request (Qwen4-35B-A3B) and -38..-42 ms (Flash-Next) from 64 words up; decode cost per step unchanged. A restore resumes from the committed state; its continuation logits differ from a state computed in a separate pass only at the rounding level that a different batch split gives. Output changes like any batch-split change<br>- r604: the release's deep recurrent replay (r597) applies only to ubatches without a keep-tail request; the graph takes the kept count from find_slot (one decision), and the deep form reads the cache rows in place only when nothing is kept | `LLAMA_SERVER_CKPT_SHORT_TAIL=0` (the release's default since r720, our PR #707); `LLAMA_CKPT_KEEP_TAIL=0` |
| 0014 | **concat_non_cont: the few-rows row split steps off the gfx1201 dispatch-stall grid sizes**<br>The release's few-rows concat split (from PR #444) can land a split grid on a gfx1201 dispatch-stall size; it now takes one block less per row instead (the kernel's row index is blockIdx.x / nsplit, so it cannot take a padding block). A copy, so bit-identical | `GGML_CUDA_GRID_STALL_PAD=0` |
| 0015 | **moe cache: a layer that runs twice per graph shares its remap launch**<br>A layer visited twice per graph (a looped model) alternates between two routing buffers, so its tables never shared one device remap launch; the last two buffers are now remembered (124 -> 64 launches per graph there). A layer that runs once is unaffected | (none) |
| 0016 | **expert ids kept alive for the down + weighted reduction fold**<br>The fold's down launch also writes the reduction, so it declined whenever the allocator had placed that output over the expert ids. The ids are now an allocation dependency of the output, and the fold no longer declines for this. Output unchanged on the models here | (none) |
| 0017 | **NemoChonk: the draft file's output head in a smaller type**<br>The separate MTP draft file brings its own Q8_0 output head, and every draft pass reads all of it. `LLAMA_NC_DRAFT_HEAD=q4_K` (or `q3_K`, `q5_K`, `q6_K`) requantizes it in memory while the file is loaded. The model verifies every draft with its own head, so greedy text does not change. About +4 % decode and 192 MiB less VRAM per GPU on 2x R9700. Off by default; our compose file sets it | `LLAMA_NC_DRAFT_HEAD` unset |
| 0018 | **faster dense Q8_0 prefill GEMM on RDNA4**<br>Two LDS buffers by step parity (one barrier per step), integer-biased WMMA chains that need no int -> float convert, and the rows one lane multiplies next to each other. Same output bytes; about +4 % NemoChonk-Nano prefill on 2x R9700 | (none) |

## Settings that matter for this series

NemoChonk-Nano needs three beyond the device selection: `GGML_CUDA_AR_SPIN_TIMEOUT_MS=20000`, `LLAMA_SERVER_PREFILL_DUTY=32` and
`LLAMA_SERVER_KV_ADMIT_RESERVE=16384`. The others below are for the Qwen3.8-Flash-Next setup, whose experts live in host RAM.

- `-cram 10240`: 10 GiB of RAM for the prompt cache, so two long-context agents can take turns on the
  GPU and swap their contexts through RAM instead of re-reading their prompts.
- `LLAMA_SERVER_CACHE_HUGEPAGE=0`: 4 KiB pages for the prompt-cache save buffers. With transparent huge pages in
  `madvise` defrag mode and the page cache filling RAM (the mmapped host experts), huge pages made 120-130K-token
  saves stall 2-11 s in direct compaction on our 59 GB host; with 4 KiB pages they take 0.33-0.37 s (0.12-0.13 s
  when 0004 lets them reuse a buffer).
- `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`: the release's lazy idle slots cost 4-6 % decode here; with them off, the release's idle clear-first keeps long agents taking turns from re-processing their prompts.
- `LLAMA_SERVER_KV_ADMIT_RESERVE=16384`: the reply reserve per request of the release's KV admission (its default is
  n_ctx / slots = 64K at 256K and 4 slots), so two long prompts still fit side by side.
- `LLAMA_TP_FFN_EVEN=1`: the release's opt-in even FFN / shared-expert split.
- `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=1`: the shared-expert down / router + topk co-launch. No longer ours: the release
  took it (our PR #608) and has it on by default since r603, so the compose file's line changes nothing.
- `--spec-type ngram-mod --spec-ngram-mod-n-max 7` next to the MTP drafter (the release sizes the rollback window for ngram-mod drafts since r624):
  n-gram drafts of up to 7 tokens. Until r707 we carried a gate that verified them only while they beat MTP for the request; the speeds here are with it. Verify batches stay at 8 rows, the
  same kernels as MTP, so output is identical to MTP alone. Flash-Next, five prompts (code, edit, JSON, mixed, prose):
  190.9 -> 210.4 t/s greedy, 188.5 -> 210.4 at temperature 0.7; edits gain the most (+32-44 %), the others are flat.
- `GGML_CUDA_MOE_KQ_I8_IQ=0`, `GGML_CUDA_MMB_Q80_I8=0`: the release's exact INT8 prefill paths for routed IQ experts
  and dense Q8_0 off. Same output here, but on this configuration (`-ub 4096`, host experts) the routed one
  fills the whole expert table instead of reading the routed experts in place (0005), and the dense one is slower than
  the MMQ path (0009): 4.4K-token prompts 3,370 t/s with both on, 3,464 / 3,662 with one off, 3,793 with both off.
- `GGML_MOE_KV_LEND=1`, `GGML_MOE_KV_SEG=1`: the KV segment (0005).
- `GGML_MOE_PREFILL_INPLACE=1`, `GGML_MOE_PF_PREFETCH=1`: in-place prefill for tier tables, and RAM-tier experts staged one layer ahead.
- `MOE_HOST_POOL_TRANSPORT=map`: pins the host-read transport.
- `MOE_PREFILL_ZERO_COPY_L1=0`: the release's r599 L1 zero-copy prefill off, so the mmap tier keeps its in-place
  prefill (0005).
- `LLAMA_SPEC_HYBRID_ARBITER=0`: the release's r600 hybrid n-gram arbiter off. Chosen while we had our own gate; not compared again
  since the gate was dropped (r720).
- `MOE_EXPERT_CACHE_SIZING=0`: the release's r604 per-layer arena sizing off. With it on, our mmap-tier prefill
  prefetch staging grows from 2 x 220 to 2 x 413 MiB per GPU and the 259K-token needle prompt runs out of VRAM at
  90 % of prefill. With it off: needle 6,358, 0 faults, the same output hashes.
- `GGML_CUDA_ALLREDUCE=ce`, `GGML_CUDA_AR_P2P_LARGE=1`, `GGML_CUDA_AR_SPIN_TIMEOUT_MS=20000`: the copy-engine BF16
  all-reduce, with a timeout long enough for KFD queue stops.
- Slab and pool sizing: `GGML_CUDA_SLAB_HEADROOM_MIB=3072`, `GGML_CUDA_SLAB_WORK_MIN_MIB=2304`,
  `GGML_CUDA_SLAB_RING_PREFILL=0`, `GGML_CUDA_POOL_CACHE_MB=128`, `GGML_COMPUTE_BUFFER_MARGIN_PCT=3`.
- `GGML_SCHED_UPFRONT_INPUTS=1`: the graph's inputs are copied once, before the first split, instead of one host wait and
  copy per split. Only for ubatches of up to 16 tokens (`LLAMA_SCHED_UPFRONT_MAX_TOKENS`); large prefill ubatches would lose
  about 2 %.
- `GGML_HIP_GRAPH_UPDATE_CAP=4`: a recaptured GPU graph is updated in place up to 4 times before it is instantiated again.
  Updating is cheaper but leaks slots in HIP; the cap bounds the leak.
- `GGML_MOE_TIER_SPARES=8`: spare RAM slots per table of the mmap tier (0005). This pins the default.
- `LLAMA_CKPT_USER_MERGE=256`: no separate checkpoint at the last user message when at most 256 prompt tokens follow it, so
  a short follow-up is one chunk instead of two. It changes the ubatch split, so the text can change.
- `LLAMA_SPEC_BATCH_BUDGET=6`: with several slots generating, drafts are shortened so that the verify batch stays within
  6 tokens (at least one draft token per slot), because larger batches leave the fast decode kernels.
- `LLAMA_SERVER_PREFILL_DUTY=32`: up to 31 decode-only steps between prefill steps, so a slot that is decoding runs
  about 1.6x faster while another slot prefills a long prompt (that prompt's first token comes about 20 % later).
  It only matters when requests overlap.

Our other switches are for tuning and debugging; each is described in the code where it is read.

With 56.2 GiB of host experts, the expert cache holds 70.5 % in VRAM.

## Inkling-2-Mini

Inkling-2 support is the release's (upstream llama.cpp's). 0008 and 0010-0012 add RDNA3 / RDNA4 work and `-sm tensor`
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

0010's 64-column FA tile is not bit-identical to the release's 8-column tile (KLD 0.0020 on gfx1100, 0.0031 on
gfx1201); everything else in 0008 and 0010 is.

## Qwen4-35B-A3B

Qwen4 support is the release's (block 0301, upstream llama.cpp PR #33626). 0013 is its checkpoint cost;
the release took the rest (our PRs #630, #632, #706). `Qwen4-35B-A3B-Q4_K_M.gguf` (BF16 hc), 2x R9700 `-sm tensor`, r547 + 27,
`llama-cli -fa on -c 32768`, 256 greedy tokens: decode 128.3 t/s after a short prompt and 118.6 at a 22K prompt; with
the MTP head 166.3 and 158.1.

## Mistral NemoChonk-Nano

Our production model since 2026-12-28; current numbers are at the top. Our prefill work for it (PRs #681 and
#682) is in the release since r683 / r684. Earlier work:

NemoChonk support is upstream llama.cpp's, carried by the release since its move to upstream `6a72ead81`. Our NemoChonk work (the former 0029-0041: `-sm tensor`, the hyper-connection mixer kernels, the GDN decode and MTP verify-width folds, the RDNA4 decode folds) is in the release since r591 (our rdna-boosts PR #601) and r601 / r603 (PRs #607 / #608), so none of it is in this series. On r604 + 24, NemoChonk-Nano's MTP text, depth text and top-20 log-probabilities are identical to our r594 build, MTP decode ~151 t/s.

History, measured on our builds while these patches were ours: Unsloth `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`, 2x R9700, llama-server `-fa on -c 81920 -ub 2048 -b 2048`, `bench/llbench.py` (2048 new tokens, 256 generated) at each depth; MTP = `--spec-type draft-mtp -md mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --spec-draft-n-max 3` (PP / TG, t/s):

| depth | `-sm layer` + MTP | `-sm tensor` + MTP | `-sm tensor` |
|---|---|---|---|
| 0 | 3196 / 114.5 | 4241 / 152.7 | 4615 / 89.9 |
| 8K | 2874 / 88.3 | 3837 / 115.1 | 4092 / 88.4 |
| 32K | 2263 / 86.4 | 2832 / 116.8 | 3004 / 84.1 |
| 64K | 1806 / 71.4 | 2138 / 91.9 | 2353 / 79.2 |

`-sm layer` without MTP decodes 70 t/s at depth 0. The table was measured on r578 + 36; the folds added in r586 + 41 (the former 0034-0041) gave about 8 % more decode and 14 % more MTP decode at depth 0 (`-sm tensor` 95 -> 103 t/s, `-sm tensor` + MTP n-max 3 131-134 -> 151-152 t/s), not re-measured with `bench/llbench.py`. With MTP (and MTP + `ngram-mod`) the greedy text equals the text without it in each split mode. `-sm tensor` against `-sm layer`: full-logit KLD 0.0015, same top token 98.2 % (wikitext, 4 x 2048), the size of the release-vs-upstream difference on this model; `-ts 5,6` gives the same. A slot saved under one split mode restores under the other (byte-identical re-save). With `ngram-mod` and no model drafter (rollback window 0) every draft takes the server's checkpoint path, which is not exact for NemoChonk in either split mode.

## Validation (r735 + 18, 2027-01-01)

- Rebased from r726 onto r735 (same upstream `2836c22f3`), 19 -> 18 patches. In the release now: the vectorized hyper-connection kernel fix
  (r734, our PR #717). Two small conflicts, both with the release's new fusion counters. Tree `f6b8097c1a4f`.
- Unused code removed from 0010: three functions, and a struct and two options of the MMB tile kernel that nothing set. The struct and options:
  the GPU disassembly of `mmb.cu` is the same before and after, gfx1201 and gfx1100.
- The full suites ran on r732 + 19, the same series with our own copy of that fix: one mismatch. The run with injected fill faults
  (Qwen3-30B, pool mode) gave another coherent text. Cause: the test reused a heat map saved by earlier validations; with that map the r720 build
  gives the same text, with a fresh map r732 gives the usual one. This also explains the open item of r726 + 19. Inkling 2 and
  Qwen3.8-Flash-Next references were updated to the r726 texts first.
- r735 + 18 then had a shorter check against r732 + 19 (r732 -> r735 changes three source files):
  - full-logit KLD at 8K context 0 and same top token 100 %: NemoChonk-Nano at batch widths 2048 and 4, Qwen3.8-Flash-Next at 4096;
  - NemoChonk-Nano at 384K, production settings: 89K greedy text still `acae5de9afcf` at 199.7 t/s, one 52K chat 124.9 t/s, 52K + 70K chats
    92.6 + 87.9 t/s, 15 of 15 tool-call runs;
  - Qwen3.8-Flash-Next and Qwen4-35B-A3B texts match the references, the 260K needle is found, 0 faults;
  - backend op tests for DSV4_HC_PRE / DSV4_HC_POST pass. Compiles for gfx1100.
- NemoChonk-Nano prefill at 31K / 130K / 253K at 256K context, on r732 + 19: 5,682 / 5,439 / 5,154 t/s (r726 + 19: the same).
- No stress run. `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`, from a
  fresh clone) is tree `f6b8097c1a4f`.

### r726 + 19 (2027-01-01)

- Rebased from r720 (upstream `96585a55b`) onto r726 (`2836c22f3`), 18 -> 19 patches. In the release now: the two near-full memory
  patches (our PR #709). New: 0017, 0018, 0019. Tree `71897419b818`.
- NemoChonk-Nano at 384K, the production compose settings: greedy text at 89K still `acae5de9afcf`; `LLAMA_NC_DRAFT_HEAD` off -> `q4_K`:
  192.1 -> 199.9 t/s there, one 52K chat 117.1 -> 121.8, 52K + 70K chats together 172.9 -> 177.1 t/s, 31,833 -> 31,642 MiB per GPU;
  15 of 15 tool-call runs both ways, 0 faults. Prefill at 31K / 130K / 253K at 256K context, before 0019 was added:
  5,685 / 5,436 / 5,152 t/s (r720 + 18: 5,526 / 5,258 / 4,984).
- Full-logit KLD against r720 + 18 on NemoChonk-Nano: 0 at batch widths 1 and 4 (32K context), 4 and 64 (4K) and 4096 (8K). Greedy texts of
  long chats can differ: the r726 server ends a pass after the first 13 tokens, so the later pieces start elsewhere (the stock release moves the same way).
- The validation suites ran on the series without 0019 and did not pass: 8 mismatches. Causes:
  - the release's vectorized hyper-connection kernels round differently from the scalar ones (Qwen3.8-Flash-Next family; the stock release gives the same
    numbers). Fixed by 0019; the two KLD comparisons that failed (0.27 / 0.29) are 0 on the final tree.
  - upstream's attention change (llama.cpp #36325, an F16 sum per batch of values) moves Inkling 2 and Qwen3.8-Flash-Next texts. Kept.
    Qwen3.8-Flash-Next, one token at a time at 8K context: KLD 0.0138, same top token 97.1 %, PPL 2.030 -> 2.037 (+0.34 +- 0.32 %), the same
    numbers on the stock releases r720 -> r726; prompt reading is unchanged. Inkling 2: KLD 0.0026, PPL unchanged.
  - one run with injected fill faults (Qwen3.6, pool mode) gave another coherent text; 17 repeats gave the usual one. Not explained.
- After 0019 only the affected checks were repeated, not the whole suites. Backend op tests for DSV4_HC_PRE / DSV4_HC_POST pass. Compiles for gfx1100.
- No stress run. `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`, from a
  fresh clone) is tree `71897419b818`.

### r720 + 18 (2027-01-01)

- Rebased from r707 onto r720 (same upstream `96585a55b`), 23 -> 18 patches. In the release now: the KV index (r709, our PR #699), the 8-token
  verify folds (r712 / r713, #700 / #702), the sparse-attention lists up to 393,216 cells (r717, #705) and the QK rotate reorder (r719, #706).
  The old legacy-pool patch is replaced by 0017 and 0018 (our PR #709). No longer carried: the DFlash tap switch and the n-gram draft gate.
  The short-tail checkpoint is in the release since r720 as an opt-in (#707); 0013 keeps it on at 64 tokens. Tree `eef657ef297e`.
- NemoChonk-Nano at 384K, the production compose settings: the greedy text at 100K is still `acae5de9afcf` (187-192 t/s), 15 of 15
  tool-call runs, two requests together, 0 faults. At 256K, `-b 2048`: prefill at 31K / 130K / 253K 5,526 / 5,258 / 4,984 t/s, decode
  146 / 143 / 143 t/s, all codes found.
- Full-logit KLD against r707 + 23: 0 on NemoChonk-Nano and Qwen3.8-Flash-Next.
- Qwen3.8-Flash-Next with its compose file: greedy `d7a351727c4d`, 4.4K prompt set `3d96bb32167e`, mid prefill `cdd5e08de746`, depth texts
  `27d8cc71738b` / `f3391c3d5148`, 256K needle 6,358 (3,969 t/s prefill), 0 faults. The second depth text was `ef508a43edb7`: the n-gram
  gate is gone, so drafts have other widths. r707 + 23 with its gate off gives the new text, and without drafts both builds give one text.
  Qwen4-35B-A3B (Q4_K_M): `883dd2a237df` / `212f535b5fd3`.
- Qwen3.8-Flash-Next IQ3_S on one GPU with `--host-experts mmap`: r720 no longer waits for the GPU after a split's inputs, and with our
  prefill prefetch that cost 20 % on long prompts (101K tokens 2,603 -> 2,070 t/s, same text). 0001 keeps the wait while the prefetch is on:
  2,598 t/s, and 2,465 t/s at 260K (r707 + 23: 2,467). The stock release is not affected, nor are two GPUs under `-sm tensor`.
- Validation suites on all 18 patches (7-model comparison against the stock r720 release, one-GPU configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini): PASS, 0 problems, 0 warnings. 45 of 45 tool-call runs. Backend op tests pass (FLASH_ATTN_EXT, FLASH_ATTN_QSA,
  MUL_MAT, MUL_MAT_ID). Compiles for gfx1100. These suites ran before the one-line change to 0001; after it, the one-GPU runs, the
  production settings and the Qwen3.8-Flash-Next texts were run again.
- Cards filled to the last ~50 MiB still abort when rocBLAS first needs memory (`CUBLAS_STATUS_ALLOC_FAILED`), here and on r707 + 23; with
  ~400 MiB free per GPU all runs pass.
- No stress run. `--act-type bf16` was not tested with this series.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `eef657ef297e`.

### r707 + 23 (2026-12-31)

- Same 23 patches on r707; only 0003 changed (one GPU drain per split for the asynchronous graph inputs). Tree `fa8a5867d0c6`.
- NemoChonk-Nano at 384K, the production compose settings, ms per step before -> after: one request at 52K tokens 18.75 -> 18.20
  (119.7 -> 123.4 t/s), one at 121K 19.58 -> 18.96 (112.5 -> 116.2 t/s), two at 52K + 71K 25.4 -> 24.9, two at 121K + 125K
  27.0 -> 26.4. The switch off gives the old speed (18.72 ms). The same text in every arm; the greedy text at 100K is still
  `acae5de9afcf`. 15 of 15 tool-call runs, 0 faults.
- The same model at 256K, `-b 2048`: prefill at 31K / 130K / 253K 5,523 / 5,257 / 4,986 t/s, decode 146 / 142 / 143 t/s, all codes
  found, peak 31,010 MiB.
- Full-logit KLD against r707 + 23 before the change: 0 on NemoChonk-Nano and Qwen3.8-Flash-Next.
- Qwen3.8-Flash-Next with its compose file: all texts as in the run below, 256K needle 6,358 (3,969 t/s prefill), 0 faults.
  Qwen4-35B-A3B (Q4_K_M): `883dd2a237df` / `212f535b5fd3`. 45 of 45 tool-call runs.
- Validation suites on all 23 patches (7-model comparison against the stock r707 release, one-GPU configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini): PASS, 0 problems, 0 warnings.
- Backend op tests: FLASH_ATTN_EXT, FLASH_ATTN_QSA and MUL_MAT_ID pass; MUL_MAT 4,131 of 4,132. The one miss is a dot product of 8 random F16
  values above the error limit. Run 150 times, it misses once on this build and once on the build before the change. Compiles for gfx1100.
- No stress run. `--act-type bf16` was not tested with this series.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `fa8a5867d0c6`.

### r707 + 23, before the 0003 change (2026-12-31)

- Rebased from r684 onto r707 (same upstream `96585a55b`). Dropped, in the release now: 0019 (KV slide credits, r707, our PR #697) and
  0023 (prompt order, r694, our PR #687). 0020-0022 are now 0019-0021. New: 0022 and 0023. The release has an opt-in version of
  the re-allocation change in 0003 since r705 (`GGML_SCHED_DEFER_ALLOC_SYNC=1`, our PR #696); here it stays on by default.
- The production compose settings, NemoChonk-Nano at 384K: the same greedy text as r684 + 23 (`acae5de9afcf` at 100K). 15 of 15
  tool-call runs. A 52K-token code context with the model's default sampling: 122 t/s for one request, 154 t/s for two together
  (r684 + 23: 112 and 133). 0 faults.
- The same model at 256K, `-b 2048`: prefill at 31K / 130K / 253K 5,495 / 5,237 / 4,969 t/s, decode 142 / 139 / 139 t/s, all codes
  found, peak 31,078 MiB.
- Full-logit KLD against our previous build (r703 + 24): 0 on NemoChonk-Nano and Qwen3.8-Flash-Next.
- Qwen3.8-Flash-Next with its compose file gives other texts than on r684: since r696 the release reads dense Q4_K / Q5_K / Q6_K
  weights in long prompts with a new kernel. In our r700 test that kernel was slightly slower on this model (4.4K prompts 3,727 -> 3,611 t/s, KLD 0.011),
  and `GGML_CUDA_Q4KW=0` gave the earlier texts back. With the default: greedy `d7a351727c4d`, 4.4K prompt set `3d96bb32167e`, mid prefill
  `cdd5e08de746`, depth texts `27d8cc71738b` / `ef508a43edb7`, 256K needle 6,358 (3,979 t/s prefill); 0 faults.
  Qwen4-35B-A3B (Q4_K_M): `883dd2a237df` / `212f535b5fd3`. 45 of 45 tool-call runs.
- Validation suites on all 23 patches (7-model comparison against the stock r707 release, one-GPU configuration, `-sm layer` and
  `-sm tensor`, Inkling-2-Mini): PASS, 0 problems, 0 warnings. Backend op tests pass (FLASH_ATTN_EXT, FLASH_ATTN_QSA, MUL_MAT,
  MUL_MAT_ID). Compiles for gfx1100.
- No stress run. `--act-type bf16` was not tested with this series.
- `deploy/Dockerfile` was not rebuilt from scratch; the source it builds (release tag + `apply-all.sh` + `git am`,
  from a fresh clone) is tree `adc46cdc15f7`.

Earlier validation runs (r542 to r684 + 23) are in this file's git history.
