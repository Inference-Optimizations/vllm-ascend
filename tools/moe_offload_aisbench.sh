#!/usr/bin/env bash
# Serve a MoE checkpoint on ONE Ascend card with expert offload and measure
# accuracy / TPOT through AISBench.
#
# ───────────────────────────── what it serves ────────────────────────────────
# Three facts decide how a checkpoint is served, and the checkpoint itself carries
# all three: which FAMILY it is, which SCHEME its routed experts were quantized to,
# and which DRAFT HEAD it ships. PROFILE, HW and MTP are the three knobs. Each
# resolves itself from the checkpoint, and each can be pinned by hand instead.
#
#   PROFILE           checkpoint                       HW  scheme     MTP=auto
#   dsv4-mxfp         DeepSeek-V4-Flash-0731           a5  w4a8-mxfp  2 dspark
#   dsv4-w8a8         DeepSeek-V4-Flash-0731-w8a8      a3  w8a8       2 dspark
#   dsv4-w4a8-mtp     DeepSeek-V4-Flash-w4a8-mtp       a3  w4a8       1 mtp
#   dsv4-w4a8-dspark  DeepSeek-V4-Flash-DSpark-w4a8-*  a3  w4a8       2 dspark
#   glm53-mxfp8       GLM-5.3-Flash-w8a8-mxfp8         a5  w8a8-mxfp  1 mtp
#   glm53-w8a8        GLM-5.3-Flash-w8a8               a3  w8a8       1 mtp
#   glm53-w4a8        GLM-5.3-Flash-w4a8               a3  w4a8       1 mtp
#   generic           anything else                    —   as read    as read
#
# PROFILE=auto picks the row from the checkpoint DIRECTORY NAME, because every fact
# in it is published per checkpoint. The probe then reads the scheme and the draft
# head out of config.json and quant_model_description.json and warns wherever the
# two disagree, so a renamed or repackaged directory shows up before the launch.
# Pin PROFILE to any row to serve a directory whose name does not say what it is.
#
# Where the rows come from. The four released checkpoints are section 3.1 of
# docs/source/tutorials/models/DeepSeek-V4-Flash.md and GLM5.3-Flash.md; HW=a2
# serves the A3 ones on A2 too, differing only in block size. The three community
# W4A8 rows are ModelScope checkpoints: gdydems/DeepSeek-V4-Flash-w4a8-mtp,
# UploadWeight/DeepSeek-V4-Flash-DSpark-w4a8-test1, and for GLM both
# macdoor/GLM-5.3-Flash-w4a8 and japanufo/glm-5.3-flash-w4a8-Ascend, which are
# msModelSlim W4A8 for 910B. The japanufo one keeps three sensitive layers at W8A8,
# so its experts report two schemes; offload binds an adapter per layer and serves
# that, and only the single slot count spanning both widths is worth a warning.
#
# DeepSeek-V4-Flash-0731 is the row to read twice: its config.json declares
# quant_method fp8, but that covers the LINEARS. DeepseekV4FP8Config sends the
# routed experts to the FP8_METHOD/ds_w4a8_moe scheme whenever expert_dtype is fp4,
# which is its default and what the checkpoint says, and that scheme is
# QuantType.W4A8MXFP. So the 950DT release is offloadable, not FP8-block.
#
# The checkpoints are NOT interchangeable between the hardware columns, and
# neither are the KV, indexer and SSM dtypes they are served with — which is the
# whole reason HW exists. Any other checkpoint runs as PROFILE=generic: it serves,
# but no profile knob is filled for it, so OFFLOAD=1 then needs NUM_DEVICE_EXPERTS
# by hand.
#
# ── the quantization axis ────────────────────────────────────────────────────
# Expert offload serves exactly four MoE schemes and refuses every other one by
# adapter lookup before a layer is bound: w4a8-mxfp and w8a8-mxfp on the
# FP8_OPTIMIZED device family (950/A5), w4a8 and w8a8 on the STANDARD family
# (A2, A3, A6). So fp8-block, w4a4-mxfp, w4a16 and an unquantized checkpoint
# serve but cannot be offloaded, and the preflight says so before launching
# rather than at the first routed layer. The scheme also IS the hardware column:
# MXFP and FP8 weights are 950DT, integer weights are A2/A3.
#
# The scheme read is the BACKBONE's routed experts. A description file carries the
# draft head's experts beside them (mtp.*.experts.* next to layers.N.ffn.experts.*)
# and may quantize them differently; only the backbone is offloaded. The file's
# model-wide model_quant_type is not read at all -- a W4A8 checkpoint whose dense
# linears are W8A8 declares W8A8_DYNAMIC there, which is the wrong answer for its
# experts.
#
# ── the speculative-decoding axis ────────────────────────────────────────────
# The draft head is a property of the checkpoint, not of the family: DeepSeek-V4
# checkpoints exist with a DSpark block drafter and with an ordinary MTP head.
# MTP=auto reads which one is there — dspark_target_layer_ids in config.json for
# DSpark, a positive num_nextn_predict_layers for MTP — and serves it. Offload
# admits a narrower set than the engine does: the DSpark draft of a DeepSeek V4
# checkpoint and the MTP head of a GLM-5.3-Flash one, and nothing else. A
# DeepSeek V4 checkpoint carrying an MTP head therefore speculates only with
# OFFLOAD=0, and MTP=auto drops the drafter rather than failing the launch.
#
# Tensor, data, pipeline, expert and context parallelism are each refused by the
# offload admission check, so this is a one-card harness by construction rather
# than by choice.
#
# ───────────────────────────── how to run it ─────────────────────────────────
#   source <your CANN + vllm env script>      # REQUIRED, in this same shell
#   ./moe_offload_aisbench.sh                 # MODEL default, TASKS default, RUN=both
#
#   MODEL=/models/DeepSeek-V4-Flash-0731-w8a8 ./...        # A3 DSv4   (HW resolves to a3)
#   MODEL=/models/GLM-5.3-Flash-w8a8 MTP=auto ./...        # A3 GLM, with its drafter
#   MODEL=/models/GLM-5.3-Flash-w8a8-mxfp8 MTP=auto ./...  # 950DT GLM (HW resolves to a5)
#   MODEL=/models/DeepSeek-V4-Flash-w4a8-mtp MTP=auto ./...        # W4A8, drafter dropped
#   MODEL=/models/DeepSeek-V4-Flash-w4a8-mtp MTP=auto OFFLOAD=0 ./...   # W4A8 with its MTP
#   MODEL=/data/ckpt PROFILE=glm53-w4a8 MTP=auto ./...     # a row pinned for a renamed dir
#   HW=a2 MODEL=/models/DeepSeek-V4-Flash-0731-w8a8 ./...  # same checkpoint, A2 block size
#   CARD=2 PORT=1161 TASKS=gpqa RUN=perf ./...             # second card, performance pass
#   SUBST=1 CACHE_STATS=1 TASKS=gsm8k RUN=acc ./...        # substitution accuracy
#   POOL=1 TASKS=gsm8k RUN=acc ./...                       # upstream expert pool
#   POOL=1 SUBST=1 TASKS=gsm8k RUN=acc ./...               # both together
#   OFFLOAD=0 ./...                                        # all experts resident, the baseline
#   DRY_RUN=1 ./...                                        # print the plan, launch nothing
#
# RUN is acc, perf or both. TASKS is a space-separated subset of the task table
# near the bottom of this file, which is also where each task's dataset, sample
# count and generation settings live. serve.log, the run log, the generated
# AISBench configs and the results all land under OUT_DIR.
#
# ──────────────────────────── how the defaults work ──────────────────────────
# Every knob is a default: set it in the environment, don't edit this file.
# The knobs whose right value is a property of the CHECKPOINT and the CARD rather
# than of the measurement — slot count, context length, KV, indexer and SSM state
# dtypes, block size, quantization, the multimodal budget, the drafter — carry
# the literal `profile` below, and the profile table further down fills them from
# what the model's own config.json says it is. PROFILE picks the family row and
# HW the hardware column; each can be set by hand, and auto resolves PROFILE from
# model_type, and HW from the dtype the checkpoint's own expert scheme names.
set -uo pipefail

# ═════════════════════════════════ EDIT HERE ═════════════════════════════════

# ── what to serve ───────────────────────────────────────────────────────────
MODEL="${MODEL:-/models/DeepSeek-V4-Flash}"
# Which row of the profile table fills the `profile` knobs. auto reads model_type out
# of the checkpoint; generic leaves every one of them to the engine, and is what a
# checkpoint that neither row describes gets.
PROFILE="${PROFILE:-auto}"
# Which COLUMN of that table fills them. The two columns differ in the KV, indexer
# and SSM dtypes their tutorials serve each checkpoint with, and those are not
# interchangeable: fp8 KV on A3 is refused at startup, and int8 KV on 950DT gives up
# the C8 configuration the mxfp8 checkpoint was quantized for. auto reads it off the
# checkpoint, since the expert scheme is the same fact: MXFP weights are 950DT, plain
# int8 weights are A2/A3. a2 differs from a3 only where a tutorial gives it its own
# value. There is no 310P column — the COMPATIBILITY family has no quantized
# routed-expert scheme for offload to wrap.
HW="${HW:-auto}"
SERVED_NAME="${SERVED_NAME-profile}"
TOKENIZER="${TOKENIZER:-${MODEL}}"
DATASETS_CACHE="${DATASETS_CACHE:-${HOME}/moe_benchmarks}"   # absolute
HF_HOME="${HF_HOME:-${DATASETS_CACHE}/.hf_home}"
CARD="${CARD:-0}"
PORT="${PORT:-7001}"

# ── expert offload ──────────────────────────────────────────────────────────
# The engine requires top_k <= slots < num_experts, and replays a captured decode
# graph only while tokens * top_k <= slots.
OFFLOAD="${OFFLOAD:-1}"
NUM_DEVICE_EXPERTS="${NUM_DEVICE_EXPERTS-profile}"   # per profile; the one knob worth sweeping
# Free 2 MiB blocks the preflight wants to see in /proc/buddyinfo before launching, counted
# on the smallest NUMA node, since that is where a single allocation can be served from. The
# driver backs pinned host memory with compound pages of that size, so the expert store
# needs blocks of that order and not merely free bytes. 1024 is four times the largest
# single pinned request the engine makes, a 32-expert chunk of one layer's gate-and-up
# tensor. 0 skips the check.
BUDDY_WARN="${BUDDY_WARN:-1024}"
# Decode cache hit-rate table per routed MoE layer. After the last pass this script asks
# the engine for it over /collective_rpc, which logs it, and then lifts the table back out
# of serve.log. The engine reports at teardown too, but EngineCore on this host does not
# service its shutdown signal, so that path is only a fallback. Requires OFFLOAD, and a
# tree that knows the key — the preflight refuses the run before launching when it does not.
CACHE_STATS="${CACHE_STATS:-0}"
# Resident-expert substitution: serve a low-confidence routed expert that is not in
# a slot with a similarly scored one that is, skipping its transfer. On or off only --
# the engine compares scores within a band it fixes at 4%, which is not a serving knob.
# Requires OFFLOAD, and a tree that knows the key, which the preflight checks. Outputs
# then differ from exact offload, so an accuracy run is the point of setting it.
# NOTE the hit-rate table becomes post-substitution when this is on, so comparing
# against exact means a second run, not a second column.
SUBST="${SUBST:-0}"
# Upstream's DSpark expert-pool routing: POOL=1 caps how many DISTINCT experts one
# verification step can activate, so fewer expert weights have to be fetched for it. The
# leading PROTECTED_POSITIONS tokens of each request's verification window -- its anchor
# first -- keep native routing and contribute their top_k to a candidate pool shared by
# the whole batch; every token behind them contributes SUFFIX_EXPERTS candidates and then
# picks its own top_k out of that pool alone. 2 and 2 ("P2E2") is upstream's own setting
# -- its tests, its docs example and every number it published -- so that is what these
# default to; sweep from there. PROTECTED_POSITIONS counts tokens, anchor included, and
# must be in [1, 1 + NUM_SPEC_TOKENS]; SUFFIX_EXPERTS is bounded by the pool operator's
# own six routed experts per token rather than by this checkpoint's top_k, and 0 is
# valid. Needs OFFLOAD, the dspark drafter, and a tree that knows the keys -- the
# preflight checks all three.
# This is the same ground as SUBST approached from the other end: the pool prunes what
# a token MAY route to before routing, substitution redirects what it got
# once routed. Both are lossy. They can now run together: a restricted verification row
# keeps exact offload, because its routes are the pool's shared candidates rather than
# its own best by score, so it has nothing substitution can measure. Comparing the two
# still means separate runs with everything else held still.
POOL="${POOL:-0}"
PROTECTED_POSITIONS="${PROTECTED_POSITIONS:-2}"
SUFFIX_EXPERTS="${SUFFIX_EXPERTS:-2}"

# ── activation dump ───────────────────────────────────────────────────────
# One file per generated token, for training the expert-prefetch predictors. The
# engine refuses the combinations that silently produce nothing (graph mode,
# several sequences, prefix caching, speculative decoding), so a capture needs
# ENFORCE_EAGER=1 MAX_NUM_SEQS=1 ENABLE_PREFIX_CACHING=0 MTP=0 -- which is what
# ai_predictor_dump.sh pins. These keys go into the SAME --additional-config
# object as the offload ones: a second occurrence of the flag would win outright
# and silently drop expert_offload_config, which is what keeps the model on one
# card. Needs a tree that knows the keys.
DUMP="${DUMP:-0}"
DUMP_DIR="${DUMP_DIR:-}"                  # required when DUMP=1; one corpus per root
DUMP_MAX_TOKENS="${DUMP_MAX_TOKENS:-0}"   # token files per sequence; 0 = unlimited
# Asserted against the family the engine derives from the loaded architecture, so
# a corpus script pointed at the wrong checkpoint fails at startup instead of
# capturing the wrong taps. Empty leaves the engine to derive it unchecked.
DUMP_FAMILY="${DUMP_FAMILY:-}"
# Path component only, so two checkpoints of one family keep separate roots. Not
# sent to the engine: the dump's own provenance is family/quantization.
DUMP_MODEL_TAG="${DUMP_MODEL_TAG:-}"

# ── batch and lengths ───────────────────────────────────────────────────────
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"         # also the AISBench request batch
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.93}"
MAX_MODEL_LEN="${MAX_MODEL_LEN-profile}"
MAX_OUTPUT_LEN="${MAX_OUTPUT_LEN:-}"      # empty = MAX_MODEL_LEN - the task's max_in

# ── KV cache ────────────────────────────────────────────────────────────────
# Both the dtype and the block size change the KV footprint and therefore how much
# room the expert store has, so a run compared against an older one must match them —
# which is why each checkpoint pins its own in its profile rather than sharing one.
# Empty = flag omitted (engine default); an unsupported dtype is refused at startup
# with the backend's own list. The Ascend platform may still align BLOCK_SIZE to a size the
# selected backend's kernels take: the cache config in serve.log is the authority.
KV_CACHE_DTYPE="${KV_CACHE_DTYPE-profile}"
BLOCK_SIZE="${BLOCK_SIZE-profile}"
# Sparse-attention indexer K cache dtype, independent of KV_CACHE_DTYPE. Empty = auto;
# the dtypes a backend implements differ per checkpoint, so this one is per profile too
# — mxfp4 is refused by the DeepSeek V4 indexer, and the card's `use_fp4_indexer_cache`
# key does not exist in this vllm at all.
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE-profile}"
# Mamba/SSM state cache dtype, for the hybrid-attention checkpoints that have one.
# Empty = auto (the engine takes the model dtype). The GLM-5.3-Flash A3 example pins
# bfloat16; nothing in the 950DT examples sets it.
MAMBA_SSM_DTYPE="${MAMBA_SSM_DTYPE-profile}"

# ── speculative decoding ────────────────────────────────────────────────────
# auto = the drafter this checkpoint itself carries, read out of its config.json
# rather than assumed from its family, since DeepSeek-V4 checkpoints ship either
# kind. The numbers stay for pinning one explicitly; one that the checkpoint does
# not carry, or that offload does not admit for it, is refused below rather than
# at launch.
MTP="${MTP:-0}"                           # 0 off | auto | 1 mtp | 2 dspark
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-}"    # empty = method default
# Colonless ${VAR-default}: an explicitly EMPTY value is meaningful here (it omits
# the key and lets vllm decide), so it must not fall back to greedy.
DRAFT_SAMPLE_METHOD="${DRAFT_SAMPLE_METHOD-greedy}"
SPEC_EAGER="${SPEC_EAGER:-1}"             # the DRAFTER's eagerness; offload requires it

# ── graphs and scheduling ───────────────────────────────────────────────────
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"       # 1 = no graphs: accuracy parity, not a latency baseline
# Not offload requirements — the engine admits either — so these are measurement
# choices. Both are emitted as explicit flags, because for both of them "flag not
# passed" means ENABLED.
ASYNC_SCHED="${ASYNC_SCHED:-1}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"

# ── model-family flags ──────────────────────────────────────────────────────
# Empty = the flag is omitted; an unregistered name fails at startup. THINK=1 without
# REASONING_PARSER returns no reasoning_content.
TOKENIZER_MODE="${TOKENIZER_MODE:-}"
TOOL_PARSER="${TOOL_PARSER:-}"            # also sends --enable-auto-tool-choice
# Deliberately NOT per profile, unlike the knobs below: a reasoning parser moves
# reasoning out of `content` into `reasoning_content`, which changes what the scorer is
# handed on every run and not only on a thinking one, so a profile cannot turn it on
# behind a measurement. DeepSeek-V4 uses deepseek_v4, GLM-5.3-Flash uses glm47.
REASONING_PARSER="${REASONING_PARSER:-}"
# A ModelSlim checkpoint declares its quantization in quant_model_description.json
# instead of in config.json, and only vllm-ascend reads that file — from
# NPUPlatform.check_and_update_config, which runs after SpeculativeConfig has already
# built the draft ModelConfig from the target's still-unset quantization. The draft is
# then constructed quantized (it reads the target's quant_config) but believes itself
# unquantized, which is exactly what arms vLLM's strict "every parameter came from the
# checkpoint" tracking for the draft alone; the zero-filled ModelSlim norm biases it
# cannot fill then abort the load naming the MTP layer. Passing the flag resolves the
# target's quantization before the draft config exists, so the draft inherits it. The
# default is therefore the presence of that file, not a guess per model family: empty
# only when the checkpoint has none, or when it is cleared here on purpose.
QUANTIZATION="${QUANTIZATION-profile}"
# --limit-mm-per-prompt, for a checkpoint whose architecture carries a vision tower.
# These tasks are text-only, but the memory profiler still budgets a full-size dummy
# image AND video per request unless told not to, and on one card that comes out of the
# same pool as the KV cache and the expert store.
MM_LIMIT="${MM_LIMIT-profile}"
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:-}"  # appended to vllm serve verbatim, word-split

# ── what to measure ─────────────────────────────────────────────────────────
TASKS="${TASKS:-gsm8k gpqa}"              # space or comma separated
RUN="${RUN:-both}"                        # acc | perf | both
THINK="${THINK:-0}"
THINK_EFFORT="${THINK_EFFORT:-high}"      # high | max, read only when THINK=1
# TOTALS per task, divided by the preset's `parts`. Empty = preset, 0 = everything.
NUM_PROMPTS="${NUM_PROMPTS:-}"
PERF_PROMPTS="${PERF_PROMPTS:-30}"
TEMPERATURE="${TEMPERATURE:-}"            # acc pass only; empty = preset
TOP_P="${TOP_P:-}"
AVG_N="${AVG_N:-}"

# ── the engine's runtime environment ────────────────────────────────────────
# Exported for the server and ais_bench. They live here rather than in
# run_container.sh because docker fixes -e at container creation, and a value that
# shaped a measurement belongs with the measurement. Empty = not exported at all.
OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1024}"
PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
VLLM_SERVER_DEV_MODE="${VLLM_SERVER_DEV_MODE:-1}"
# An offload decode step is slow enough that the stock timeouts fire on a healthy run.
VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-10000}"
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-30000}"
# The window the API server's process manager leaves EngineCore between SIGTERM and
# SIGKILL. vllm resolves it to ZERO unless this variable is set in the environment --
# an unset variable does not get the 5 it documents as its default. Measured on this
# host, EngineCore does not run its signal handler even with the window granted (it is
# force-killed at the end of it, having logged nothing), so the window currently buys
# only the chance of a clean release of the pinned host expert store, and the cache-hit
# table is fetched over /collective_rpc before any signal is sent instead.
VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS:-120}"
ASCEND_CONNECT_TIMEOUT="${ASCEND_CONNECT_TIMEOUT:-10000}"
ASCEND_TRANSFER_TIMEOUT="${ASCEND_TRANSFER_TIMEOUT:-10000}"
VLLM_VERSION="${VLLM_VERSION:-}"          # vllm-ascend branches on it; a stale pin misroutes code
VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-}"
ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-}"   # debug only: ACL graph rejects it
VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-}"

# ── host, logging, plumbing ─────────────────────────────────────────────────
CLEAN_PLOG="${CLEAN_PLOG:-0}"           # 1 = wipe ~/ascend/log/debug/plog first
UNSET_PROXY="${UNSET_PROXY:-0}"         # an `hf:` dataset still needs the proxy
TOKENIZER_CHECK="${TOKENIZER_CHECK:-1}"
SEED="${SEED:-1024}"
WAIT="${WAIT:-1000}"                    # seconds to wait for /health
OUT_DIR="${OUT_DIR:-$PWD/aisbench_results/$(date +%Y%m%d_%H%M%S)}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_SERVE="${SKIP_SERVE:-0}"           # reuse whatever already listens on PORT

# ── task presets ────────────────────────────────────────────────────────────
# acc_n and avg_n are settings; parts and items are facts about the dataset, and
# get is a note on where to download it.
# acc_n is PER sub-dataset, because that is what --num-prompts takes, and `parts`
# is how many sub-datasets the config expands into; acc_n='-' means all of them.
# avg_n is sized so acc_n * parts * avg_n ~ 900, odd so cons@n cannot tie.
# max_in is a HARD input cap: prompt + max_tokens over the context is REFUSED.
#
# Every row names a config ais_bench ships; the resolver below dies if the installed
# release does not have it, so a row is never a silent no-op. Two of them need more
# than the samples: ifbench imports nltk corpora (its README names the gh-pages zip
# and the unpack path), and livecodebench EXECUTES every generated program locally,
# four at a time with a 500 s cap, so its accuracy pass is CPU-bound long after the
# server has gone quiet.
#
# The two livecodebench rows name configs from different ais_bench releases -- the
# lite row from this one, the v6 row from the release the dump corpora were first
# collected under. The resolver below dies naming the config when it is not
# installed; `ls "${PKG_CFG}"/datasets | grep -i livecodebench` lists what is.
# task | dataset | temp | top_p | max_in | acc_n | avg_n | parts | items | get
PRESETS="
gsm8k            | gsm8k_gen_0_shot_cot_chat_prompt                 | 1.0 | 0.95 | 4096 | -  | 1  | 1  | 1319  | oss
gpqa             | gpqa_gen_0_shot_cot_chat_prompt                  | 1.0 | 0.95 | 8192 | -  | 5  | 1  | 198   | oss
mmlu_pro         | mmlu_pro_gen_0_shot_str                          | 1.0 | 0.95 | 4096 | 65 | 1  | 14 | 12032 | oss
bbh              | bbh_gen_3_shot_cot_chat                          | 1.0 | 0.95 | 8192 | 33 | 1  | 27 | 6511  | oss
aime2025         | aime2025_gen_0_shot_chat_prompt                  | 1.0 | 0.95 | 4096 | -  | 11 | 1  | 30    | oss
aime2026         | aime2026_gen_0_shot_chat_prompt                  | 1.0 | 0.95 | 4096 | -  | 11 | 1  | 30    | hf:math-ai/aime26
math500          | math500_gen_0_shot_cot_chat_prompt               | 1.0 | 0.95 | 4096 | -  | 3  | 1  | 500   | oss
humaneval        | humaneval_gen_0_shot                             | 1.0 | 0.95 | 4096 | -  | 7  | 1  | 164   | oss
livecodebench    | livecodebench_code_generate_lite_gen_0_shot_chat | 1.0 | 0.95 | 8192 | -  | 3  | 1  | 268   | hf:livecodebench/code_generation_lite
livecodebench_v6 | livecodebench_0_shot_chat_v6                     | 1.0 | 0.95 | 8192 | -  | 5  | 1  | 175   | hf:livecodebench/code_generation_lite
mgsm             | mgsm_gen_0_shot_cot_chat_prompt                  | 1.0 | 0.95 | 4096 | 82 | 1  | 11 | 2750  | hf:juletxara/mgsm@f52417ca77bd71e9888ddc29f92587660725d2b4
cmmlu            | cmmlu_gen_0_shot_cot_chat_prompt                 | 1.0 | 0.95 | 4096 | 14 | 1  | 67 | 11582 | oss
race_high        | race_high_gen_5_shot_cot_chat                    | 1.0 | 0.95 | 8192 | -  | 1  | 1  | 3498  | oss
xsum             | Xsum_gen_0_shot_chat                             | 1.0 | 0.95 | 8192 | -  | 1  | 1  | 999   | oss
openperfectblend | custom_qa_gen                                    | 1.0 | 0.95 | 4096 | -  | 1  | 1  | 320   | hf:mlabonne/open-perfectblend@af60f3c18201652a83a93f46fcfee1b646ba3df7
ifeval           | ifeval_0_shot_gen_str                            | 1.0 | 0.95 | 4096 | -  | 1  | 1  | 541   | oss
ifbench          | ifbench_0_shot_gen_str                           | 1.0 | 0.95 | 4096 | -  | 3  | 1  | 300   | hf:allenai/IFBench_test
"

# ══════════════════════════ DO NOT EDIT BELOW THIS LINE ══════════════════════

CUDAGRAPH_MODE=FULL_DECODE_ONLY
PERF_TEMP=0.0
AIS_MAX_OUT=131072   # ais_bench refuses a model config outside (0, this] before sending anything
ENGINE_GRACE=45      # EngineCore alone, to release the pinned host store
REAP_WAIT=180        # then the rest, before SIGKILL

ENV_EXPORTS=( OMP_NUM_THREADS OMP_PROC_BIND TASK_QUEUE_ENABLE HCCL_OP_EXPANSION_MODE
              HCCL_BUFFSIZE PYTORCH_NPU_ALLOC_CONF VLLM_SERVER_DEV_MODE
              VLLM_ENGINE_READY_TIMEOUT_S VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
              VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS
              ASCEND_CONNECT_TIMEOUT ASCEND_TRANSFER_TIMEOUT VLLM_VERSION
              VLLM_LOGGING_LEVEL ASCEND_LAUNCH_BLOCKING VLLM_WORKER_MULTIPROC_METHOD )

die()  { echo "ERROR: $*" >&2; exit 1; }
warn() { echo "  warn    : $*" >&2; }
gib()  { awk -v b="${1:-0}" 'BEGIN{printf "%.1f", b/1073741824}'; }
show() { printf '  $ '; printf '%q ' "$@"; echo; }
pint()   { [[ "${!1}" =~ ^[1-9][0-9]*$ ]] || die "$1 must be a positive integer, got '${!1}'"; }
uint()   { [[ "${!1}" =~ ^(0|[1-9][0-9]*)$ ]] || die "$1 must be 0 or a positive integer, got '${!1}'"; }
bool01() { [[ "${!1}" =~ ^[01]$ ]] || die "$1 must be 0 or 1, got '${!1}'"; }
oneof()  { local n="$1"; shift; [[ " $* " == *" ${!n} "* ]] || die "$n must be one of: $*, got '${!n}'"; }
# Give a knob still holding the literal `profile` this checkpoint's value. The
# colonless ${VAR-profile} defaults above are what make this work: a name the
# environment set to the EMPTY string never reaches here, so clearing a knob keeps
# meaning "omit the flag and take the engine's own default".
from_profile() { [[ "${!1}" == profile ]] && printf -v "$1" '%s' "${2-}"; return 0; }

# NOT curl: an env script that puts ${CONDA_PREFIX}/lib first makes /usr/bin/curl
# die in the loader, which is indistinguishable from "server not ready".
http_req() {   # <timeout> <url> [body]
  python3 - "${1}" "${2}" "${3-}" <<'REQ'
import sys, urllib.error, urllib.request
timeout, url, body = float(sys.argv[1]), sys.argv[2], sys.argv[3]
req = urllib.request.Request(url)
if body:
    req.data = body.encode(); req.add_header("Content-Type", "application/json")
try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        sys.stdout.write(r.read().decode("utf-8", "replace"))
except urllib.error.HTTPError as e:
    sys.stderr.write("HTTP %s %s\n" % (e.code, e.reason)); sys.exit(22)
except Exception as e:
    sys.stderr.write("%s\n" % (e,)); sys.exit(7)
REQ
}

# ── environment ─────────────────────────────────────────────────────────────
export ASCEND_RT_VISIBLE_DEVICES="${CARD}"
for v in "${ENV_EXPORTS[@]}"; do [[ -n "${!v}" ]] && export "${v}=${!v}"; done
(( UNSET_PROXY )) && unset http_proxy https_proxy ftp_proxy all_proxy \
                           HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
# run_container.sh's bootstrap vars: vllm warns about every VLLM_ name it does not
# know, so drop them before the engine starts.
unset VLLM_FROM VLLM_DIR VLLM_ASCEND_DIR
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"; export NO_PROXY="${no_proxy}"
export AIS_BENCH_DATASETS_CACHE="${DATASETS_CACHE}"
export HF_HOME

RUN_LOG="${OUT_DIR}/run.log"; SERVE_LOG="${OUT_DIR}/serve.log"
# The server runs from OUT_DIR so its own artifacts are per run; pin local paths first.
[[ -d "${MODEL}" ]]     && MODEL="$(cd "${MODEL}" && pwd)"
[[ -d "${TOKENIZER}" ]] && TOKENIZER="$(cd "${TOKENIZER}" && pwd)"
CFG_ROOT="${OUT_DIR}/configs"; CFG_DIR="${CFG_ROOT}/models"
HEALTH_URL="http://127.0.0.1:${PORT}/health"
SERVE_PID=""; SERVE_SID=""; TAIL_PID=""
TOPK=""; NUM_EXPERTS=""; WEIGHT_BYTES=""; MODEL_TYPE=""; CAPTURE_BOUND=""
ARCH=""; MULTIMODAL=0; QUANT_DESC=0; QUANT_SCHEME=""; QUANT_KIND=""; SPEC_WIDTH=""
CKPT_SPEC=""; OFFLOAD_SPEC=""; FAMILY=""; NAME_HW=""; NAME_SCHEME=""; NAME_SPEC=""; SLOT_BITS=""
# Filled by the preflight from the engine itself, not from this file's assumptions.
ASCEND_PKG=""; ASCEND_DIR=""; ASCEND_HEAD=""; OFFLOAD_KEYS=""

# ── validation and derived values ───────────────────────────────────────────
# There is no `set -e`, so everything feeding arithmetic is validated here: a
# non-numeric value evaluates to 0 and the run would continue, silently wrong.
# The flags come first because the model probe below branches on OFFLOAD, and the
# numbers after it, because the profile is what fills some of them.
for v in OFFLOAD THINK ENFORCE_EAGER ENABLE_PREFIX_CACHING ASYNC_SCHED SPEC_EAGER \
         DRY_RUN SKIP_SERVE CLEAN_PLOG UNSET_PROXY TOKENIZER_CHECK CACHE_STATS SUBST POOL; do bool01 "${v}"; done

# ── this model's facts, and this model's defaults ───────────────────────────
# One file serves both checkpoints because every difference between them is a
# DEFAULT and not a second code path. One pass over config.json answers all of it:
# which profile applies, the slot bounds the engine enforces, whether a vision tower
# needs its budget clamped, whether the weights are a ModelSlim checkpoint, and how
# much host RAM the pinned expert store will want.
if [[ -r "${MODEL}/config.json" ]]; then
  IFS='|' read -r TOPK NUM_EXPERTS WEIGHT_BYTES MODEL_TYPE ARCH MULTIMODAL QUANT_DESC \
    QUANT_SCHEME SPEC_WIDTH CKPT_SPEC \
    < <(python3 -I - "${MODEL}" <<'PY'
import json, os, sys
# `IFS='|' read` takes exactly one LF-terminated line, and the last field is the one
# that would otherwise carry the platform's line ending into shell arithmetic.
sys.stdout.reconfigure(newline="\n")
d = sys.argv[1]
c = json.load(open(os.path.join(d, "config.json")))
t = c.get("text_config") or c.get("hf_text_config") or {}
def key(*names):
    for n in names:
        v = c.get(n, t.get(n))
        if v is not None:
            return v
    return ""
arch = (c.get("architectures") or [""])[0]
names = []
for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
    p = os.path.join(d, index)
    if os.path.exists(p):
        names = sorted(set(json.load(open(p)).get("weight_map", {}).values())); break
names = names or [n for n in os.listdir(d) if n.endswith((".safetensors", ".bin"))]
# Which scheme the ROUTED EXPERTS were quantized to, read from whichever file the
# checkpoint declares its quantization in. A ModelSlim one writes a scheme name per
# quantized parameter, so the experts' own entries are what to read, and its
# model-wide model_quant_type is the fallback for a description that keys them some
# other way. Every other checkpoint puts a quantization_config in config.json, which
# is the file vLLM reads and the reason DeepSeek-V4-Flash-0731 and a
# compressed-tensors checkpoint need no --quantization flag. One canonical name
# comes out, because the same name answers two questions: which hardware column the
# weights belong to, and whether expert offload has an adapter for them.
#
# MXFP before bit width, since W8A8_MXFP8 is not a W8A8 scheme. Names come from
# vllm_ascend/quantization: quant_parser.py, configs/modelslim_config.py and
# configs/compressed_tensors_config.py, which is also where FLOAT means a parameter
# ModelSlim left alone.
CANONICAL = (
    ("W4A8_MXFP", "w4a8-mxfp"),
    ("W8A8_MXFP", "w8a8-mxfp"),
    ("W4A4_MXFP", "w4a4-mxfp"),
    ("W4A16_MXFP", "w4a16-mxfp"),
    ("W8A8FP8", "w8a8-fp8"),
    ("W4A8", "w4a8"),
    ("W8A8", "w8a8"),
    ("W4A16", "w4a16"),
)


def canonical(schemes):
    """One harness name per scheme, '+'-joined when the experts disagree.

    A mixed set is reported rather than reduced: expert offload binds one adapter
    for the whole layer, so two schemes across the experts is a fact the caller
    has to see, not one to pick a winner from.
    """
    found = set()
    for scheme in schemes:
        for probe, name in CANONICAL:
            if probe in scheme:
                found.add(name)
                break
    return "+".join(sorted(found))


def compressed_tensors_schemes(q):
    """Name each config_group's scheme the way vllm-ascend reads it.

    Close enough to compressed_tensors_config.py for the three questions asked
    here -- hardware column, offload adapter, what to print -- without repeating
    its full per-layer resolution: the compression format says whether the group
    is MXFP, and the bit widths and dtypes say the rest.
    """
    out = set()
    model_format = str(q.get("format", "")).lower()
    groups = [g for g in (q.get("config_groups") or {}).values() if isinstance(g, dict)]
    # A checkpoint that quantizes its dense linears and its routed experts
    # differently lists both here, and only the experts' group is this harness's
    # business. Fall back to every group when none of them names the experts.
    experts_only = [
        g for g in groups
        if any("expert" in str(target).lower() for target in (g.get("targets") or ()))
    ]
    for g in experts_only or groups:
        w = g.get("weights") or {}
        a = g.get("input_activations") or {}
        group_format = str(g.get("format") or model_format).lower()
        w_bits, a_bits = w.get("num_bits"), a.get("num_bits")
        w_type = str(w.get("type", "")).lower()
        a_type = str(a.get("type", "")).lower()
        if "mxfp4" in group_format:
            # Weight-only MXFP4 included: the Ascend W4A8 backend quantizes the
            # activations to MXFP8 at runtime, so only an explicit 4 is W4A4.
            out.add("W4A4_MXFP4" if a_bits == 4 else "W4A8_MXFP")
        elif "mxfp8" in group_format:
            out.add("W8A8_MXFP8")
        elif w_bits == 4 and a_bits == 8:
            out.add("W4A8_DYNAMIC")
        elif w_bits == 8 and a_bits == 8:
            out.add("W8A8FP8_DYNAMIC" if w_type == "float" and a_type == "float" else "W8A8_DYNAMIC")
        elif w_bits == 4 and a_bits is None:
            out.add("W4A16")
    return out


def is_draft(k):
    """The draft head's own experts, which are not offloaded.

    Its weights sit beside the backbone's in one description -- mtp.0.ffn.experts.*
    next to layers.N.ffn.experts.* -- and a checkpoint may quantize them to a
    different scheme than the backbone (keeping the draft at W8A8 while the
    backbone goes to W4A8 is a published recipe). Only the backbone is offloaded,
    so only the backbone's scheme is the one to read.
    """
    return k.startswith("mtp.") or ".mtp." in k


description = os.path.join(d, "quant_model_description.json")
scheme = ""
if os.path.exists(description):
    # Not model_quant_type: a W4A8 checkpoint whose dense linears are W8A8 declares
    # the model-wide type as W8A8_DYNAMIC, so it names the wrong scheme for the
    # experts. The experts' own entries are the only ones that answer this.
    schemes = {
        str(v).upper()
        for k, v in json.load(open(description)).items()
        if isinstance(v, str) and ".experts." in str(k) and not is_draft(str(k))
    }
    schemes.discard("FLOAT")
    scheme = canonical(schemes)
else:
    q = c.get("quantization_config") or t.get("quantization_config") or {}
    scheme = canonical(compressed_tensors_schemes(q))
    if not scheme:
        # The native FP8 checkpoints declare the recipe in the method name alone,
        # and the method covers the LINEARS only: DeepseekV4FP8Config sends the
        # routed experts to the FP8_METHOD/ds_w4a8_moe scheme when expert_dtype is
        # fp4, its default, which is QuantType.W4A8MXFP and an offloadable scheme.
        # mxfp8 before fp8, since it contains it.
        method = str(q.get("quant_method", "")).lower()
        expert_dtype = str(key("expert_dtype") or q.get("expert_dtype") or "").lower()
        if "mxfp8" in method:
            scheme = "w8a8-mxfp"
        elif "fp8" in method:
            if "deepseek_v4" in str(key("model_type") or "").lower() and expert_dtype in ("", "fp4"):
                scheme = "w4a8-mxfp"
            else:
                scheme = "fp8-block"

# Which draft head the checkpoint carries. Not a property of the family: the
# DeepSeek-V4-Flash checkpoints exist with either. vllm-ascend gates the DSpark
# draft on dspark_target_layer_ids being present in the TARGET config
# (patch/platform/patch_speculative_config.py returns early without it) and builds
# every MTP head from a positive num_nextn_predict_layers, so those two keys are
# the test. DSpark first: its weights live under the same mtp.* namespace, so a
# DSpark checkpoint may declare both.
if key("dspark_target_layer_ids"):
    spec = "dspark"
elif (key("num_nextn_predict_layers") or 0) > 0:
    spec = "mtp"
else:
    spec = ""
print("%s|%s|%s|%s|%s|%d|%d|%s|%s|%s" % (
    key("num_experts_per_tok"),
    key("n_routed_experts", "num_experts", "num_local_experts"),
    sum(os.path.getsize(os.path.join(d, n)) for n in names),
    key("model_type"), arch,
    1 if ("vision_config" in c or arch.endswith("ForConditionalGeneration")) else 0,
    1 if os.path.exists(description) else 0,
    scheme,
    # The DSpark drafter's verification width. The DeepSeek-V4-Flash card says to
    # take num_speculative_tokens from the checkpoint, and this is where it says it.
    key("dspark_block_size") if spec == "dspark" else "",
    spec))
PY
)
elif (( OFFLOAD )); then
  die "no readable config.json under MODEL=${MODEL}: offload needs top_k and num_experts from it"
else
  warn "no readable config.json under MODEL=${MODEL}, so PROFILE=auto resolves to generic and
            every profile knob falls back to the engine's own default."
fi

# Which published checkpoint this is. The three facts a profile carries -- family,
# expert scheme and draft head -- are published per checkpoint, and the directory
# name is what the caller has in hand, so auto reads the name. The probe above read
# the same facts out of the checkpoint itself; the cross-check below warns wherever
# the two disagree, which is how a checkpoint that is not packaged the way its name
# says shows up before the launch rather than during it.
if [[ "${PROFILE}" == auto ]]; then
  # Lower-cased with every separator squeezed out, so one pattern covers the
  # published name, an abbreviation of it and whatever the directory was renamed to:
  # DeepSeek-V4-Flash-DSpark-w4a8-test1 and dsv4_w4a8_dspark_test both become a
  # string holding deepseekv4flash-or-dsv4, w4a8 and dspark.
  N="$(basename "${MODEL}" | tr '[:upper:]' '[:lower:]' | tr -d '._ -')"
  case "${N}" in
    *deepseekv4flash*|*dsv4*)
      case "${N}" in
        *w4a8*|*w8a8*)
          # A quantized DeepSeek row: the scheme is in the name, and so is the
          # drafter, except that these checkpoints default to the DSpark one.
          case "${N}" in
            *w8a8*)                  PROFILE=dsv4-w8a8 ;;
            *mtp*)                   PROFILE=dsv4-w4a8-mtp ;;
            *)                       PROFILE=dsv4-w4a8-dspark ;;
          esac ;;
        # No scheme in the name is the 0731 release itself, whose experts are MXFP4.
        *)                           PROFILE=dsv4-mxfp ;;
      esac ;;
    *glm53flash*|*glm53*)
      case "${N}" in
        *mxfp*)                      PROFILE=glm53-mxfp8 ;;
        *w4a8*)                      PROFILE=glm53-w4a8 ;;
        *)                           PROFILE=glm53-w8a8 ;;
      esac ;;
    *)                               PROFILE=generic ;;
  esac
fi
oneof PROFILE dsv4-mxfp dsv4-w8a8 dsv4-w4a8-mtp dsv4-w4a8-dspark \
              glm53-mxfp8 glm53-w8a8 glm53-w4a8 generic

# What each published checkpoint is, from the tutorials for the four released ones
# and from the model cards for the three community W4A8 ones. SLOT_BITS is the
# expert width the row's NUM_DEVICE_EXPERTS below was sized against, which is the
# only thing the slot count has to be compared with.
case "${PROFILE}" in
  # DeepSeek-V4-Flash-0731. quant_method fp8 covers the LINEARS; the routed experts
  # go to FP8_METHOD/ds_w4a8_moe, which is QuantType.W4A8MXFP, so this checkpoint
  # offloads on 950DT like the other three.
  dsv4-mxfp)        FAMILY=dsv4;    NAME_HW=a5; NAME_SCHEME=w4a8-mxfp; NAME_SPEC=dspark; SLOT_BITS=4 ;;
  dsv4-w8a8)        FAMILY=dsv4;    NAME_HW=a3; NAME_SCHEME=w8a8;      NAME_SPEC=dspark; SLOT_BITS=4 ;;
  # gdydems/DeepSeek-V4-Flash-w4a8-mtp: an ordinary MTP head, not a DSpark drafter.
  dsv4-w4a8-mtp)    FAMILY=dsv4;    NAME_HW=a3; NAME_SCHEME=w4a8;      NAME_SPEC=mtp;    SLOT_BITS=4 ;;
  # UploadWeight/DeepSeek-V4-Flash-DSpark-w4a8-test1 and its siblings.
  dsv4-w4a8-dspark) FAMILY=dsv4;    NAME_HW=a3; NAME_SCHEME=w4a8;      NAME_SPEC=dspark; SLOT_BITS=4 ;;
  glm53-mxfp8)      FAMILY=glm53;   NAME_HW=a5; NAME_SCHEME=w8a8-mxfp; NAME_SPEC=mtp;    SLOT_BITS=8 ;;
  glm53-w8a8)       FAMILY=glm53;   NAME_HW=a3; NAME_SCHEME=w8a8;      NAME_SPEC=mtp;    SLOT_BITS=8 ;;
  # macdoor/GLM-5.3-Flash-w4a8 and japanufo/glm-5.3-flash-w4a8-Ascend, both
  # msModelSlim W4A8. The second keeps three sensitive layers at W8A8, so its
  # experts report two schemes and the offload check below admits that.
  glm53-w4a8)       FAMILY=glm53;   NAME_HW=a3; NAME_SCHEME=w4a8;      NAME_SPEC=mtp;    SLOT_BITS=8 ;;
  generic)          FAMILY=generic ;;
esac

# The checkpoint's own answer wins where the probe could read one, since that is
# what the engine binds; the row answers for what the probe cannot see. A
# disagreement is worth saying out loud either way.
if [[ -n "${QUANT_SCHEME}" && -n "${NAME_SCHEME}" && "${QUANT_SCHEME}" != "${NAME_SCHEME}" \
      && "+${QUANT_SCHEME}+" != *"+${NAME_SCHEME}+"* ]]; then
  warn "PROFILE=${PROFILE} expects ${NAME_SCHEME} experts and this checkpoint declares
            ${QUANT_SCHEME}. Serving what the checkpoint says. Pin PROFILE or HW by hand if the
            directory was renamed, or check that the weights are the ones the name claims."
fi
[[ -z "${QUANT_SCHEME}" ]] && QUANT_SCHEME="${NAME_SCHEME}"
if [[ -n "${CKPT_SPEC}" && -n "${NAME_SPEC}" && "${CKPT_SPEC}" != "${NAME_SPEC}" ]]; then
  warn "PROFILE=${PROFILE} expects a '${NAME_SPEC}' draft head and this checkpoint's config.json
            declares '${CKPT_SPEC}'. Serving what the checkpoint says."
fi
[[ -z "${CKPT_SPEC}" ]] && CKPT_SPEC="${NAME_SPEC}"

# The hardware column is the expert scheme restated: MXFP and FP8 weights are 950DT
# and integer weights are A2/A3, which are exactly the two sets of dtypes the
# tutorials pair with each. Only a checkpoint that declares no scheme at all leaves
# it unresolved, and then only a profile that has a hardware column to pick needs
# it said out loud.
case "${QUANT_SCHEME}" in
  "")            QUANT_KIND="" ;;
  *mxfp*|*fp8*)  QUANT_KIND=mxfp ;;
  *)             QUANT_KIND=int ;;
esac
if [[ "${HW}" == auto && -n "${NAME_HW}" ]]; then
  HW="${NAME_HW}"
elif [[ "${HW}" == auto ]]; then
  case "${QUANT_KIND}" in
    mxfp) HW=a5 ;;
    int)  HW=a3 ;;
    *)
      if [[ "${FAMILY}" == generic ]]; then
        HW=a5   # unused: every profile knob is empty on this row
      else
        die "cannot tell which hardware PROFILE=${PROFILE} should be served for: no expert scheme
       under MODEL=${MODEL} (neither quant_model_description.json nor a quantization_config in
       config.json names one), and the KV, indexer and SSM dtypes differ between 950DT and
       A2/A3. Set HW=a5, HW=a3 or HW=a2."
      fi
      ;;
  esac
fi
oneof HW a2 a3 a5

# Whether the slot count below is this checkpoint's or the caller's, for the one
# warning that depends on it: the profiled numbers were sized against the 8-bit
# checkpoint each tutorial serves.
NDE_PROFILED=0; [[ "${NUM_DEVICE_EXPERTS}" == profile ]] && NDE_PROFILED=1

case "${FAMILY}" in
  dsv4)
    # docs/source/tutorials/models/DeepSeek-V4-Flash.md, minus what belongs to the
    # eight-card topology it is written for: tensor_parallel_size and the parallel sizes
    # beside it are the first things the offload admission check refuses, and its context
    # length is sized against eight cards' KV rather than one's.
    from_profile SERVED_NAME        deepseek-v4-flash-offload
    # 256000 on either column: the card's own 1048576 (A3) and 800000 (A2) are eight-card
    # figures, and this is the length every measurement on one card was taken with.
    from_profile MAX_MODEL_LEN      256000
    # Sized on one 950 card. A3 carries 128 GB and A2 64 GB, so the headroom differs in
    # both directions; this is the knob to sweep, not a fact about the checkpoint.
    from_profile NUM_DEVICE_EXPERTS 84
    from_profile MM_LIMIT           ''    # no vision tower
    case "${HW}" in
      a5)
        from_profile KV_CACHE_DTYPE   fp8
        from_profile BLOCK_SIZE       256
        from_profile INDEXER_KV_DTYPE ''    # auto: on A5 the V4 indexer implements only fp8
        ;;
      a3)
        # The A3 example serves DeepSeek-V4-Flash-0731-w8a8 with NO --kv-cache-dtype at
        # all, an int8 KPool indexer cache, and 32-token blocks for the 4k prefix cache.
        from_profile KV_CACHE_DTYPE   ''
        from_profile BLOCK_SIZE       32
        from_profile INDEXER_KV_DTYPE int8
        ;;
      a2)
        # Same checkpoint and the same dtypes as A3; the A2 example differs in block size.
        from_profile KV_CACHE_DTYPE   ''
        from_profile BLOCK_SIZE       128
        from_profile INDEXER_KV_DTYPE int8
        ;;
    esac
    from_profile MAMBA_SSM_DTYPE    ''    # no SSM state in this architecture
    ;;
  glm53)
    # docs/source/tutorials/models/GLM5.3-Flash.md, read the same way: one card, so the
    # eight- and sixteen-card parallel sizes and the context length sized against them
    # are dropped, and what is left is per-checkpoint rather than per-topology.
    from_profile SERVED_NAME        glm-5.3-flash-offload
    from_profile NUM_DEVICE_EXPERTS 68
    from_profile MAX_MODEL_LEN      131072
    from_profile BLOCK_SIZE         ''    # the card passes none: the backend picks
    from_profile MM_LIMIT           '{"image":1,"video":0}'
    case "${HW}" in
      a5)
        from_profile KV_CACHE_DTYPE   fp8   # the w8a8-mxfp8 checkpoint's C8 configuration
        from_profile INDEXER_KV_DTYPE fp8   # FP8 KPool indexer cache, 950DT
        from_profile MAMBA_SSM_DTYPE  ''    # the 950DT examples pin no SSM dtype
        ;;
      a3|a2)
        # The A3 single-node example: int8 KV for the w8a8 checkpoint's C8 configuration,
        # the indexer cache left at its default, and BF16 SSM state.
        from_profile KV_CACHE_DTYPE   int8
        from_profile INDEXER_KV_DTYPE ''
        from_profile MAMBA_SSM_DTYPE  bfloat16
        ;;
    esac
    ;;
  generic)
    # Nothing is known about this checkpoint, so nothing is asserted about it: every
    # profile knob empties out and the engine decides. MAX_MODEL_LEN has no empty form,
    # so it takes a length every preset's max_in still fits inside.
    from_profile SERVED_NAME      moe-offload
    from_profile MAX_MODEL_LEN    32768
    for v in NUM_DEVICE_EXPERTS KV_CACHE_DTYPE BLOCK_SIZE INDEXER_KV_DTYPE MAMBA_SSM_DTYPE \
             MM_LIMIT; do
      from_profile "${v}" ''
    done
    ;;
esac
# Which drafter expert offload admits FOR THIS CHECKPOINT. The engine takes a
# wider set than offload does: expert_offload_config.py admits the DSpark draft of
# a DeepSeek V4 checkpoint and the MTP head of a GLM-5.3-Flash one, by draft
# model_type and architecture, and refuses every other composition. So the pairing
# is family AND draft head, and a checkpoint whose head is the other kind -- the
# third-party DeepSeek V4 W4A8+MTP ones -- has no admitted drafter under offload.
[[ "${FAMILY}" == dsv4  && "${CKPT_SPEC}" == dspark ]] && OFFLOAD_SPEC=dspark
[[ "${FAMILY}" == glm53 && "${CKPT_SPEC}" == mtp    ]] && OFFLOAD_SPEC=mtp

# Keyed off the checkpoint rather than the profile, because what decides this is
# whether vllm-ascend has a quant_model_description.json to read at all.
[[ "${QUANTIZATION}" == profile ]] && { QUANTIZATION=""; (( QUANT_DESC )) && QUANTIZATION=ascend; }
# Each profiled slot count was sized on one card against one checkpoint, and
# SLOT_BITS records that checkpoint's expert width. Serving narrower experts than
# the count was sized for leaves the card holding fewer slots than it could -- how
# many more is a measurement, and nothing here can take it. Only the narrowing
# direction is worth a word; a wider scheme is caught by the engine's own OOM.
if (( NDE_PROFILED )) && [[ "${SLOT_BITS}" == 8 && "${QUANT_SCHEME}" == w4a8* && "${QUANT_SCHEME}" != *+* ]]; then
  warn "NUM_DEVICE_EXPERTS=${NUM_DEVICE_EXPERTS} was sized against 8-bit experts and this
            checkpoint is ${QUANT_SCHEME}. Its experts are about half the bytes, so the card should
            hold more slots than this default asks for: sweep it upward."
fi
(( MULTIMODAL )) && [[ -z "${MM_LIMIT}" ]] && warn "${ARCH:-this architecture} carries a vision
            tower and MM_LIMIT is empty, so the memory profiler reserves a full-size dummy image
            and video per request out of the same pool as the KV cache and the expert store."

for v in MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS MAX_MODEL_LEN \
         PERF_PROMPTS SEED WAIT; do pint "${v}"; done
oneof RUN acc perf both
oneof THINK_EFFORT high max
[[ -z "${AVG_N}" ]] || pint AVG_N
[[ -z "${BLOCK_SIZE}" ]] || pint BLOCK_SIZE
# BUDDY_WARN is the one count that may legitimately be zero, which turns its check off.
uint BUDDY_WARN
# reap() SIGKILLs the whole session REAP_WAIT seconds after it starts, while the API
# server is still inside its own window for EngineCore. The wider of the two has to be
# the harness's, or teardown is cut off exactly where the table is written.
if [[ -n "${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS}" ]]; then
  pint VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS
  (( VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS + 20 <= REAP_WAIT )) || \
    warn "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS} leaves no room under
            REAP_WAIT=${REAP_WAIT}s: this script would SIGKILL the session before the server's own
            window expires, so a slow teardown still loses the cache-hit table."
elif (( CACHE_STATS )); then
  warn "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS is empty, so it is not exported and vllm leaves
            EngineCore no window between SIGTERM and SIGKILL: the cache-hit table is reported
            at teardown and teardown will not run. The engine warns about this at startup too."
fi
[[ -z "${NUM_PROMPTS}" || "${NUM_PROMPTS}" =~ ^[0-9]+$ ]] || die "NUM_PROMPTS must be empty or >= 0"
[[ "${GPU_MEM_UTIL}" =~ ^(0?\.[0-9]+|1(\.0+)?)$ ]] || die "GPU_MEM_UTIL must be a fraction in (0,1]"
# Both are written verbatim into the generated ais_bench model config, where a
# typo is a NameError raised after the server is up and the datasets are loaded.
[[ -z "${TEMPERATURE}" || "${TEMPERATURE}" =~ ^[0-9]+(\.[0-9]+)?$ ]] \
  || die "TEMPERATURE must be empty (the preset) or a non-negative number, got '${TEMPERATURE}'"
[[ -z "${TOP_P}" || "${TOP_P}" =~ ^(0?\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]] \
  || die "TOP_P must be empty (the preset) or a fraction in (0,1], got '${TOP_P}'"
(( OFFLOAD || ! SUBST )) || die "SUBST=1 needs OFFLOAD=1: substitution
       exists only to skip an expert transfer, and the engine refuses the key without offload."
# The pool's own top_k, fixed in its operator at DeepSeek's six routed experts per token.
POOL_TOPK=6
if (( POOL )); then
  pint PROTECTED_POSITIONS
  { [[ "${SUFFIX_EXPERTS}" =~ ^[0-9]+$ ]] && (( SUFFIX_EXPERTS <= POOL_TOPK )); } \
    || die "SUFFIX_EXPERTS must be an integer in [0, ${POOL_TOPK}], got '${SUFFIX_EXPERTS}'. 0 is
       valid and leaves every restricted token choosing out of the protected tokens' pool alone."
  (( OFFLOAD )) || die "POOL=1 needs OFFLOAD=1: the pool exists to cut expert transfers, and the
       engine refuses its keys without offload."
fi
bool01 DUMP
if (( DUMP )); then
  [[ -n "${DUMP_DIR}" ]] || die "DUMP=1 needs DUMP_DIR. Give each corpus a root of its own: the
       consumer stratifies its split across roots, and two corpora in one root leave only
       seq_meta.json to say which prompt came from where."
  [[ "${DUMP_DIR}" == /* ]] || die "DUMP_DIR must be absolute, got '${DUMP_DIR}'"
  [[ "${DUMP_MAX_TOKENS}" =~ ^[0-9]+$ ]] || die "DUMP_MAX_TOKENS must be a non-negative integer
       (0 = unlimited), got '${DUMP_MAX_TOKENS}'"
fi
[[ "${DATASETS_CACHE}" == /* ]] || die "DATASETS_CACHE must be absolute, got '${DATASETS_CACHE}'"
[[ "${CARD}" == *,* ]] && die "CARD names several devices, but offload is single-worker"
if [[ -n "${MAX_OUTPUT_LEN}" ]]; then
  pint MAX_OUTPUT_LEN
  (( MAX_OUTPUT_LEN < MAX_MODEL_LEN )) || die "MAX_OUTPUT_LEN must be < MAX_MODEL_LEN"
  (( MAX_OUTPUT_LEN <= AIS_MAX_OUT ))  || die "MAX_OUTPUT_LEN exceeds ais_bench's ceiling of ${AIS_MAX_OUT}"
fi

# auto is the checkpoint's own answer, and the checkpoint can answer "none": a
# drafter the weights do not carry is not something to fail the launch over.
if [[ "${MTP}" == auto ]]; then
  case "${CKPT_SPEC}" in
    mtp)    MTP=1 ;;
    dspark) MTP=2 ;;
    *) MTP=0
       warn "MTP=auto found no draft head under MODEL=${MODEL}: config.json declares neither
            dspark_target_layer_ids nor a positive num_nextn_predict_layers, so this runs without
            speculation. Set MTP=1 or MTP=2 to serve a drafter the probe cannot see." ;;
  esac
  # Dropping it beats failing the launch: the caller asked for this checkpoint's
  # drafter, and under offload this checkpoint has none that the engine admits.
  if (( OFFLOAD && MTP )) && [[ -z "${OFFLOAD_SPEC}" ]]; then
    warn "MTP=auto found this checkpoint's '${CKPT_SPEC}' draft head, which expert offload does not
            admit for a '${PROFILE}' model: it takes DeepSeek V4 + dspark and GLM-5.3-Flash + mtp only.
            Serving without a drafter. OFFLOAD=0 serves it with one."
    MTP=0
  fi
fi
case "${MTP}" in
  0) SPEC_METHOD="";       SPEC_DEFAULT="";  SPEC_GREEDY=0 ;;
  1) SPEC_METHOD="mtp";    SPEC_DEFAULT=5;   SPEC_GREEDY=0 ;;
  # The DeepSeek-V4-Flash card says to take this from the checkpoint, which declares it
  # as dspark_block_size; the probe read it. 5 is the fallback for a checkpoint that
  # names none: what the 0731 card serves on one 950 card and the width every upstream
  # expert-pool number was taken at. The 7 of the 0731-w8a8 A2 recipe belongs to that
  # eight-card lane, not this one.
  2) SPEC_METHOD="dspark"; SPEC_DEFAULT="${SPEC_WIDTH:-5}"; SPEC_GREEDY=1 ;;
  *) die "MTP must be 0 (off), auto (this checkpoint's), 1 (mtp) or 2 (dspark)" ;;
esac
# A drafter the weights do not carry fails inside the engine with a message about
# the draft config rather than about the checkpoint, so say it here.
if [[ -n "${SPEC_METHOD}" && -n "${CKPT_SPEC}" && "${SPEC_METHOD}" != "${CKPT_SPEC}" ]]; then
  die "MTP=${MTP} asks for the '${SPEC_METHOD}' drafter, but this checkpoint's config.json
       declares a '${CKPT_SPEC}' draft head instead (dspark_target_layer_ids for dspark, a
       positive num_nextn_predict_layers for mtp). Set MTP=auto, or MTP=0."
fi
# Only reachable when QUANTIZATION was cleared by hand, since its default follows the
# presence of the description file. See the knob for why the draft is what breaks.
if [[ -z "${QUANTIZATION}" ]] && (( QUANT_DESC )) && [[ -n "${SPEC_METHOD}" ]]; then
  warn "QUANTIZATION is empty for a ModelSlim checkpoint that is being given a drafter. The
            draft ModelConfig then keeps quantization=None while the draft itself is built
            quantized, which arms vLLM's strict weight tracking for the draft alone and aborts
            the load with 'Following weights were not initialized from checkpoint' naming the
            MTP layer's norm biases. QUANTIZATION=ascend is the fix."
fi
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-${SPEC_DEFAULT}}"
if [[ -n "${SPEC_METHOD}" ]]; then
  pint NUM_SPEC_TOKENS
  (( NUM_SPEC_TOKENS + 1 > 16 )) && die "NUM_SPEC_TOKENS + 1 must be <= 16: every attention
       backend asserts decode_threshold <= 16."
  # Refused here because the engine's own refusal lands after CANN init and names
  # no key: SPEC_EAGER=0 omits the drafter's enforce_eager, the drafter then
  # captures graphs, and offload admits speculation only with eager drafting.
  (( OFFLOAD && ! SPEC_EAGER )) && die "SPEC_EAGER=0 with OFFLOAD=1: offload admits speculation
       only with eager drafting. Keep SPEC_EAGER=1, or set MTP=0, or OFFLOAD=0."
fi
GRAPH_ON=$(( 1 - ENFORCE_EAGER ))
DECODE_TOK_PER_REQ=1
[[ -n "${SPEC_METHOD}" ]] && DECODE_TOK_PER_REQ=$(( 1 + NUM_SPEC_TOKENS ))
DECODE_TOKENS=$(( MAX_NUM_SEQS * DECODE_TOK_PER_REQ ))
CAPTURE_MAX=${DECODE_TOKENS}
(( CAPTURE_MAX > MAX_NUM_BATCHED_TOKENS )) && CAPTURE_MAX=${MAX_NUM_BATCHED_TOKENS}
# Every capture size must be a multiple of the uniform decode query length
# (1 + NUM_SPEC_TOKENS); the engine drops the others silently.
CAPTURE_SIZES=""
if (( GRAPH_ON )); then
  for (( s=DECODE_TOK_PER_REQ; s<=CAPTURE_MAX; s+=DECODE_TOK_PER_REQ )); do CAPTURE_SIZES+="${s},"; done
  CAPTURE_SIZES="${CAPTURE_SIZES%,}"
fi

if (( OFFLOAD )); then
  [[ "${TOPK}" =~ ^[1-9][0-9]*$ ]] || die "cannot read num_experts_per_tok from ${MODEL}/config.json"
  # Offload binds one adapter per routed layer and the registry holds four schemes.
  # The engine's own refusal is an adapter lookup at the first routed layer, after
  # CANN init and the weight load, so a scheme that is certainly not among the four
  # is refused here instead. An unreadable scheme only warns: a description file
  # that keys its experts some other way is a probe limitation, not a refusal.
  UNSERVED=""
  for part in ${QUANT_SCHEME//+/ }; do
    case "${part}" in w4a8|w8a8|w4a8-mxfp|w8a8-mxfp) ;; *) UNSERVED+="${part} " ;; esac
  done
  if [[ -z "${QUANT_SCHEME}" ]]; then
    warn "cannot read an expert scheme out of MODEL=${MODEL}, so whether offload has an adapter
            for it is unknown until the first routed layer binds. Offload serves w4a8 and w8a8 on
            A2/A3 and w4a8-mxfp and w8a8-mxfp on 950DT, and nothing else."
  elif [[ -n "${UNSERVED}" ]]; then
    die "expert offload has no adapter for ${UNSERVED% } experts: it serves w4a8 and w8a8 on the
       STANDARD device family (A2, A3, A6) and w4a8-mxfp and w8a8-mxfp on FP8_OPTIMIZED (950/A5).
       This checkpoint serves with OFFLOAD=0; to offload it, re-quantize it to one of those four
       with msModelSlim."
  elif [[ "${QUANT_SCHEME}" == *+* ]]; then
    # Two admissible schemes across the backbone, which is a packaging choice and
    # not a fault: the adapter is looked up per routed layer, so a checkpoint that
    # keeps a few sensitive layers at W8A8 while the rest go to W4A8 binds both and
    # offloads. Worth a word only because the slot count is one number for all of
    # them, sized against whichever width dominates.
    warn "this checkpoint's routed experts are not all one scheme (${QUANT_SCHEME}). Offload binds
            an adapter per layer, so it serves; NUM_DEVICE_EXPERTS, though, is a single slot count
            for layers of two different widths."
  fi
  # PROFILE=generic knows no slot count, and offload cannot be configured without one.
  [[ -n "${NUM_DEVICE_EXPERTS}" ]] || die "PROFILE=${PROFILE} holds no slot count for
       model_type='${MODEL_TYPE:-unknown}', so set NUM_DEVICE_EXPERTS, which the engine needs
       in [top_k, num_experts) = [${TOPK}, ${NUM_EXPERTS:-unknown})."
  pint NUM_DEVICE_EXPERTS
  CAPTURE_BOUND=$(( NUM_DEVICE_EXPERTS / TOPK ))
  if (( TOPK > NUM_DEVICE_EXPERTS )) ||
     { [[ "${NUM_EXPERTS}" =~ ^[1-9][0-9]*$ ]] && (( NUM_DEVICE_EXPERTS >= NUM_EXPERTS )); }; then
    die "engine needs top_k <= NUM_DEVICE_EXPERTS < num_experts; got top_k=${TOPK},
       slots=${NUM_DEVICE_EXPERTS}, experts=${NUM_EXPERTS:-unknown}"
  fi
  # Offload admits a drafter only for V4 + dspark or GLM-5.3 + mtp, by draft
  # model_type and architecture, and its refusal names no key -- so check the
  # pairing before launching rather than after CANN init.
  if [[ -n "${SPEC_METHOD}" && "${SPEC_METHOD}" != "${OFFLOAD_SPEC}" ]]; then
    die "MTP=${MTP} asks for the '${SPEC_METHOD}' drafter, but with offload this checkpoint
       (model_type='${MODEL_TYPE:-unknown}', draft head '${CKPT_SPEC:-none}') admits
       '${OFFLOAD_SPEC:-none}'. Set MTP=0, or MTP=auto, or OFFLOAD=0."
  fi
  (( DECODE_TOKENS > CAPTURE_BOUND )) && warn "decode width ${DECODE_TOKENS} exceeds slots/top_k=${CAPTURE_BOUND}:
            every step takes the eager full-expert pool and no graph is replayed. Raise
            NUM_DEVICE_EXPERTS to >= $(( DECODE_TOKENS * TOPK )), or lower MAX_NUM_SEQS/NUM_SPEC_TOKENS."
fi
if (( POOL )); then
  # Every pool row is a position in a dspark verification window, so the engine admits
  # the keys for that drafter only -- including not for no drafter at all.
  [[ "${SPEC_METHOD}" == dspark ]] || die "POOL=1 needs the dspark drafter (MTP=2, or MTP=auto on
       a DeepSeek V4 checkpoint): the pool is built out of one verification window, and the engine
       refuses its keys without it. Got MTP=${MTP}."
  (( PROTECTED_POSITIONS <= 1 + NUM_SPEC_TOKENS )) || die "PROTECTED_POSITIONS counts tokens of the
       verification window, anchor included, so it must be in [1, 1 + NUM_SPEC_TOKENS] =
       [1, $(( 1 + NUM_SPEC_TOKENS ))]. Got ${PROTECTED_POSITIONS}."
  (( PROTECTED_POSITIONS == 1 + NUM_SPEC_TOKENS )) && warn "PROTECTED_POSITIONS=${PROTECTED_POSITIONS}
            protects the whole ${PROTECTED_POSITIONS}-token window, so no token is restricted and the pool
            prunes nothing: this is a native-routing run carrying the pool's kernels."
  [[ "${TOPK}" == "${POOL_TOPK}" ]] || warn "the pool operator routes ${POOL_TOPK} experts per token and
            this checkpoint's top_k is ${TOPK:-unknown}, so the engine finds no eligible router and every
            layer keeps native routing: the keys are accepted and nothing is pooled."
fi
(( GRAPH_ON )) || [[ "${RUN}" == acc ]] || warn "ENFORCE_EAGER=1 with RUN=${RUN}: the TPOT this
            produces is not a latency measurement."

# ── resolve the requested tasks, once ───────────────────────────────────────
declare -A T_DS T_TEMP T_TOPP T_MAXIN T_MAXOUT T_ACCN T_AVGN T_PARTS T_ITEMS T_PERFN T_CFGPY
TASK_LIST="$(tr ',' ' ' <<<"${TASKS}")"
PKG_CFG="$(python3 -c 'import os,ais_bench.benchmark as b;print(os.path.join(os.path.dirname(b.__file__),"configs"))' 2>/dev/null)"
[[ -d "${PKG_CFG:-/nonexistent}" ]] || die "ais_bench will not import in this shell:
$(python3 -c 'import ais_bench.benchmark' 2>&1 >/dev/null | tail -3 | sed 's/^/       | /')

       The distribution is ais_bench_benchmark ('pip show ais_bench' finds nothing even
       when it is installed), so install it through PIP_PINS in a5.env -- --recreate
       discards the container's writable layer. If it imports but fails on a dependency
       it is usually pyarrow: pip install 'pyarrow==17.0.0' (this image pins numpy 1.26.4)."

declare -A ROW=()
while IFS='|' read -r t ds temp topp maxin accn avgn parts items get extra; do
  t="${t// /}"; [[ -z "${t}" ]] && continue
  [[ -n "${get// /}" && -z "${extra// /}" ]] || die "preset '${t}' needs exactly 10 columns"
  ROW[$t]="${ds// /}|${temp// /}|${topp// /}|${maxin// /}|${accn// /}|${avgn// /}|${parts// /}|${items// /}|${get// /}"
done <<<"${PRESETS}"

PLAN=()
for t in ${TASK_LIST}; do
  [[ -n "${ROW[$t]:-}" ]] || die "unknown task '${t}'. Valid: ${!ROW[*]}"
  IFS='|' read -r ds temp topp maxin accn avgn parts items get <<<"${ROW[$t]}"
  (( maxin < MAX_MODEL_LEN )) || die "preset '${t}' reserves max_in=${maxin} of ${MAX_MODEL_LEN}, leaving nothing to generate"
  [[ "${accn}" == "-" ]] && accn=""
  [[ "${topp}" == "-" ]] && topp=""
  if [[ -n "${NUM_PROMPTS}" ]]; then
    accn=$(( NUM_PROMPTS / parts )); (( accn < 1 )) && accn=1
    [[ "${NUM_PROMPTS}" == 0 ]] && accn=""
  fi
  perfn=$(( PERF_PROMPTS / parts )); (( perfn < 1 )) && perfn=1
  maxout="${MAX_OUTPUT_LEN:-$(( MAX_MODEL_LEN - maxin ))}"
  if (( maxout > AIS_MAX_OUT )); then
    warn "${t}: max_out_len ${maxout} is over ais_bench's ceiling; clamped to ${AIS_MAX_OUT}, so this
            task reaches only $(( maxin + AIS_MAX_OUT )) of the ${MAX_MODEL_LEN}-token context."
    maxout=${AIS_MAX_OUT}
  fi
  T_DS[$t]="${ds}";       T_PARTS[$t]="${parts}";   T_ITEMS[$t]="${items}"
  T_MAXIN[$t]="${maxin}"; T_MAXOUT[$t]="${maxout}"; T_ACCN[$t]="${accn}";    T_PERFN[$t]="${perfn}"
  T_TEMP[$t]="${TEMPERATURE:-${temp}}"; T_TOPP[$t]="${TOP_P:-${topp}}"; T_AVGN[$t]="${AVG_N:-${avgn}}"
  T_CFGPY[$t]="$(find "${PKG_CFG}/datasets" -name "${ds}.py" -print -quit 2>/dev/null)"
  [[ -n "${T_CFGPY[$t]}" ]] || die "dataset config '${ds}' is not installed under ${PKG_CFG}/datasets"
  # custom_qa_gen is a GENERIC slot: the config ships, the data does not, and
  # ais_bench would fail at dataset-load time long after the server is up.
  if [[ "${ds}" == custom_qa_gen && ! -s "${DATASETS_CACHE}/ais_bench/datasets/custom/qa.jsonl" ]]; then
    die "task '${t}' reads ${DATASETS_CACHE}/ais_bench/datasets/custom/qa.jsonl, which is missing
       or empty. Build it from one open-perfectblend parquet shard -- shard 0 alone carries all
       eight sources, so the other 1.2 GB is not needed:
         python <vllm-ascend>/tools/make_openperfectblend.py --src <shard>.parquet \
             --out ${DATASETS_CACHE}/ais_bench/datasets/custom/qa.jsonl
       Cloning the HF repo yields parquet, not jsonl, so there is nothing to download directly.
       qa.jsonl is a shared slot: a second custom dataset overwrites this one."
  fi
  for p in acc perf; do [[ "${RUN}" == both || "${RUN}" == "${p}" ]] && PLAN+=( "${t}:${p}" ); done
done

# ── the server process ──────────────────────────────────────────────────────
# setsid puts the server in its own session, so the terminal's ^C never reaches it
# and reap() is the only thing that stops it. Do not "simplify" reap(), its traps
# or the tee: ^C must not abandon cleanup.
port_pids() {
  { lsof -t -i "TCP:${PORT}" -sTCP:LISTEN 2>/dev/null
    fuser -n tcp "${PORT}" 2>/dev/null | tr -s ' ' '\n'
    ss -lptnH "sport = :${PORT}" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2
  } | grep -E '^[0-9]+$' | sort -u | tr '\n' ' ' | sed 's/ *$//'
}
# By session, not by process tree: a worker re-parented to init keeps its sid.
sess_pids()   { [[ -n "${SERVE_SID}" ]] && pgrep -s "${SERVE_SID}" 2>/dev/null | tr '\n' ' '; }
engine_pids() { [[ -n "${SERVE_SID}" ]] && pgrep -s "${SERVE_SID}" -f EngineCore 2>/dev/null | tr '\n' ' '; }
serve_alive() {
  [[ -n "$(sess_pids)" ]] && return 0
  [[ -z "${SERVE_SID}" && -n "${SERVE_PID}" ]] && kill -0 "${SERVE_PID}" 2>/dev/null
}
mirror_start() { tail -n 0 -F "${SERVE_LOG}" >&3 2>/dev/null & TAIL_PID=$!; return 0; }
mirror_stop()  { [[ -n "${TAIL_PID}" ]] && kill "${TAIL_PID}" 2>/dev/null; TAIL_PID=""; return 0; }

reap() {
  trap '' INT TERM HUP QUIT
  [[ -z "${SERVE_PID}${SERVE_SID}" ]] && { mirror_stop; return 0; }
  local i epids left
  # EngineCore first, so it releases the pinned host expert store before the rest dies.
  epids="$(engine_pids)"
  if [[ -n "${epids}" ]]; then
    echo "[reap] SIGTERM EngineCore (pids=${epids}); up to ${ENGINE_GRACE}s to release" >&2
    kill -TERM ${epids} 2>/dev/null
    # Re-queried each second, not kill -0 on the saved list: that returns non-zero
    # as soon as ANY one of several pids is gone, cutting the grace short while
    # another worker is still releasing the pinned host store.
    for ((i=0; i<ENGINE_GRACE; i++)); do [[ -n "$(engine_pids)" ]] || break; sleep 1; done
  fi
  if [[ -n "${SERVE_SID}" ]]; then kill -TERM -"${SERVE_SID}" 2>/dev/null
  else kill -TERM "${SERVE_PID}" 2>/dev/null; fi
  for ((i=0; i<REAP_WAIT; i++)); do serve_alive || break; sleep 1; done
  serve_alive && echo "[reap] no clean exit in ${REAP_WAIT}s — SIGKILL" >&2
  sleep 2                     # tail -F is async; cutting it now truncates the tail
  mirror_stop
  if [[ -n "${SERVE_SID}" ]]; then kill -KILL -"${SERVE_SID}" 2>/dev/null
  else kill -KILL "${SERVE_PID}" 2>/dev/null; fi
  left="$(port_pids)"
  [[ -n "${left}" ]] && { kill -KILL ${left} 2>/dev/null; sleep 2; left="$(port_pids)"; }
  [[ -n "${left}" ]] && echo "[reap] WARNING: still listening on :${PORT} -> ${left}" >&2
  SERVE_PID=""; SERVE_SID=""; return 0
}
on_signal() {
  trap '' PIPE           # a dead tee must not kill this shell before reap() runs
  echo >&2; echo "[signal] caught SIG${1} — stopping the server. Further ^C is IGNORED." >&2
  (( ENGINE_GRACE > 20 )) && ENGINE_GRACE=20
  (( REAP_WAIT > 45 ))    && REAP_WAIT=45
  reap; exit 130
}

clean_plog() {
  (( CLEAN_PLOG )) || return 0
  local d="${HOME:-/root}/ascend/log/debug/plog"
  [[ -d "${d}" ]] && rm -rf "${d:?}"/* 2>/dev/null
  echo "[host ] cleared ${d}"; return 0
}

# ── ais_bench plumbing ──────────────────────────────────────────────────────
# --config-dir REPLACES ais_bench's config root, so these symlinks are mandatory.
# Keep them top-level: os.walk resolves the root it is handed, but a directory of
# symlinked CHILDREN is invisible to it.
ensure_dirs() {
  local d src base
  for d in "${OUT_DIR}" "${CFG_DIR}" "${OUT_DIR}/acc" "${OUT_DIR}/perf" "${HF_HOME}"; do
    mkdir -p "${d}" || die "cannot create directory: ${d}"
  done
  for src in "${PKG_CFG}"/*; do
    base="$(basename "${src}")"
    [[ -d "${src}" && "${base}" != models && "${base}" != __pycache__ ]] || continue
    ln -sfn "${src}" "${CFG_ROOT}/${base}" || die "cannot link ${src}"
  done
}

write_model_cfg() {   # $1=task $2=acc|perf $3=config name
  local task="$1" pass="$2" name="$3" gk stream=False
  if [[ "${pass}" == perf ]]; then
    stream=True; gk="            temperature=${PERF_TEMP},"$'\n'"            n=1,"
  else
    gk="            temperature=${T_TEMP[$task]},"
    [[ -n "${T_TOPP[$task]}" ]] && gk+=$'\n'"            top_p=${T_TOPP[$task]},"
    if (( ${T_AVGN[$task]:-1} > 1 )); then gk+=$'\n'"            num_return_sequences=${T_AVGN[$task]},"
    else                                   gk+=$'\n'"            n=1,"; fi
  fi
  # Emitted either way, thinking=False included, so no run sits in the wrong mode.
  if (( THINK )); then gk+=$'\n'"            chat_template_kwargs=dict(thinking=True, reasoning_effort=\"${THINK_EFFORT}\"),"
  else                 gk+=$'\n'"            chat_template_kwargs=dict(thinking=False),"; fi
  cat > "${CFG_DIR}/${name}.py" <<PYCFG
from ais_bench.benchmark.models import VLLMCustomAPIChat
try:  # this path moved between releases
    from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content
except ImportError:
    from ais_bench.benchmark.utils.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service", type=VLLMCustomAPIChat, abbr="offload-${task}-${pass}",
        path="${TOKENIZER}", model="${SERVED_NAME}",
        stream=${stream}, request_rate=0, retry=5, api_key="",
        host_ip="127.0.0.1", host_port=${PORT},
        max_out_len=${T_MAXOUT[$task]}, batch_size=${MAX_NUM_SEQS},
        trust_remote_code=True,
        generation_kwargs=dict(
${gk}
        ),
        # Runs before the dataset's answer regex: strips any inline <think> block.
        pred_postprocessor=dict(type=extract_non_reasoning_content),
    )
]
PYCFG
}

build_cmd() {   # $1=task $2=acc|perf -> sets MODEL_TASK and CMD
  local task="$1" pass="$2" n
  MODEL_TASK="offload_${task}_${pass}"
  CMD=( ais_bench --models "${MODEL_TASK}" --datasets "${T_DS[$task]}"
        --config-dir "${CFG_ROOT}" --work-dir "${OUT_DIR}/${pass}" )
  if [[ "${pass}" == acc ]]; then
    CMD+=( --mode all --dump-eval-details --merge-ds --dump-extract-rate ); n="${T_ACCN[$task]}"
  else
    CMD+=( --mode perf --summarizer default_perf ); n="${T_PERFN[$task]}"
  fi
  [[ -n "${n}" ]] && CMD+=( --num-prompts "${n}" )
}

# AISBench prints its results to the terminal, not into run.log, so without this
# the log holds no results at all.
report_step() {   # $1=task $2=acc|perf $3=rc
  local task="$1" pass="$2" rc="$3" dir f found=0 pat
  dir="$(find "${OUT_DIR}/${pass}" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)"
  if (( rc != 0 )); then
    echo "[result] ${task} ${pass}: ais_bench FAILED rc=${rc}" >&2
    while IFS= read -r f; do
      [[ -n "${f}" ]] || continue
      echo "[result] last lines of ${f}" >&2; tail -15 "${f}" | sed 's/^/           /' >&2
    done < <(find "${dir:-/nonexistent}" -path '*logs/infer*' -name '*.out' 2>/dev/null | sort | tail -2)
    return 0
  fi
  [[ "${pass}" == acc ]] && pat=( -name 'summary_*.txt' ) || pat=( -path '*performances*' -name '*.csv' )
  while IFS= read -r f; do
    [[ -n "${f}" ]] || continue
    found=1; echo "[result] ${task} ${pass} (${f}):"; sed 's/^/           /' "${f}"
  done < <(find "${dir:-/nonexistent}" "${pat[@]}" 2>/dev/null | sort)
  (( found )) || echo "[result] ${task} ${pass}: nothing produced"
}

# ── serve argv ──────────────────────────────────────────────────────────────
# Each sub-config is a frozen typed object: an unknown key raises at startup. They
# are collected as entries of ONE JSON object, because --additional-config given
# twice keeps only the last occurrence.
ADDITIONAL_CFG_ENTRIES=()
if (( OFFLOAD )); then
  OFFLOAD_CFG="\"enabled\":true,\"num_device_experts\":${NUM_DEVICE_EXPERTS}"
  # The engine refuses cache_stats_enabled without enabled, so it is only ever
  # added inside this branch.
  (( CACHE_STATS )) && OFFLOAD_CFG+=",\"cache_stats_enabled\":true"
  (( SUBST )) && OFFLOAD_CFG+=",\"resident_substitution\":true"
  (( POOL )) && \
    OFFLOAD_CFG+=",\"protected_positions\":${PROTECTED_POSITIONS},\"suffix_experts\":${SUFFIX_EXPERTS}"
  ADDITIONAL_CFG_ENTRIES+=( "\"expert_offload_config\":{${OFFLOAD_CFG}}" )
fi
if (( DUMP )); then
  DUMP_CFG="\"enabled\":true,\"dir\":\"${DUMP_DIR}\",\"max_tokens_per_seq\":${DUMP_MAX_TOKENS}"
  [[ -n "${DUMP_FAMILY}" ]] && DUMP_CFG+=",\"family\":\"${DUMP_FAMILY}\""
  ADDITIONAL_CFG_ENTRIES+=( "\"activation_dump_config\":{${DUMP_CFG}}" )
fi
ADDITIONAL_CFG=""
if (( ${#ADDITIONAL_CFG_ENTRIES[@]} )); then
  ADDITIONAL_CFG="{$(IFS=,; echo "${ADDITIONAL_CFG_ENTRIES[*]}")}"
fi

# enforce_eager here is the DRAFTER's; the target still captures its decode graphs.
SPEC_CFG=""
if [[ -n "${SPEC_METHOD}" ]]; then
  SPEC_CFG="{\"method\":\"${SPEC_METHOD}\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}"
  (( SPEC_EAGER )) && SPEC_CFG+=",\"enforce_eager\":true,\"enable_adaptive_verification\":false"
  (( SPEC_GREEDY )) && [[ -n "${DRAFT_SAMPLE_METHOD}" ]] && \
    SPEC_CFG+=",\"draft_sample_method\":\"${DRAFT_SAMPLE_METHOD}\""
  SPEC_CFG+="}"
fi

SERVE=( vllm serve "${MODEL}" --host 0.0.0.0 --port "${PORT}"
        --served-model-name "${SERVED_NAME}"
        --tensor-parallel-size 1 --data-parallel-size 1 --pipeline-parallel-size 1
        --max-num-seqs "${MAX_NUM_SEQS}" --seed "${SEED}"
        --max-model-len "${MAX_MODEL_LEN}"
        --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
        --gpu-memory-utilization "${GPU_MEM_UTIL}" --trust-remote-code
        --generation-config vllm
        --override-generation-config "{\"temperature\":${PERF_TEMP},\"top_p\":1.0}"
        --enable-chunked-prefill )
(( ASYNC_SCHED )) && SERVE+=( --async-scheduling ) || SERVE+=( --no-async-scheduling )
(( ENABLE_PREFIX_CACHING )) && SERVE+=( --enable-prefix-caching ) || SERVE+=( --no-enable-prefix-caching )
# Explicit even though vllm-ascend would detect the same value from the checkpoint:
# its detection runs too late for the draft model's config. See the knob.
[[ -n "${QUANTIZATION}"     ]] && SERVE+=( --quantization "${QUANTIZATION}" )
[[ -n "${MM_LIMIT}"         ]] && SERVE+=( --limit-mm-per-prompt "${MM_LIMIT}" )
[[ -n "${KV_CACHE_DTYPE}"   ]] && SERVE+=( --kv-cache-dtype "${KV_CACHE_DTYPE}" )
[[ -n "${BLOCK_SIZE}"       ]] && SERVE+=( --block-size "${BLOCK_SIZE}" )
# One key only: AttentionConfig forbids unknown ones, so a flag copied from another
# vendor's model card takes the server down at startup.
[[ -n "${INDEXER_KV_DTYPE}" ]] && SERVE+=( --attention-config "{\"indexer_kv_dtype\":\"${INDEXER_KV_DTYPE}\"}" )
[[ -n "${MAMBA_SSM_DTYPE}"  ]] && SERVE+=( --mamba-ssm-cache-dtype "${MAMBA_SSM_DTYPE}" )
[[ -n "${TOKENIZER_MODE}"   ]] && SERVE+=( --tokenizer-mode "${TOKENIZER_MODE}" )
[[ -n "${TOOL_PARSER}"      ]] && SERVE+=( --tool-call-parser "${TOOL_PARSER}" --enable-auto-tool-choice )
[[ -n "${REASONING_PARSER}" ]] && SERVE+=( --reasoning-parser "${REASONING_PARSER}" )
if (( GRAPH_ON )); then
  # mode 0 = CompilationMode.NONE, the only captured configuration offload supports.
  SERVE+=( --compilation-config \
    "{\"mode\":0,\"cudagraph_mode\":\"${CUDAGRAPH_MODE}\",\"cudagraph_capture_sizes\":[${CAPTURE_SIZES}]}" )
else
  SERVE+=( --enforce-eager )
fi
[[ -n "${SPEC_CFG}" ]] && SERVE+=( --speculative-config "${SPEC_CFG}" )
[[ -n "${ADDITIONAL_CFG}" ]] && SERVE+=( --additional-config "${ADDITIONAL_CFG}" )
[[ -n "${EXTRA_SERVE_ARGS}" ]] && SERVE+=( ${EXTRA_SERVE_ARGS} )

# ── plan ────────────────────────────────────────────────────────────────────
exec 3>&2                                          # fd3 = the real terminal
if (( ! DRY_RUN )); then
  ensure_dirs
  # The tee must ignore ^C, or the next write takes SIGPIPE mid-reap, log and all.
  exec > >(trap '' INT TERM HUP QUIT; exec tee -a "${RUN_LOG}") 2>&1
fi

echo "────────────────────────────────────────────────────────────"
echo "  started : $(date '+%F %T')  pid $$  run=${RUN} mode=$( ((THINK)) && echo "${THINK_EFFORT}" || echo non-think )"
echo "  serve   : ${SERVED_NAME} on :${PORT} (card ${CARD})"
echo "  model   : profile=${PROFILE} hw=${HW} type=${MODEL_TYPE:-?}" \
     "scheme=${QUANT_SCHEME:-unknown} quant=${QUANTIZATION:-none}" \
     "draft=${CKPT_SPEC:-none}/${SPEC_METHOD:-off} mm=${MM_LIMIT:-unlimited}"
if (( OFFLOAD )); then
  echo "  offload : slots=${NUM_DEVICE_EXPERTS} top_k=${TOPK} num_experts=${NUM_EXPERTS:-?}" \
       "subst=$( ((SUBST)) && echo on || echo off) stats=$( ((CACHE_STATS)) && echo on || echo off)" \
       "pool=$( ((POOL)) && echo "P${PROTECTED_POSITIONS}E${SUFFIX_EXPERTS}" || echo off)"
  echo "  capacity: graph-eligible to ${CAPTURE_BOUND} tokens/step; this step is ${DECODE_TOKENS}"
else
  echo "  offload : OFF — all experts resident (memory baseline)"
fi
if (( GRAPH_ON )); then echo "  graph   : ${CUDAGRAPH_MODE} capture=[${CAPTURE_SIZES}]"
else                    echo "  graph   : OFF (eager)"; fi
echo "  kv      : dtype=${KV_CACHE_DTYPE:-engine default} block=${BLOCK_SIZE:-engine default}" \
     "indexer=${INDEXER_KV_DTYPE:-auto} ssm=${MAMBA_SSM_DTYPE:-auto}"
[[ -n "${SPEC_CFG}" ]] && echo "  spec    : ${SPEC_CFG}"
for t in ${TASK_LIST}; do
  if [[ -n "${T_ACCN[$t]}" ]]; then n=$(( ${T_ACCN[$t]} * ${T_PARTS[$t]} )); else n="${T_ITEMS[$t]}"; fi
  echo "     - ${t}  ${T_DS[$t]}  temp=${T_TEMP[$t]} top_p=${T_TOPP[$t]:-default} avg@n=${T_AVGN[$t]}" \
       "max_in=${T_MAXIN[$t]} max_out=${T_MAXOUT[$t]} acc=${n}/${T_ITEMS[$t]}" \
       "perf=$(( ${T_PERFN[$t]} * ${T_PARTS[$t]} ))  resolves $(awk -v n="${n}" 'BEGIN{printf "+/-%.1f", 98/sqrt(n<1?1:n)}')pp"
done
echo "  env     : $(for v in "${ENV_EXPORTS[@]}"; do [[ -n "${!v}" ]] && printf '%s=%s ' "${v}" "${!v}"; done)"
echo "  out     : ${OUT_DIR}"
echo "────────────────────────────────────────────────────────────"
show "${SERVE[@]}"
if (( DRY_RUN )); then
  for step in "${PLAN[@]}"; do build_cmd "${step%:*}" "${step#*:}"; show "${CMD[@]}"; done
  echo "[DRY_RUN] nothing launched."; exit 0
fi

# ── preflight ───────────────────────────────────────────────────────────────
# The one import that must work pays for the engine-side facts too: which package
# is actually imported, and which expert_offload_config keys its ExpertOffloadConfig
# declares. Both stay unknowable from this file, and the second one decides whether
# this run's knobs can be served at all.
engine_probe="$(python3 - <<'PYCHK' 2>&1
import dataclasses, sys, vllm
if getattr(vllm, "__file__", None) is None:
    sys.exit("vllm is a NAMESPACE package here: %r shadows your checkout" % (list(vllm.__path__),))
from vllm import EngineArgs  # noqa: F401
import torch_npu  # noqa: F401
import vllm_ascend
from vllm_ascend.ascend_config import ExpertOffloadConfig
keys = " ".join(field.name for field in dataclasses.fields(ExpertOffloadConfig))
print("FACTS|%s|%s" % (vllm_ascend.__file__, keys))
PYCHK
)" || die "the engine will not import in this shell:
$(tail -4 <<<"${engine_probe}" | sed 's/^/       | /')

       A namespace package means something on sys.path shadows vllm, most likely a
       sibling directory named vllm here ($(pwd)): run from elsewhere, or use
       PYTHONSAFEPATH=1. Anything else above is the real cause, usually no env script
       sourced in THIS shell."
IFS='|' read -r _ ASCEND_PKG OFFLOAD_KEYS <<<"$(grep '^FACTS|' <<<"${engine_probe}" | tail -1)"
ASCEND_DIR="${ASCEND_PKG%/vllm_ascend/__init__.py}"
# A path that did not end that way is not a checkout root; never fall back to $PWD,
# whose git HEAD would be reported as the engine's.
[[ -n "${ASCEND_PKG}" && "${ASCEND_DIR}" == "${ASCEND_PKG}" ]] && ASCEND_DIR="$(dirname "${ASCEND_PKG}")"
ASCEND_HEAD="$(git -C "${ASCEND_DIR:-/nonexistent}" describe --always --dirty --tags 2>/dev/null)"
echo "[engine] vllm-ascend ${ASCEND_HEAD:-not a git checkout} at ${ASCEND_DIR:-unknown}"

# An unknown additional-config key reaches the terminal as a pydantic ValidationError
# against VllmConfig, which reads like a typo in this script's JSON. It usually is not:
# it is the served checkout being older than the key. Say which, before the launch.
needs_offload_key() {   # <config key> <the knob that sends it>
  [[ " ${OFFLOAD_KEYS} " == *" $1 "* ]] && return 0
  die "the vllm-ascend in this shell has no expert_offload_config.$1, so $2 cannot run.
       It is ${ASCEND_DIR:-unknown} at ${ASCEND_HEAD:-an unknown commit}, and the keys it
       accepts are: ${OFFLOAD_KEYS}.
       Pull the branch that adds the key into THAT checkout (an editable install needs no
       reinstall, but a stale non-editable copy in site-packages must be uninstalled), or
       clear the knob - an empty value omits its key and takes the engine's own default."
}
if (( OFFLOAD )); then
  echo "[engine] expert_offload_config accepts: ${OFFLOAD_KEYS:-unknown}"
  if [[ -z "${OFFLOAD_KEYS}" ]]; then
    warn "the engine's expert_offload_config keys could not be read, so this run's offload
            keys are unchecked; an unknown one fails at startup instead of here."
  else
    needs_offload_key num_device_experts "OFFLOAD=1"
    (( ! CACHE_STATS )) || needs_offload_key cache_stats_enabled "CACHE_STATS=1"
    (( ! SUBST )) || needs_offload_key resident_substitution "SUBST=1"
    (( ! POOL )) || needs_offload_key protected_positions "POOL=1"
    (( ! POOL )) || needs_offload_key suffix_experts "POOL=1"
  fi
fi
command -v ais_bench >/dev/null 2>&1 || die "ais_bench not on PATH"
# Offload keeps every expert in PINNED host RAM for the whole run, and the stock
# 64 MiB RLIMIT_MEMLOCK is orders of magnitude short of that.
if (( OFFLOAD && ! SKIP_SERVE )) && [[ "$(ulimit -l)" != unlimited ]]; then
  ulimit -l unlimited 2>/dev/null || warn "RLIMIT_MEMLOCK is $(ulimit -l) KiB and cannot be raised
            here, so pinning the host expert store may fail. Start the container with
            --ulimit memlock=-1."
fi
# MemAvailable counts reclaimable page cache, which is 4 KiB fragments, so it reads healthy
# while the supply of the 2 MiB compound pages the driver backs pinned memory with is
# exhausted — and reading the weights is itself what exhausts it. A pinned allocation then
# fails with "host out of memory" beside hundreds of free GB. This count is a snapshot of
# what the kernel can hand out now, and the load consumes it, so a healthy number here is
# necessary rather than sufficient.
if (( OFFLOAD && ! SKIP_SERVE && BUDDY_WARN )) && [[ -r /proc/buddyinfo ]]; then
  # The buddy order holding 2 MiB follows the page size: 4 KiB pages use order 9, the
  # 64 KiB pages common on ARM64 servers use order 5. Column 5 is order 0. One allocation
  # is served from a single node, so the smallest node is what governs it; the host-wide
  # total is reported beside it because a wide gap between the two is the skew itself.
  blocks=""; total=""
  read -r blocks total < <(awk -v ps="$(getconf PAGESIZE 2>/dev/null || echo 4096)" '
    BEGIN { order = 0; while ((2 ^ order) * ps < 2097152) order++ }
    $4 == "Normal" { node[$2] += $(5 + order); sum += $(5 + order) }
    END { for (n in node) if (lowest == "" || node[n] < lowest) lowest = node[n]
          print (lowest + 0), (sum + 0) }' /proc/buddyinfo 2>/dev/null)
  if [[ "${blocks}" =~ ^[0-9]+$ ]]; then
    echo "[host ] free 2 MiB blocks ${blocks} on the smallest node, ${total} host-wide (want >= ${BUDDY_WARN})"
    if (( blocks < BUDDY_WARN )); then
      warn "only ${blocks} free 2 MiB blocks on the smallest node, under the ${BUDDY_WARN} this
            wants. A pinned allocation is served from one node, so the ${total} host-wide does not
            help. Pinning the expert store may fail with 'host out of memory' while free RAM looks
            fine. As root, immediately before launching: echo 3 > /proc/sys/vm/drop_caches && echo 1
            > /proc/sys/vm/compact_memory, then re-check. Compaction holds for minutes, so run it
            last."
    fi
  fi
fi
clean_plog

# The perf summariser loads TOKENIZER only after every request is sent, so a bad
# value costs the summary, not the measurement.
if [[ "${RUN}" != acc ]] && (( TOKENIZER_CHECK )); then
  python3 -c 'import sys
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)' "${TOKENIZER}" >/dev/null 2>&1 \
    || warn "TOKENIZER='${TOKENIZER}' does not load under transformers; the perf SUMMARY may fail."
fi
if [[ "${RUN}" != perf ]]; then
  [[ " ${TASK_LIST} " != *" math500 "* ]] || python3 -c 'import math_verify, latex2sympy2_extended' 2>/dev/null \
    || die "math500 is scored by math_verify: pip install math-verify==0.5.2"
  [[ " ${TASK_LIST} " != *" humaneval "* ]] || python3 -c 'import human_eval' 2>/dev/null \
    || die "humaneval needs the open-compass human_eval fork (OpenAI's has its execution line
       commented out): git clone https://github.com/open-compass/human-eval && pip install -e ."
fi

# Pinned host RAM is unswappable, so an undersized host reaches the OOM killer.
# Two bands. Under the weights themselves the pinned store cannot be filled at
# all, so that is fatal. Under a 20% margin above them it can be: the server
# comes up with nothing left for the copies the load path makes or for anything
# else on the box, which thrashes rather than fails and is the operator's call.
if (( OFFLOAD && ! SKIP_SERVE )) && [[ "${WEIGHT_BYTES}" =~ ^[1-9][0-9]*$ ]]; then
  avail="$(awk '/^MemAvailable:/ {print $2 * 1024}' /proc/meminfo 2>/dev/null)"
  if [[ "${avail}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[host ] weights $(gib "${WEIGHT_BYTES}") GiB, available $(gib "${avail}") GiB (want >= $(gib $(( WEIGHT_BYTES * 6 / 5 ))) GiB)"
    # size * 1.2 > available, in integers: size * 6 > available * 5.
    if (( WEIGHT_BYTES > avail )); then
      die "$(gib "${WEIGHT_BYTES}") GiB of weights does not fit in the $(gib "${avail}") GiB of host
       RAM available: filling the pinned expert store reaches the OOM killer, which usually takes
       the server with it. Free memory first."
    elif (( WEIGHT_BYTES * 6 > avail * 5 )); then
      warn "only $(gib "${avail}") GiB of host RAM available for $(gib "${WEIGHT_BYTES}") GiB of
            weights, under the $(gib $(( WEIGHT_BYTES * 6 / 5 ))) GiB this wants. The server will
            come up, but with no headroom: expect swapping, and TPOT from this run is NOT a baseline."
    fi
  fi
fi

# ── launch ──────────────────────────────────────────────────────────────────
if (( SKIP_SERVE )); then
  http_req 5 "${HEALTH_URL}" >/dev/null 2>&1 || die "nothing healthy on :${PORT}"
  echo "[serve] SKIP_SERVE=1 — using whatever is on :${PORT} (pids $(port_pids))"
else
  (exec 6<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null && \
    die "port ${PORT} already in use by PID(s) $(port_pids)"
  trap 'on_signal INT' INT; trap 'on_signal TERM' TERM
  trap 'on_signal HUP' HUP; trap reap EXIT
  echo "[serve] launching (log ${SERVE_LOG}); up to ${WAIT}s for /health"
  : > "${SERVE_LOG}"
  # From OUT_DIR, so whatever the engine writes lands beside serve.log. The subshell is
  # not a group leader, so setsid execs in place and $! stays the server's pid.
  if command -v setsid >/dev/null 2>&1; then (cd "${OUT_DIR}" && exec setsid "${SERVE[@]}") >> "${SERVE_LOG}" 2>&1 &
  else (cd "${OUT_DIR}" && exec "${SERVE[@]}") >> "${SERVE_LOG}" 2>&1 & fi
  SERVE_PID=$!
  # setsid gives sid == pid, but not necessarily before bash returns from '&', and
  # without the sid reap() falls back to one pid, so poll for it.
  for ((i=0; i<50; i++)); do
    sid="$(ps -o sid= -p "${SERVE_PID}" 2>/dev/null | tr -d ' ')"
    [[ -z "${sid}" ]] && break
    [[ "${sid}" == "${SERVE_PID}" ]] && { SERVE_SID="${sid}"; break; }
    sleep 0.1
  done
  mirror_start
  ok=0
  for ((i=0; i<WAIT/2; i++)); do
    kill -0 "${SERVE_PID}" 2>/dev/null || die "serve exited during startup (see ${SERVE_LOG}).
       With offload on, suspect the admission check first: a device outside the STANDARD and
       FP8_OPTIMIZED families, an expert scheme no adapter serves, a compilation mode
       other than NONE + FULL_DECODE_ONLY, a parallel size above 1, or num_device_experts outside
       [top_k, num_experts) — the ValueError names the key. An unknown key inside
       --speculative-config also raises here. A shape mismatch in dsa_v1.py _build_sas_metadata
       during 'Capturing CUDA graphs' is the CANN 9.2.0 problem instead; ENFORCE_EAGER=1 gets past it."
    # /dev/tcp first: the port does not accept until uvicorn binds, and this costs
    # no process where http_req would cost one every 2s.
    if (exec 6<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
      http_req 5 "${HEALTH_URL}" >/dev/null 2>&1 && { ok=1; break; }
    fi
    (( i % 30 == 29 )) && echo "[serve] still waiting ($(( (i+1) * 2 ))s of ${WAIT}s) ..."
    sleep 2
  done
  (( ok )) || die "server not ready in ${WAIT}s (see ${SERVE_LOG})"
  echo "[serve] healthy"
  # The engine drops over-wide capture descriptors silently, so what it actually
  # captured is the only proof decode will not run eager.
  (( GRAPH_ON && OFFLOAD )) && \
    grep -ohE "Graph capturing finished[^,]*|'cudagraph_capture_sizes': \[[0-9, ]*\]" "${SERVE_LOG}" \
      2>/dev/null | sort -u | head -2 | cut -c1-110 | sed 's/^/  graph   : /'
  # The engine states its own feature set once, counting the layers that actually got
  # each one. That is what ran; everything above is only what this script asked for.
  (( OFFLOAD )) && \
    grep -ohE "Expert offload on .*" "${SERVE_LOG}" 2>/dev/null | head -1 | sed 's/^/  live    : /'
fi

# ── run ─────────────────────────────────────────────────────────────────────
rc=0
for step in "${PLAN[@]}"; do
  task="${step%:*}"; pass="${step#*:}"
  build_cmd "${task}" "${pass}"
  write_model_cfg "${task}" "${pass}" "${MODEL_TASK}"
  echo "[${pass}] ${task} ${T_DS[$task]}"
  show "${CMD[@]}"
  # On a TTY, AISBench's progress table goes straight to the terminal and the
  # serve.log mirror pauses so the two do not interleave.
  if [[ -t 3 ]]; then
    mirror_stop; "${CMD[@]}" >&3 2>&3; step_rc=$?; mirror_start
  else
    "${CMD[@]}"; step_rc=$?
  fi
  (( step_rc != 0 )) && rc=${step_rc}
  report_step "${task}" "${pass}" "${step_rc}"
  # ais_bench exits 0 on HTTP 500s, so its rc cannot see a dead engine.
  dead="$(grep -nE 'engine core exited unexpectedly|EngineDeadError|EngineCore: trigger received signal' \
          "${SERVE_LOG}" 2>/dev/null | head -3)"
  if [[ -n "${dead}" ]]; then
    echo "[!!] ENGINE DIED DURING THIS PASS — these numbers are NOT a measurement. The API server"
    echo "     stayed up and answered the rest with 500s, which is why ais_bench may have exited 0."
    sed 's/^/     /' <<<"${dead}"
    rc=1; break
  fi
done

# Ask the engine for the table while it is still alive and idle: every prompt is served,
# so the numbers are final, and this exercises the busy loop instead of the shutdown
# signal that EngineCore on this host does not service. /collective_rpc is a dev-mode
# route, which VLLM_SERVER_DEV_MODE above enables.
if (( CACHE_STATS && OFFLOAD )); then
  echo "[stats] POST /collective_rpc report_expert_cache_stats"
  rpc_err="$(http_req 120 "http://127.0.0.1:${PORT}/collective_rpc" \
             '{"method":"report_expert_cache_stats"}' 2>&1 >/dev/null)" \
    || warn "the engine did not answer /collective_rpc (${rpc_err:-no detail}). Either the served
            tree has no report_expert_cache_stats worker method, or dev mode is off, or the engine
            loop itself is stuck — the last one would also explain the ignored shutdown signal."
fi

(( SKIP_SERVE )) || reap
# The logged table is the artifact; the call above is only the trigger. Each branch names one
# distinct reason it can be missing, because they are indistinguishable from the outside.
if (( CACHE_STATS && OFFLOAD )); then
  # One multi-line log record holds the whole table, so lift the last one out: from the rule
  # above its title down to the first line that carries a log prefix again.
  table_at="$(grep -n 'expert offload cache hit rate' "${SERVE_LOG}" 2>/dev/null | tail -1 | cut -d: -f1)"
  table=""
  (( ${table_at:-0} > 1 )) && table="$(tail -n "+$(( table_at - 1 ))" "${SERVE_LOG}" |
    awk 'NR > 2 && /^[([]|^(INFO|WARNING|ERROR|DEBUG|CRITICAL)[ :]/ { exit } { print }')"
  if [[ -n "${table}" ]]; then
    echo "[stats] from ${SERVE_LOG}:"; sed 's/^/           /' <<<"${table}"
  elif grep -q 'no decode step used the slot cache' "${SERVE_LOG}" 2>/dev/null; then
    echo "[stats] the engine reported no usable step: nothing closed with the slot cache in use —"
    echo "        a prefill-only run, every decode step over slot capacity, or every routed layer"
    echo "        hash-routed (the 'Expert offload on N layers' line counts those)."
  elif (( SKIP_SERVE )); then
    echo "[stats] SKIP_SERVE=1: the reused server logged its table to its own console, which is"
    echo "        not ${SERVE_LOG}. Read it wherever that server writes."
  elif grep -q 'cache statistics armed' "${SERVE_LOG}" 2>/dev/null; then
    echo "[stats] armed, but nothing was emitted: the call above did not reach the collector and"
    echo "        EngineCore did not reach teardown either. The shutdown lines in serve.log say"
    echo "        whether it ever ran its signal handler."
  else
    echo "[stats] serve.log has no arming line: the served tree (${ASCEND_HEAD:-unknown commit})"
    echo "        does not report cache statistics."
  fi
fi
echo "[done] rc=${rc}   finished $(date '+%F %T')   everything under ${OUT_DIR}"
sleep 1     # the tee behind the process substitution is asynchronous
# The passes above set rc, and so does the engine-died check, which is the one
# that matters: the API server answers a dead engine with 500s, ais_bench exits
# 0 regardless, and those numbers are not a measurement. Say so in the exit
# status as well as in the log, so `./moe_offload_aisbench.sh && compare ...`
# cannot treat a dead run as a result. reap() has already run; the EXIT trap
# finds nothing left to do.
exit "${rc}"
