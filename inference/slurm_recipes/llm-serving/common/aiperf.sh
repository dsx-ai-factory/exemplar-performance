#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The aiperf benchmark of the Slurm serving configs. A config mounts this folder from $LLMB_REPO and runs this file as
# its custom benchmark.command in the aiperf container (model at /model, logs at /logs): one aiperf profile per
# concurrency against the chat completions endpoint, each in /logs/aiperf/concurrency_<N>. A failed run fails the
# script once every concurrency has run. Settings, from benchmark.env:
#   CONCURRENCIES, AIPERF_MODEL_ID, SYN_SEED  the concurrencies, the served model name, the random seed
#   DATASET_TYPE, DATASET_PATH                a recorded dataset; synthetic (the default) generates the requests
#   NUM_DATASET_ENTRIES                       entries read from the dataset, or generated with SYN_ISL and SYN_OSL
#   BENCH_DURATION                            seconds measured at each concurrency on a recorded dataset
#   DATASET_MAX_CONTEXT_LENGTH                when set, leaves out dataset sessions whose peak context exceeds it
#   CACHE_BUST                                when set, aiperf --cache-bust on a dataset
#   SYN_ISL, SYN_OSL                          synthetic input and output lengths
#   SYN_LENGTH_DISTRIBUTION=bounded_uniform   lengths drawn as sa-bench draws them, uniformly from SYN_RANGE_RATIO x
#                                             SYN_NOMINAL_ISL (or _OSL) to the nominal, the input's with the template
#                                             (needs both request-count multipliers)
#   WARMUP_REQUEST_MULTIPLIER                 when set, times the concurrency, the warm-up request count
#   REQUEST_COUNT_MULTIPLIER                  when set, times the concurrency, the measured request count
#   CONNECTION_REUSE_STRATEGY                 default sticky-user-sessions
#   AIPERF_CHAT_TEMPLATE_KWARGS               when set, a JSON object sent with every request as chat_template_kwargs
#   AIPERF_REASONING_EFFORT                   when set, sent with every request as reasoning_effort
set -euo pipefail
# The aiperf image keeps aiperf and the Python it runs in /opt/aiperf/venv, which the PATH srun passes may lack.
if [ -d /opt/aiperf/venv/bin ]; then
    PATH=/opt/aiperf/venv/bin:$PATH
fi
status=0
for N in $CONCURRENCIES; do
    set -- profile \
        --url http://localhost:8000 \
        --model "$AIPERF_MODEL_ID" \
        --tokenizer /model \
        --tokenizer-trust-remote-code \
        --use-server-token-count \
        --endpoint-type chat \
        --streaming \
        --random-seed "$SYN_SEED" \
        --concurrency "$N" \
        --num-profile-runs 1 \
        ${WARMUP_REQUEST_MULTIPLIER:+--warmup-request-count $((WARMUP_REQUEST_MULTIPLIER * N))} \
        ${REQUEST_COUNT_MULTIPLIER:+--request-count $((REQUEST_COUNT_MULTIPLIER * N))} \
        --request-timeout-seconds 3600 \
        --extra-inputs ignore_eos:true \
        --connection-reuse-strategy "${CONNECTION_REUSE_STRATEGY:-sticky-user-sessions}" \
        --ui simple \
        --artifact-dir "/logs/aiperf/concurrency_$N"
    if [ -n "${AIPERF_CHAT_TEMPLATE_KWARGS:-}" ]; then
        set -- "$@" --extra-inputs "{\"chat_template_kwargs\":$AIPERF_CHAT_TEMPLATE_KWARGS}"
    fi
    if [ -n "${AIPERF_REASONING_EFFORT:-}" ]; then
        set -- "$@" --extra-inputs "{\"reasoning_effort\":\"$AIPERF_REASONING_EFFORT\"}"
    fi
    trace=""
    if [ "${DATASET_TYPE:-synthetic}" != synthetic ]; then
        set -- "$@" --custom-dataset-type "$DATASET_TYPE" --input-file "$DATASET_PATH" \
            --num-dataset-entries "$NUM_DATASET_ENTRIES" --benchmark-duration "$BENCH_DURATION"
        if [ -n "${DATASET_MAX_CONTEXT_LENGTH:-}" ]; then
            set -- "$@" --max-context-length "$DATASET_MAX_CONTEXT_LENGTH"
        fi
        if [ -n "${CACHE_BUST:-}" ]; then
            set -- "$@" --cache-bust "$CACHE_BUST"
        fi
    elif [ "${SYN_LENGTH_DISTRIBUTION:-}" = bounded_uniform ]; then
        trace=$(mktemp -d)/bounded-uniform-$N.jsonl
        # The warm-up requests, then the measured ones, each phase drawn with a fresh generator seeded
        # SYN_SEED, as sa-bench starts one process per phase. aiperf reads the file as single_turn records.
        python3 - "$trace" "$N" << 'PY'
import json
import os
import sys
from multiprocessing import get_context

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
from transformers import AutoTokenizer

path, concurrency = sys.argv[1], int(sys.argv[2])
isl, osl = int(os.environ["SYN_NOMINAL_ISL"]), int(os.environ["SYN_NOMINAL_OSL"])
ratio, seed = float(os.environ["SYN_RANGE_RATIO"]), int(os.environ["SYN_SEED"])
tokenizer = AutoTokenizer.from_pretrained("/model", trust_remote_code=True)
messages = [{"role": "user", "content": "a"}]
template = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
content_isl = isl - (len(tokenizer.encode(template, add_special_tokens=False)) - 1)
if content_isl <= 0 or not 0 < ratio <= 1:
    raise SystemExit(f"bounded_uniform: nominal ISL {isl} with range ratio {ratio} leaves no content")
vocab = tokenizer.vocab_size


def text(request):
    """The prompt of `n` tokens a request draws: token ids from its offset, decoded, re-encoded and cut to n."""
    i, n, offset = request
    ids = [(offset + i + j) % vocab for j in range(int(n * 1.5))]
    source = tokenizer.decode(ids, skip_special_tokens=False)
    return tokenizer.decode(tokenizer.encode(source, add_special_tokens=False)[:n], skip_special_tokens=False)


# Forked workers build the prompts; the lengths and offsets are drawn here, so the file does not depend on them.
with get_context("fork").Pool(min(48, os.cpu_count() or 1)) as pool, open(path, "w", encoding="utf-8") as out:
    for phase, multiplier in (("warmup", "WARMUP_REQUEST_MULTIPLIER"), ("profile", "REQUEST_COUNT_MULTIPLIER")):
        count = int(os.environ[multiplier]) * concurrency
        rng = np.random.RandomState(seed)
        inputs = rng.randint(int(content_isl * ratio) if content_isl > 1 else 1, content_isl + 1, size=count)
        outputs = rng.randint(int(osl * ratio) if osl > 1 else 1, osl + 1, size=count)
        offsets = rng.randint(0, vocab, size=count)
        requests = [(i, int(n), int(offset)) for i, (n, offset) in enumerate(zip(inputs, offsets))]
        for i, (prompt, m) in enumerate(zip(pool.imap(text, requests, chunksize=64), outputs)):
            record = {"session_id": f"{phase}-{i:06d}", "text": prompt, "output_length": int(m)}
            out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
PY
        set -- "$@" --input-file "$trace"
    else
        set -- "$@" --isl "$SYN_ISL" --osl "$SYN_OSL" --num-dataset-entries "$NUM_DATASET_ENTRIES"
    fi
    echo "aiperf at concurrency $N: aiperf $*"
    aiperf "$@" || status=1
    if [ -n "$trace" ]; then
        rm -f "$trace" && rmdir "${trace%/*}"
    fi
done
exit "$status"
