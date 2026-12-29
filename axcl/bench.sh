#!/bin/bash
# Qwen4-35B-A3B (NVFP4) AXCL strict cold-start benchmark (aligned with official bench.sh).
# Usage:
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-AX8860-llama.cpp sh axcl/bench.sh
#   MODEL_DIR=... GGML_AXERA_Q4E_PLE_DEV=1 sh axcl/bench.sh           # offload PLE to AX8860 CMM
# Overrides: MODEL_DIR, BIN_DIR, AXCL_LIB_DIR, LOG_DIR, COLD_START (default 1),
#            GGML_AXERA_Q4E_PLE_DEV (default 0),
#            BENCH_BASE (1), BENCH_SPEC_MODES ("off dflash"), BENCH_MU (1).

[ -r /etc/profile.d/axhelix.sh ] && source /etc/profile.d/axhelix.sh
set -u

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
BIN_DIR=${BIN_DIR:-$REPO_DIR/build-axcl/bin}
AXCL_LIB_DIR=${AXCL_LIB_DIR:-/usr/local/axhelix/lib}

H=${MODEL_DIR:-${H:-}}
if [ -z "$H" ] || [ ! -d "$H" ]; then
    echo "ERROR: Set MODEL_DIR to your Qwen4-35B-A3B-AX8860-llama.cpp directory." >&2
    exit 1
fi
BIN=${BIN:-$BIN_DIR/llama-completion}
SRV=${SRV:-$BIN_DIR/llama-server}
if [ ! -x "$BIN" ] || [ ! -x "$SRV" ]; then
    echo "ERROR: AXCL binaries not found in BIN_DIR=$BIN_DIR" >&2
    exit 1
fi

export LD_LIBRARY_PATH="${AXCL_LIB_DIR}:${BIN_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_AXERA_KERNEL_DIR=${GGML_AXERA_KERNEL_DIR:-$H/kernels}
export GGML_AXERA_ASYNC=${GGML_AXERA_ASYNC:-1}
export GGML_AXERA_Q4E_PLE_DEV=${GGML_AXERA_Q4E_PLE_DEV:-0}

if [ "$GGML_AXERA_Q4E_PLE_DEV" != "0" ] && [ ! -f "$GGML_AXERA_KERNEL_DIR/libqwen4_ple_kernel.so" ]; then
    echo "ERROR: GGML_AXERA_Q4E_PLE_DEV=$GGML_AXERA_Q4E_PLE_DEV requires $GGML_AXERA_KERNEL_DIR/libqwen4_ple_kernel.so" >&2
    exit 1
fi

G=${GGUF:-$H/Qwen4-35B-A3B-NVFP4.gguf}
COLD_START=${COLD_START:-1}
COLD_LOG_DIR=${LOG_DIR:-${COLD_LOG_DIR:-$PWD/axcl_bench_qwen4_$(date +%Y%m%d_%H%M%S)}}
D=${D:-$COLD_LOG_DIR/bench-logs}
mkdir -p "$D"
echo "RUNNING" > "$COLD_LOG_DIR/status"

drop_caches_for() {
    phase="$1"
    echo "$phase" > "$COLD_LOG_DIR/current_phase"
    if [ "$COLD_START" != "0" ]; then
        sync
        if [ "$(id -u)" -eq 0 ]; then
            echo 3 > /proc/sys/vm/drop_caches
        else
            sudo -n sh -c "echo 3 > /proc/sys/vm/drop_caches" || sudo sh -c "echo 3 > /proc/sys/vm/drop_caches"
        fi
        echo "=== DROP_CACHES [$phase] ($(date '+%F %T')) ==="
        free -h | head -n 3
    else
        echo "=== PHASE [$phase] (COLD_START=0, $(date '+%F %T')) ==="
    fi
}

BENCH_BASE=${BENCH_BASE:-1}
BENCH_SPEC_MODES=${BENCH_SPEC_MODES:-"off dflash"}
BENCH_MU=${BENCH_MU:-1}
SPEC_PORT=${SPEC_PORT:-${MTP_PORT:-18089}}

extract() {
    line=$1; kind=$2
    case "$kind" in
        ms)  printf '%s\n' "$line" | sed -n 's/.*= *\([0-9][0-9.]*\) ms.*/\1/p' ;;
        tps) printf '%s\n' "$line" | sed -n 's/.*, *\([0-9][0-9.]*\) tokens per second.*/\1/p' ;;
        n)   printf '%s\n' "$line" | sed -n 's/.*ms \/ *\([0-9][0-9]*\) tokens.*/\1/p' ;;
    esac
}

run_case() {
    tag=$1; prompt=$2; ctx=$3
    drop_caches_for "Baseline:$tag"
    log=$D/$tag.log
    start=$(date +%s)
    "$BIN" -m "$G" -ngl 99 -c "$ctx" -b 4096 -ub 4096 -f "$prompt" \
        -n 128 --temp 0 -no-cnv --no-display-prompt > "$log" 2>&1
    rc=$?
    elapsed=$(( $(date +%s) - start ))
    pline=$(grep -a 'prompt eval time' "$log" | tail -1)
    eline=$(grep -a '       eval time' "$log" | tail -1)
    pms=$(extract "$pline" ms); [ -n "$pms" ] || pms=NA
    ptps=$(extract "$pline" tps); [ -n "$ptps" ] || ptps=NA
    ptok=$(extract "$pline" n); [ -n "$ptok" ] || ptok=NA
    dtps=$(extract "$eline" tps); [ -n "$dtps" ] || dtps=NA
    printf 'RESULT tag=%-10s prompt=%-10s prompt_tokens=%-5s prompt_ms=%-9s prompt_tok_s=%-9s decode_tok_s=%-9s elapsed_s=%-4s rc=%s\n' \
        "$tag" "$(basename "$prompt")" "$ptok" "$pms" "$ptps" "$dtps" "$elapsed" "$rc"
}

echo "BENCH_META package=$H"
echo "BENCH_META libax_engine_md5=$(md5sum /opt/lib/libax_engine.so 2>/dev/null | awk '{print $1}')"
echo "BENCH_META kernels_md5_md5=$(md5sum "$GGML_AXERA_KERNEL_DIR/kernels.md5" 2>/dev/null | awk '{print $1}')"
echo "BENCH_META completion_md5=$(md5sum "$BIN" 2>/dev/null | awk '{print $1}')"
echo "BENCH_META server_md5=$(md5sum "$SRV" 2>/dev/null | awk '{print $1}')"
echo "BENCH_META bin_commit=$(cat "$H/BIN_COMMIT" 2>/dev/null | tr -d '\n')"

if [ "$BENCH_BASE" = 1 ]; then
    echo "BENCH_WARMUP skipped (strict per-item cold-start mode)"
    run_case short "$H/p_short.txt" 16384
    run_case p4k   "$H/p4k.txt"     8192
    run_case p8k   "$H/p8k.txt"     16384
    run_case p32k  "$H/p32k.txt"    65536
fi

SPEC_SPID=""
cleanup_spec_server() {
    if [ -n "${SPEC_SPID:-}" ]; then
        kill "$SPEC_SPID" 2>/dev/null || true
        wait "$SPEC_SPID" 2>/dev/null || true
        SPEC_SPID=""
    fi
}
trap cleanup_spec_server EXIT INT TERM

# Single-user speculative decoding comparison (--jinja --reasoning off, /v1/chat/completions)
run_spec_mode() {
    mode=$1
    drop_caches_for "Single:$mode"
    log=$D/spec_${mode}.log
    out_json=$D/spec_${mode}.json
    case "$mode" in
        dflash)
            "$SRV" -m "$G" -ngl 99 -c 8192 -b 4096 -ub 4096 -np 1 -ctxcp 0 --cache-ram 0 --metrics \
                --jinja --reasoning off --host 127.0.0.1 --port "$SPEC_PORT" \
                --spec-type draft-dflash --spec-draft-n-max 7 \
                --no-warmup --no-webui > "$log" 2>&1 &
            ;;
        mtp|on)
            "$SRV" -m "$G" -ngl 99 -c 8192 -b 4096 -ub 4096 -np 1 -ctxcp 0 --cache-ram 0 --metrics \
                --jinja --reasoning off --host 127.0.0.1 --port "$SPEC_PORT" \
                --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling greedy \
                --no-warmup --no-webui > "$log" 2>&1 &
            ;;
        off)
            "$SRV" -m "$G" -ngl 99 -c 8192 -b 4096 -ub 4096 -np 1 -ctxcp 0 --cache-ram 0 --metrics \
                --jinja --reasoning off --host 127.0.0.1 --port "$SPEC_PORT" \
                --no-warmup --no-webui > "$log" 2>&1 &
            ;;
        *)
            echo "ERROR unknown spec mode: $mode (expected off, mtp, or dflash)"
            return 1
            ;;
    esac
    SPEC_SPID=$!
    python3 - "$mode" "$SPEC_PORT" "$SPEC_SPID" "$out_json" <<'PYSPEC'
import json, os, sys, time, urllib.request

mode, port, spid, out_json = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
base = f"http://127.0.0.1:{port}"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

t0 = time.time()
ready = False
while time.time() - t0 < 240:
    try:
        with opener.open(f"{base}/health", timeout=2) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        pass
    try:
        os.kill(spid, 0)
    except OSError:
        print(f"ERROR spec_{mode} server exited before health", flush=True)
        sys.exit(1)
    time.sleep(0.5)

if not ready:
    print(f"ERROR spec_{mode} server health timeout", flush=True)
    sys.exit(1)

ready_s = time.time() - t0
print(f"INFO spec_{mode} ready_s={ready_s:.2f}", flush=True)

def read_metrics():
    with opener.open(f"{base}/metrics", timeout=5) as r:
        txt = r.read().decode("utf-8", errors="replace")
    vals = {}
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        if "spec_decode" in line:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    vals[parts[0]] = float(parts[-1])
                except ValueError:
                    pass
    return vals

cases = [
    ("english",     "Explain how modern out-of-order CPU pipelines handle branch mispredictions, reorder buffers, and speculative memory loads in clear technical prose.", 512),
    ("svg_pelican", "Generate a complete, self-contained animated SVG of a pelican riding a bicycle, with spinning wheels, pedaling legs, flapping wings, and a moving background.", 1024),
    ("chinese",     "请详细说明现代大语言模型推理中投机解码（Speculative Decoding）的基本原理、接受率对加速比的影响，以及在内存带宽受限硬件上的主要优化方向。", 512),
    ("maclaurin",   "Derive the Maclaurin series up to the x^7 term for e^x, sin(x), cos(x), and ln(1+x) step by step, then use them to evaluate lim_{x->0} (sin(x) - x + x^3/6) / x^5.", 1536),
]

prev = read_metrics()
results = {}
for tag, prompt, max_tok in cases:
    payload = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tok,
        "temperature": 0.0,
        "cache_prompt": False,
        "id_slot": 0,
    }).encode("utf-8")
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    ts = time.time()
    with opener.open(req, timeout=300) as r:
        resp = json.loads(r.read().decode("utf-8"))
    elapsed = time.time() - ts
    tm = resp.get("timings", {})
    cur = read_metrics()
    acc = cur.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0) - prev.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)
    dft = cur.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0) - prev.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
    rate = (acc / dft) if dft > 0 else 0.0
    prev = cur
    rec = {
        "prompt_tokens": int(tm.get("prompt_n", 0)),
        "prompt_ms": float(tm.get("prompt_ms", 0.0)),
        "prompt_tok_s": float(tm.get("prompt_per_second", 0.0)),
        "pred_tokens": int(tm.get("predicted_n", 0)),
        "pred_ms": float(tm.get("predicted_ms", 0.0)),
        "decode_tok_s": float(tm.get("predicted_per_second", 0.0)),
        "accepted": int(round(acc)),
        "draft_tokens": int(round(dft)),
        "accept_rate": rate,
        "elapsed_s": elapsed,
    }
    results[tag] = rec
    print(
        f"RESULT spec={mode:<6s} tag={tag:<11s} prompt_tokens={rec['prompt_tokens']:<5d} "
        f"prompt_ms={rec['prompt_ms']:<8.1f} pred_tokens={rec['pred_tokens']:<4d} "
        f"decode_tok_s={rec['decode_tok_s']:<6.2f} accepted={rec['accepted']:<4d} "
        f"draft_tokens={rec['draft_tokens']:<4d} accept_rate={rec['accept_rate']:.4f}",
        flush=True,
    )

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
PYSPEC
    rc=$?
    cleanup_spec_server
    return "$rc"
}

if [ -n "$BENCH_SPEC_MODES" ]; then
    echo "BENCH_SPEC_START modes=$BENCH_SPEC_MODES"
    if [ -x "$SRV" ] && command -v python3 >/dev/null 2>&1; then
        spec_ok=1
        for mode in $BENCH_SPEC_MODES; do
            if ! run_spec_mode "$mode"; then
                spec_ok=0
                break
            fi
        done
        if [ "$spec_ok" = 1 ]; then
            python3 - "$D" $BENCH_SPEC_MODES <<'PYCMP'
import json, os, sys

d = sys.argv[1]
modes = sys.argv[2:]
data = {}
for m in modes:
    p = os.path.join(d, f"spec_{m}.json")
    if os.path.isfile(p):
        data[m] = json.load(open(p, encoding="utf-8"))

off = data.get("off")
for tag in ("english", "svg_pelican", "chinese", "maclaurin"):
    parts = [f"RESULT spec_cmp tag={tag:<11s}"]
    base_tps = off[tag]["decode_tok_s"] if off and tag in off else 0.0
    if off and tag in off:
        parts.append(f"prompt_tokens={off[tag]['prompt_tokens']:<5d}")
        parts.append(f"off_tok_s={base_tps:<6.2f}")
    for m in modes:
        if m == "off" or m not in data or tag not in data[m]:
            continue
        r = data[m][tag]
        tps = r["decode_tok_s"]
        sp = (tps / base_tps) if base_tps > 0 else 0.0
        sp_s = f" ({sp:.2f}x)" if base_tps > 0 else ""
        parts.append(f"{m}_tok_s={tps:<6.2f}{sp_s} {m}_acc={r['accept_rate']*100:.1f}%")
    print(" ".join(parts), flush=True)
PYCMP
        fi
    else
        echo "ERROR spec benchmark requires executable bin/llama-server and python3"
    fi
fi

# Multi-user concurrent serving benchmarks (-c 131072 -kvu, --jinja --reasoning off)
run_mu_suite() {
    suite=$1; np=$2; spec_flag=$3
    drop_caches_for "Multi:$suite"
    log=$D/mu_${suite}.log
    out_json=$D/mu_${suite}.json
    if [ "$spec_flag" = "dflash" ]; then
        "$SRV" -m "$G" -ngl 99 -c 131072 -b 4096 -ub 4096 -np "$np" -kvu -ctxcp 0 --cache-ram 0 --metrics \
            --jinja --reasoning off --host 127.0.0.1 --port "$SPEC_PORT" \
            --spec-type draft-dflash --spec-draft-n-max 7 \
            --no-warmup --no-webui > "$log" 2>&1 &
    else
        "$SRV" -m "$G" -ngl 99 -c 131072 -b 4096 -ub 4096 -np "$np" -kvu -ctxcp 0 --cache-ram 0 --metrics \
            --jinja --reasoning off --host 127.0.0.1 --port "$SPEC_PORT" \
            --no-warmup --no-webui > "$log" 2>&1 &
    fi
    SPEC_SPID=$!
    python3 - "$suite" "$np" "$SPEC_PORT" "$SPEC_SPID" "$out_json" <<'PYMU'
import concurrent.futures, json, os, sys, threading, time, urllib.request

suite, np_slots, port, spid, out_json = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
base = f"http://127.0.0.1:{port}"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

t0 = time.time()
ready = False
while time.time() - t0 < 240:
    try:
        with opener.open(f"{base}/health", timeout=2) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        pass
    try:
        os.kill(spid, 0)
    except OSError:
        print(f"ERROR mu_{suite} server exited before health", flush=True)
        sys.exit(1)
    time.sleep(0.5)

if not ready:
    print(f"ERROR mu_{suite} server health timeout", flush=True)
    sys.exit(1)

print(f"INFO mu_{suite} np={np_slots} ready_s={time.time() - t0:.2f}", flush=True)

def read_metrics():
    with opener.open(f"{base}/metrics", timeout=5) as r:
        txt = r.read().decode("utf-8", errors="replace")
    vals = {}
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        if "spec_decode" in line:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    vals[parts[0]] = float(parts[-1])
                except ValueError:
                    pass
    return vals

P_MACLAURIN = "Derive the Maclaurin series up to the x^7 term for e^x, sin(x), cos(x), and ln(1+x) step by step, then use them to evaluate lim_{x->0} (sin(x) - x + x^3/6) / x^5."
P_SVG = "Generate a complete, self-contained animated SVG of a pelican riding a bicycle, with spinning wheels, pedaling legs, flapping wings, and a moving background."
P_CN = [
    "请详细介绍一下上海周末两日游的经典路线、交通建议和必尝本地美食，分上午、下午、晚上整理。",
    "请详细说明现代大语言模型推理中投机解码的基本原理、接受率对加速比的影响，以及边缘芯片上的优化方向。",
    "请给一名刚入职的嵌入式 Linux 工程师写一份 30 天上手计划，涵盖驱动调试、性能优化与排查工具链。",
    "请用通俗易懂的方式解释新能源汽车的 800V 高压快充平台相比 400V 平台的优势、成本挑战和热管理要点。",
]
P_EN = [
    "Explain how modern out-of-order CPU pipelines handle branch mispredictions, reorder buffers, and speculative memory loads in clear technical prose.",
    "Explain the architecture of Linux epoll, io_uring, and zero-copy networking, comparing their trade-offs for high-concurrency servers.",
]

if suite == "np4_dflash":
    waves = [
        ("mu4_maclaurin",   [P_MACLAURIN] * 4, 1536),
        ("mu4_svg_pelican", [P_SVG] * 4,       1024),
        ("mu4_cn_chat",     P_CN[:4],           512),
    ]
elif suite == "np8_dflash":
    waves = [
        ("mu8_maclaurin",   [P_MACLAURIN] * 8, 1024),
        ("mu8_svg_pelican", [P_SVG] * 8,       1024),
        ("mu8_mixed",       [P_MACLAURIN, P_MACLAURIN, P_SVG, P_SVG, P_EN[0], P_EN[1], P_CN[0], P_CN[1]], 512),
    ]
elif suite == "np8_batch8":
    waves = [
        ("mu8_batch8",      [P_MACLAURIN, P_SVG, P_EN[0], P_CN[0], P_MACLAURIN, P_SVG, P_EN[1], P_CN[1]], 256),
    ]
else:
    waves = []

prev = read_metrics()
results = {}
for tag, prompts, max_tok in waves:
    n = len(prompts)
    barrier = threading.Barrier(n)
    def one(idx, prompt):
        payload = json.dumps({
            "model": "qwen4",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tok,
            "temperature": 0.0,
            "cache_prompt": False,
        }).encode("utf-8")
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
        barrier.wait()
        ts = time.perf_counter()
        with opener.open(req, timeout=600) as r:
            resp = json.loads(r.read().decode("utf-8"))
        wall = time.perf_counter() - ts
        tm = resp.get("timings", {})
        return {
            "user": idx,
            "prompt_tokens": int(tm.get("prompt_n", 0)),
            "prompt_ms": float(tm.get("prompt_ms", 0.0)),
            "pred_tokens": int(tm.get("predicted_n", 0)),
            "pred_ms": float(tm.get("predicted_ms", 0.0)),
            "decode_tok_s": float(tm.get("predicted_per_second", 0.0)),
            "wall_s": wall,
        }

    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(one, i, p) for i, p in enumerate(prompts)]
        rows = [f.result() for f in futs]
    wave_wall = time.perf_counter() - t_start
    cur = read_metrics()
    acc = cur.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0) - prev.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)
    dft = cur.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0) - prev.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
    rate = (acc / dft) if dft > 0 else 0.0
    prev = cur

    total_pred = sum(r["pred_tokens"] for r in rows)
    max_pred_s = max((r["pred_ms"] / 1000.0 for r in rows), default=0.0)
    agg_dec = (total_pred / max_pred_s) if max_pred_s > 0 else 0.0
    agg_wall = (total_pred / wave_wall) if wave_wall > 0 else 0.0
    sum_user = sum(r["decode_tok_s"] for r in rows)
    avg_user = sum_user / n
    rec = {
        "conc": n,
        "total_pred": total_pred,
        "wave_wall_s": wave_wall,
        "agg_wall_tok_s": agg_wall,
        "agg_dec_tok_s": agg_dec,
        "sum_user_tok_s": sum_user,
        "avg_user_tok_s": avg_user,
        "min_user_tok_s": min(r["decode_tok_s"] for r in rows),
        "max_user_tok_s": max(r["decode_tok_s"] for r in rows),
        "accepted": int(round(acc)),
        "draft_tokens": int(round(dft)),
        "accept_rate": rate,
        "users": rows,
    }
    results[tag] = rec
    print(
        f"RESULT mu={suite:<10s} tag={tag:<15s} conc={n} total_pred={total_pred:<5d} "
        f"wave_wall_s={wave_wall:<6.2f} agg_wall={agg_wall:<6.2f} agg_dec={agg_dec:<6.2f} "
        f"sum_user={sum_user:<6.2f} avg_user={avg_user:<5.2f} acc={rate*100:.1f}%",
        flush=True,
    )

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
PYMU
    rc=$?
    cleanup_spec_server
    return "$rc"
}

if [ "$BENCH_MU" = 1 ]; then
    echo "BENCH_MU_START"
    if [ -x "$SRV" ] && command -v python3 >/dev/null 2>&1; then
        run_mu_suite np4_dflash 4 dflash || true
        run_mu_suite np8_dflash 8 dflash || true
        run_mu_suite np8_batch8 8 off    || true
    else
        echo "ERROR multi-user benchmark requires executable bin/llama-server and python3"
    fi
fi

echo BENCH_DONE

echo "DONE" > "$COLD_LOG_DIR/status"
