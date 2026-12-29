#!/bin/bash
# Qwen3.6-35B-A3B (NVFP4) AXCL strict cold-start benchmark (aligned with official bench.sh).
# Usage:
#   MODEL_DIR=/path/to/Qwen3.6-35B-A3B-AX8860-llama.cpp bash axcl/bench.sh
# Overrides: MODEL_DIR, BIN_DIR, AXCL_LIB_DIR, LOG_DIR, COLD_START (default 1).

[ -r /etc/profile.d/axhelix.sh ] && source /etc/profile.d/axhelix.sh
set -u

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
BIN_DIR=${BIN_DIR:-$REPO_DIR/build-axcl/bin}
AXCL_LIB_DIR=${AXCL_LIB_DIR:-/usr/local/axhelix/lib}

H=${MODEL_DIR:-${H:-}}
if [ -z "$H" ] || [ ! -d "$H" ]; then
    echo "ERROR: Set MODEL_DIR to your Qwen3.6-35B-A3B-AX8860-llama.cpp directory." >&2
    exit 1
fi
BIN=${BIN:-$BIN_DIR/llama-completion}
SRV=${SRV:-$BIN_DIR/llama-server}
MTMD=${MTMD:-$BIN_DIR/llama-mtmd-cli}
if [ ! -x "$BIN" ] || [ ! -x "$SRV" ]; then
    echo "ERROR: AXCL binaries not found in BIN_DIR=$BIN_DIR" >&2
    exit 1
fi

export LD_LIBRARY_PATH="${AXCL_LIB_DIR}:${BIN_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_AXERA_KERNEL_DIR=${GGML_AXERA_KERNEL_DIR:-$H/kernels}
export GGML_AXERA_ASYNC=${GGML_AXERA_ASYNC:-1}
G=${GGUF:-$H/qwen3.6-35b-a3b-nvfp4.gguf}
DF=${DFLASH_GGUF:-$H/qwen3.6-35b-a3b-dflash2-bf16.gguf}

COLD_START=${COLD_START:-1}
LOGDIR=${LOG_DIR:-$PWD/axcl_bench_qwen36_$(date +%Y%m%d_%H%M%S)}
D="$LOGDIR/bench-logs"
mkdir -p "$D"


drop_caches_for() {
    phase="$1"
    echo "$phase" > "$LOGDIR/current_phase"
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

extract() {
    line=$1; kind=$2
    case "$kind" in
        ms)  printf '%s\n' "$line" | sed -n 's/.*= *\([0-9][0-9.]*\) ms.*/\1/p' ;;
        tps) printf '%s\n' "$line" | sed -n 's/.*, *\([0-9][0-9.]*\) tokens per second.*/\1/p' ;;
        n)   printf '%s\n' "$line" | sed -n 's/.*ms \/ *\([0-9][0-9]*\) tokens.*/\1/p' ;;
    esac
}

run_case() {
    tag=$1; ctx=$2; prompt=$3
    drop_caches_for "Baseline:$tag"
    log="$D/$tag.log"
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
    printf 'RESULT tag=%-16s c=%-6s prompt=%-12s prompt_tokens=%-5s prompt_ms=%-9s prompt_tok_s=%-9s decode_tok_s=%-9s elapsed_s=%-4s rc=%s\n' \
        "$tag" "$ctx" "$(basename "$prompt")" "$ptok" "$pms" "$ptps" "$dtps" "$elapsed" "$rc"
}

run_scenes() {
    mode=$1
    drop_caches_for "Scenes:$mode"
    slog="$D/scenes_$mode.server.log"
    spec=""
    [ "$mode" = "dflash" ] && spec="-md $DF --spec-type draft-dflash --spec-draft-n-max 7"
    t_s0=$(date +%s.%N)
    "$SRV" -m "$G" -ngl 99 -c 8192 -b 4096 -ub 4096 -np 1 -ctxcp 0 --cache-ram 0 \
        --jinja --chat-template-file "$H/chat_template.jinja" --reasoning off \
        --host 127.0.0.1 --port 18121 --no-warmup --no-webui $spec > "$slog" 2>&1 &
    sp=$!
    i=0
    while [ "$i" -lt 300 ]; do
        if wget -q -O - http://127.0.0.1:18121/health 2>/dev/null | grep -q ok; then break; fi
        kill -0 "$sp" 2>/dev/null || break
        i=$((i + 1)); sleep 0.5
    done
    if [ "$i" -ge 300 ] || ! kill -0 "$sp" 2>/dev/null; then
        printf 'RESULT tag=scenes mode=%-7s rc=SERVER_FAIL\n' "$mode"
        kill -TERM "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
        return
    fi
    ready_s=$(awk -v a="$t_s0" -v b="$(date +%s.%N)" 'BEGIN { printf "%.2f", b-a }')
    echo "INFO scenes_${mode} ready_s=${ready_s}"
    for f in "$H"/scenes/*.json; do
        name=$(basename "$f" .json)
        rlog="$D/scene_${name}_$mode.json"
        wget -q -O "$rlog" --header='Content-Type: application/json' --post-file="$f" \
            http://127.0.0.1:18121/v1/chat/completions
        rc=$?
        jget() { grep -o "\"$1\":[0-9.eE+-]*" "$rlog" | head -1 | cut -d: -f2; }
        dtok=$(jget predicted_n); dms=$(jget predicted_ms); dtps=$(jget predicted_per_second)
        dn=$(jget draft_n); da=$(jget draft_n_accepted)
        dtok=${dtok:-NA}; dms=${dms:-NA}; dtps=${dtps:-NA}; dn=${dn:-0}; da=${da:-0}
        tokr=$(awk -v n="$dtok" -v a="$da" 'BEGIN { if (n ~ /^[0-9]+$/ && n > a) printf "%.4f", n/(n-a); else print "1" }')
        acc=$(awk -v a="$da" -v d="$dn" 'BEGIN { if (d > 0) printf "%.4f", a/d; else print "0" }')
        printf 'RESULT tag=scene_%-14s mode=%-7s output_tokens=%-4s decode_tok_s=%-9s draft_n=%-4s accepted=%-4s accept_rate=%-6s tok_per_round=%-7s rc=%s\n' \
            "$name" "$mode" "$dtok" "$dtps" "$dn" "$da" "$acc" "$tokr" "$rc"
    done
    kill -TERM "$sp" 2>/dev/null
    wait "$sp" 2>/dev/null
}

run_q36_mu() {
    suite=$1; np=$2
    drop_caches_for "Multi:$suite"
    slog="$D/mu_${suite}.server.log"
    "$SRV" -m "$G" -md "$DF" --spec-type draft-dflash --spec-draft-n-max 7 \
        -ngl 99 -c 262144 -kvu -b 4096 -ub 4096 -np "$np" -ctxcp 0 --cache-ram 0 --metrics \
        --jinja --chat-template-file "$H/chat_template.jinja" --reasoning off \
        --host 127.0.0.1 --port 18129 --no-warmup --no-webui > "$slog" 2>&1 &
    sp=$!
    python3 - "$suite" "$np" "$sp" <<'PYMU'
import concurrent.futures, json, os, sys, threading, time, urllib.request
suite, np_val, spid = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
base = "http://127.0.0.1:18129"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
t0 = time.time()
ready = False
while time.time() - t0 < 240:
    try:
        with opener.open(f"{base}/health", timeout=2) as r:
            if r.status == 200:
                ready = True; break
    except Exception:
        pass
    try:
        os.kill(spid, 0)
    except OSError:
        print(f"ERROR mu_{suite} server exited before health", flush=True); sys.exit(1)
    time.sleep(0.5)
if not ready:
    print(f"ERROR mu_{suite} health timeout", flush=True); sys.exit(1)
print(f"INFO mu_{suite} np={np_val} ready_s={time.time()-t0:.2f}", flush=True)

P_MAC = "Derive the Maclaurin series up to the x^7 term for e^x, sin(x), cos(x), and ln(1+x) step by step, then use them to evaluate lim_{x->0} (sin(x) - x + x^3/6) / x^5."
P_SVG = "Generate a complete, self-contained animated SVG of a pelican riding a bicycle, with spinning wheels, pedaling legs, flapping wings, and a moving background."
P_CN  = "请详细说明现代大语言模型推理中投机解码的基本原理、接受率对加速比的影响，以及边缘芯片上的优化方向。"
P_EN  = "Explain how modern out-of-order CPU pipelines handle branch mispredictions, reorder buffers, and speculative memory loads in clear technical prose."

if suite == "np4_dflash":
    waves = [("mu4_maclaurin", [P_MAC]*4, 1024), ("mu4_svg_pelican", [P_SVG]*4, 1024)]
else:
    waves = [("mu8_maclaurin", [P_MAC]*8, 1024), ("mu8_mixed", [P_MAC, P_MAC, P_SVG, P_SVG, P_EN, P_EN, P_CN, P_CN], 512)]

for tag, prompts, max_tok in waves:
    n = len(prompts)
    barrier = threading.Barrier(n)
    def one(p):
        payload = json.dumps({"model":"qwen36","messages":[{"role":"user","content":p}],"max_tokens":max_tok,"temperature":0.0,"cache_prompt":False}).encode()
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=payload, headers={"Content-Type":"application/json"})
        barrier.wait()
        with opener.open(req, timeout=600) as r:
            resp = json.loads(r.read().decode())
        tm = resp.get("timings", {})
        return int(tm.get("predicted_n", 0)), float(tm.get("predicted_ms", 0.0)), float(tm.get("predicted_per_second", 0.0))
    ts = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        rows = list(ex.map(one, prompts))
    wall = time.perf_counter() - ts
    tot = sum(r[0] for r in rows)
    max_s = max((r[1]/1000.0 for r in rows), default=0.0)
    agg_dec = tot / max_s if max_s > 0 else 0.0
    agg_wall = tot / wall if wall > 0 else 0.0
    avg_u = sum(r[2] for r in rows) / n
    print(f"RESULT mu={suite:<10s} tag={tag:<15s} conc={n} total_pred={tot:<5d} wave_wall_s={wall:<6.2f} agg_wall={agg_wall:<6.2f} agg_dec={agg_dec:<6.2f} avg_user={avg_u:<5.2f} rc=0", flush=True)
PYMU
    kill -TERM "$sp" 2>/dev/null || true
    wait "$sp" 2>/dev/null || true
}

echo "RUNNING" > "$LOGDIR/status"
t0=$(date +%s)
echo "=== Q36 R2 STRICT COLD BENCH START $(date '+%F %T') ==="
echo "BENCH_META package=$H"
echo "BENCH_META kernels_md5_md5=$(md5sum "$GGML_AXERA_KERNEL_DIR/kernels.md5" 2>/dev/null | awk '{print $1}')"
echo "BENCH_META completion_md5=$(md5sum "$BIN" 2>/dev/null | awk '{print $1}')"
echo "BENCH_META server_md5=$(md5sum "$SRV" 2>/dev/null | awk '{print $1}')"
echo "BENCH_META mtmd_md5=$(md5sum "$MTMD" 2>/dev/null | awk '{print $1}')"
echo "BENCH_META bin_commit=$(cat "$H/BIN_COMMIT" 2>/dev/null | tr -d '\n')"

run_case short5_c8192   8192   "$H/p_short.txt"
run_case chat50_c8192   8192   "$H/p_chat50.txt"
run_case p4k_c8192      8192   "$H/p4k.txt"
run_case short5_cmax    262144 "$H/p_short.txt"
run_case chat50_cmax    262144 "$H/p_chat50.txt"
run_case p4k_cmax       262144 "$H/p4k.txt"

run_scenes plain
run_scenes dflash

for vmode in default 640x480; do
    drop_caches_for "ViT:$vmode"
    if [ "$vmode" = "640x480" ]; then
        KDIR="$H/kernels_vit_640x480"; ITOK=320
    else
        KDIR="$H/kernels"; ITOK=768
    fi
    vlog="$D/vit_${vmode}.log"
    GGML_AXERA_KERNEL_DIR="$KDIR" "$MTMD" \
        -m "$G" --mmproj "$H/mmproj-qwen3.6-35b-a3b-bf16.gguf" \
        --image "$H/bus.jpg" --image-max-tokens "$ITOK" \
        -p "Describe this image briefly." -ngl 99 -c 8192 -b 4096 -ub 4096 -n 64 --temp 0 > "$vlog" 2>&1
    vrc=$?
    enc_ms=$(grep -a -oE 'encoded in [0-9.]+ ms' "$vlog" | tail -1 || true)
    echo "RESULT tag=vit_${vmode} img_tok=${ITOK} enc=\"${enc_ms:-NA}\" rc=${vrc}"
done

run_q36_mu np4_dflash 4 || true
run_q36_mu np8_dflash 8 || true

t1=$(date +%s)
echo "=== Q36 R2 STRICT COLD BENCH END $(date '+%F %T') ELAPSED=$((t1 - t0))s ==="
echo "=== POST PCIe & AXCL-SMI ==="
lspci -vv -s 01:00.0 | grep -iE 'LnkSta:|DevSta:|CESta:|LaneErrStat' || true
axcl-smi
echo "DONE RC=0" > "$LOGDIR/status"
