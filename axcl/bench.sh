#!/bin/bash
# Qwen3.8-27B (MXFP4) AXCL strict cold-start benchmark (aligned with official README / run.sh).
# Usage:
#   MODEL_DIR=/path/to/Qwen3.8-27B-AX8860-llama.cpp bash axcl/bench.sh
# Overrides: MODEL_DIR, BIN_DIR, AXCL_LIB_DIR, LOG_DIR, COLD_START (default 1).

[ -r /etc/profile.d/axhelix.sh ] && source /etc/profile.d/axhelix.sh
set -u

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
BIN_DIR=${BIN_DIR:-$REPO_DIR/build-axcl/bin}
AXCL_LIB_DIR=${AXCL_LIB_DIR:-/usr/local/axhelix/lib}

H=${MODEL_DIR:-${H:-}}
if [ -z "$H" ] || [ ! -d "$H" ]; then
    echo "ERROR: Set MODEL_DIR to your Qwen3.8-27B-AX8860-llama.cpp directory." >&2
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
G=${GGUF:-$H/qwen3.8-27b-mxfp4.gguf}
MD=${DFLASH_GGUF:-$H/Qwen3.8-27B-DFlash2-Q8_0.gguf}
MM=${MMPROJ:-$H/mmproj-qwen3.8-27b-bf16.gguf}

COLD_START=${COLD_START:-1}
LOGDIR=${LOG_DIR:-$PWD/axcl_bench_qwen38_$(date +%Y%m%d_%H%M%S)}
D="$LOGDIR/bench-logs"
mkdir -p "$D"
echo "RUNNING" > "$LOGDIR/status"
BUS_IMG="$H/bus.jpg"

drop_caches() {
    if [ "$COLD_START" != "0" ]; then
        sync
        if [ "$(id -u)" -eq 0 ]; then
            echo 3 > /proc/sys/vm/drop_caches
        else
            sudo -n sh -c "echo 3 > /proc/sys/vm/drop_caches" || sudo sh -c "echo 3 > /proc/sys/vm/drop_caches"
        fi
    fi
}


extract() {
  local line=$1 kind=$2
  case "$kind" in
    ms)  printf '%s\n' "$line" | sed -n 's/.*= *\([0-9][0-9.]*\) ms.*/\1/p' ;;
    tps) printf '%s\n' "$line" | sed -n 's/.*, *\([0-9][0-9.]*\) tokens per second.*/\1/p' ;;
    n)   printf '%s\n' "$line" | sed -n 's/.*ms \/ *\([0-9][0-9]*\) tokens.*/\1/p' ;;
  esac
}

killall -9 llama-server llama-completion llama-mtmd-cli 2>/dev/null || true
sleep 1

t_all_0=$(date +%s)
echo "=== BENCH START $(date '+%F %T') ==="

# Phase 1: Single-user baseline (llama-completion, DFLASH=0, per-item drop_caches)
run_base() {
  local tag=$1 ctx=$2 prompt=$3
  echo "base:$tag" > "$LOGDIR/current_phase"
  drop_caches
  local log="$D/$tag.log"
  local t0=$(date +%s)
  "$BIN" -m "$G" -ngl 99 -c "$ctx" -b 4096 -ub 4096 -f "$prompt" \
    -n 128 --temp 0 --seed 1234 -no-cnv --no-display-prompt > "$log" 2>&1
  local rc=$?
  local elapsed=$(( $(date +%s) - t0 ))
  local pline=$(grep -a 'prompt eval time' "$log" | tail -1)
  local eline=$(grep -a '       eval time' "$log" | tail -1)
  echo "RESULT tag=$tag c=$ctx prompt_tokens=$(extract "$pline" n) prompt_ms=$(extract "$pline" ms) prompt_tps=$(extract "$pline" tps) decode_tps=$(extract "$eline" tps) elapsed_s=$elapsed rc=$rc"
}

run_base short5_c8192  8192  "$H/p_short.txt"
run_base chat50_c8192  8192  "$H/p_chat50.txt"
run_base p4k_c8192     8192  "$H/p4k.txt"
run_base short5_c16384 16384 "$H/p_short.txt"
run_base p4k_c16384    16384 "$H/p4k.txt"

wait_health() {
  local port=$1 spid=$2
  for i in $(seq 1 360); do
    if ! kill -0 "$spid" 2>/dev/null; then return 1; fi
    if curl -sf "http://127.0.0.1:$port/health" | grep -q '"ok"'; then return 0; fi
    sleep 0.5
  done
  return 1
}

# Phase 2A: Single-user llama-server plain (8 scenes, cache_prompt=false)
echo "scenes:plain" > "$LOGDIR/current_phase"
drop_caches
t0=$(date +%s%3N)
"$SRV" -m "$G" -ngl 99 -c 8192 -b 4096 -ub 4096 -np 1 -ctxcp 0 --cache-ram 0 \
  --jinja --chat-template-file "$H/chat_template.jinja" --reasoning off \
  --host 127.0.0.1 --port 18121 --no-warmup --no-webui > "$D/scenes_plain.server.log" 2>&1 &
SPID=$!
if wait_health 18121 "$SPID"; then
  t1=$(date +%s%3N)
  echo "INFO phase=Scenes:plain ready_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f",(b-a)/1000.0}')"
  python3 - "$H" "$D" <<'PY'
import json, sys, glob, urllib.request
H, D = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(f"{H}/scenes/*.json")):
    name = f.split("/")[-1].replace(".json", "")
    p = json.load(open(f))
    p["cache_prompt"] = False
    req = urllib.request.Request("http://127.0.0.1:18121/v1/chat/completions", data=json.dumps(p).encode(), headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=180).read().decode())
    json.dump(resp, open(f"{D}/scene_{name}_plain.json", "w"), ensure_ascii=False)
    t = resp["timings"]
    print(f"RESULT tag=scene_{name} mode=plain out={t['predicted_n']} decode_tps={t['predicted_per_second']:.2f} rc=0")
PY
else
  echo "ERROR phase=Scenes:plain SERVER_FAIL"
fi
kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; sleep 1

# Phase 2B: Single-user llama-server dflash (LLAMA_SPEC_ADAPTIVE=0 per run.sh, 1 short warmup + 3x per scene, cache_prompt=false)
echo "scenes:dflash" > "$LOGDIR/current_phase"
drop_caches
t0=$(date +%s%3N)
LLAMA_SPEC_ADAPTIVE=0 LLAMA_DFLASH_MAX_CONC=8 "$SRV" \
  -m "$G" -md "$MD" --spec-type draft-dflash --spec-draft-n-max 7 \
  -ngl 99 -c 8192 -b 4096 -ub 4096 -np 1 -ctxcp 0 --cache-ram 0 \
  --jinja --chat-template-file "$H/chat_template.jinja" --reasoning off \
  --host 127.0.0.1 --port 18121 --no-warmup --no-webui > "$D/scenes_dflash.server.log" 2>&1 &
SPID=$!
if wait_health 18121 "$SPID"; then
  t1=$(date +%s%3N)
  echo "INFO phase=Scenes:dflash ready_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f",(b-a)/1000.0}')"
  # 1 unrelated short warmup to clear first-request setup overhead (SOP 8.2)
  curl -sf http://127.0.0.1:18121/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Hi"}],"temperature":0,"max_tokens":8,"cache_prompt":false}' > /dev/null
  python3 - "$H" "$D" <<'PY'
import json, sys, glob, urllib.request, statistics
H, D = sys.argv[1], sys.argv[2]
extra = [
    ("svg_pelican", {"messages":[{"role":"user","content":"Generate an SVG of a pelican riding a bicycle."}],"temperature":0,"presence_penalty":0,"seed":1234,"max_tokens":256}),
    ("maclaurin", {"messages":[{"role":"user","content":"Derive the Maclaurin series of sin(x), cos(x), and e^x step by step."}],"temperature":0,"presence_penalty":0,"seed":1234,"max_tokens":256}),
]
items = [(f.split("/")[-1].replace(".json", ""), json.load(open(f))) for f in sorted(glob.glob(f"{H}/scenes/*.json"))] + extra
for name, p in items:
    p["cache_prompt"] = False
    tps_l, acc_l, tokrd_l, msrd_l, texts = [], [], [], [], []
    best_resp = None
    for i in range(3):
        req = urllib.request.Request("http://127.0.0.1:18121/v1/chat/completions", data=json.dumps(p).encode(), headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req, timeout=180).read().decode())
        t = resp["timings"]
        pn, pms, ps = t["predicted_n"], t["predicted_ms"], t["predicted_per_second"]
        dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        rds = dn / 7.0 if dn else 0.0
        acc = (da / dn * 100.0) if dn else 0.0
        tokrd = (pn / rds) if rds else 0.0
        msrd = (pms / rds) if rds else 0.0
        if not tps_l or ps > max(tps_l):
            best_resp = resp
        tps_l.append(ps); acc_l.append(acc); tokrd_l.append(tokrd); msrd_l.append(msrd)
        texts.append(resp["choices"][0]["message"]["content"])
    json.dump(best_resp, open(f"{D}/scene_{name}_dflash_best.json", "w"), ensure_ascii=False)
    print(f"RESULT tag=scene_{name} mode=dflash best_tps={max(tps_l):.2f} med_tps={statistics.median(tps_l):.2f} min_tps={min(tps_l):.2f} mean_acc={statistics.mean(acc_l):.1f}% mean_tokrd={statistics.mean(tokrd_l):.2f} mean_msrd={statistics.mean(msrd_l):.2f} uniq={len(set(texts))}/3 rc=0")
PY
else
  echo "ERROR phase=Scenes:dflash SERVER_FAIL"
fi
kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; sleep 1

# Phase 3: Multi-modal ViT
echo "vit:default" > "$LOGDIR/current_phase"
drop_caches
if [ -f "$BUS_IMG" ]; then
  "$MTMD" -m "$G" --mmproj "$MM" -ngl 99 -c 8192 -b 4096 -ub 4096 \
    --image "$BUS_IMG" --image-max-tokens 768 -p "Describe this image in one sentence." -n 64 --temp 0 > "$D/vit_default.log" 2>&1
  vrc=$?
  venc=$(grep -a 'image slice encoded' "$D/vit_default.log" | tail -1)
  echo "RESULT tag=vit_default enc=[$venc] rc=$vrc"
else
  echo "INFO vit skipped (no bus.jpg)"
fi

# Phase 4: Multi-user concurrency (256K -kvu, DFlash2, LLAMA_SPEC_ADAPTIVE=0)
run_mu() {
  local np=$1
  echo "multi:np${np}" > "$LOGDIR/current_phase"
  drop_caches
  local t0=$(date +%s%3N)
  LLAMA_SPEC_ADAPTIVE=0 LLAMA_DFLASH_MAX_CONC=8 "$SRV" \
    -m "$G" -md "$MD" --spec-type draft-dflash --spec-draft-n-max 7 \
    -ngl 99 -c 262144 -kvu -b 4096 -ub 4096 -np "$np" -ctxcp 0 --cache-ram 0 \
    --jinja --chat-template-file "$H/chat_template.jinja" --reasoning off \
    --host 127.0.0.1 --port 18121 --no-warmup --no-webui > "$D/mu_np${np}_dflash.server.log" 2>&1 &
  local spid=$!
  if wait_health 18121 "$spid"; then
    local t1=$(date +%s%3N)
    echo "INFO phase=Multi:np${np}_dflash ready_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f",(b-a)/1000.0}')"
    python3 - "$H" "$np" <<'PY'
import json, sys, time, glob, urllib.request
from concurrent.futures import ThreadPoolExecutor

H, np_n = sys.argv[1], int(sys.argv[2])
scenes = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/scenes/*.json"))]
mac = {"messages":[{"role":"user","content":"Derive the Maclaurin series of sin(x), cos(x), and e^x step by step."}],"temperature":0,"presence_penalty":0,"seed":1234,"max_tokens":256}

def fire(p):
    p = dict(p); p["cache_prompt"] = False
    t0 = time.monotonic()
    req = urllib.request.Request("http://127.0.0.1:18121/v1/chat/completions", data=json.dumps(p).encode(), headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=300).read().decode())
    dt = time.monotonic() - t0
    t = resp["timings"]
    return t["predicted_n"], t["predicted_ms"] / 1000.0, t["predicted_per_second"], dt

for wave, payloads in [
    (f"mu{np_n}_maclaurin", [mac] * np_n),
    (f"mu{np_n}_mixed", [scenes[i % len(scenes)] for i in range(np_n)]),
]:
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=np_n) as ex:
        res = list(ex.map(fire, payloads))
    wall = time.monotonic() - t0
    tot_tok = sum(r[0] for r in res)
    max_dec = max(r[1] for r in res)
    agg_dec = tot_tok / max_dec if max_dec else 0.0
    agg_wall = tot_tok / wall if wall else 0.0
    avg_user = sum(r[2] for r in res) / len(res)
    print(f"RESULT tag={wave} np={np_n} tot_tok={tot_tok} agg_dec={agg_dec:.2f} agg_wall={agg_wall:.2f} avg_user={avg_user:.2f} rc=0")
PY
  else
    echo "ERROR phase=Multi:np${np}_dflash SERVER_FAIL"
  fi
  kill "$spid" 2>/dev/null || true; wait "$spid" 2>/dev/null || true; sleep 2
}

run_mu 4
run_mu 8

echo "done" > "$LOGDIR/current_phase"
t_all_1=$(date +%s)
echo "=== BENCH END $(date '+%F %T') RC=0 ELAPSED=$((t_all_1 - t_all_0))s ==="
echo "=== POST PCIe & AXCL-SMI (IDLE ONLY) ==="
lspci -vv -s 01:00.0 | grep -iE "LnkSta:|DevSta:|CESta:|LaneErrStat" || true
axcl-smi
echo "DONE RC=0" > "$LOGDIR/status"
