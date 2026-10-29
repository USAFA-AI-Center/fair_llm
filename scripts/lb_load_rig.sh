#!/usr/bin/env bash
# <NOT_REVIEWED>
# The live load test of LoadBalancerAdapter on this host's GPUs.
#
# The rig starts two Ollama servers of its own - 127.0.0.1:11460 on GPU2 and
# 127.0.0.1:11461 on GPU3, reading the models in /usr/share/ollama/.ollama/models
# (or LB_RIG_MODELS) - warms the model on each directly, and runs the reference
# load manager (scripts/lb_reference_manager.py, 127.0.0.1:18123) in front of
# them, one manager process per cell. Each cell is one `python -m
# fairlib.evaluation load run --cell LEVEL:ENTRY`. Once its checks pass,
# everything the rig started (the sleep 'up' holds it on included) is
# stopped on every exit, interrupt or termination; an invocation refused by
# its checks (a busy port, say) stops nothing. It never uses another Ollama
# server (ports 11434-11440 belong to other work) and never signals a process
# it did not start: its state lives in a directory only its user can enter,
# and a process is signalled only while its PID still names the process the
# rig recorded (the start time the kernel reports for it is unchanged).
#
# Usage: scripts/lb_load_rig.sh up | down | baseline | check | demo
#   up        start the rig and hold it until interrupted (for a look by hand)
#   down      stop whatever a rig of this user left running
#   baseline  3 repetitions of every normal cell, then the five fault cells;
#             writes docs/evaluation/load/LOAD_<date>.md and the baseline
#   check     one repetition of every normal cell against the baseline
#   demo      run demos/multi_agent/demo_multi_agent_load_balancer.py against the rig
#
# Normal cells: levels 1 16 30 60 120 x entries invoke ainvoke astream. At 30,
# 60 and 120 the manager's peak count of admitted requests in flight must equal
# the level. A cell that exits 1 (timing outside the margin) is run once more
# and fails if it exits 1 again; exit 3 (an invariant, or the peak) and exit 2
# fail at once. GPU tenancy: any process on GPU2 or GPU3 that is not one of the
# rig's two Ollama servers or their children discards the cell, which is run
# again; a cell discarded twice ends the rig with exit 4.
#
# Exit codes: 0 pass, 1 a timing outside the margin twice, 2 refused input,
# 3 an invariant breach, 4 the rig's own failure (busy port or GPU, a server
# that does not start, a cell discarded twice, a state directory it cannot
# trust or cannot place).
#
# Environment: LB_RIG_OUT (evidence directory, default outputs/load/<UTC stamp>),
# LB_RIG_MODEL (default llama3.1:8b), LB_RIG_BASELINE (default
# docs/evaluation/load/baseline_<host>.json), LB_RIG_OLLAMA (default
# /usr/local/bin/ollama), LB_RIG_MODELS (default /usr/share/ollama/.ollama/models).
# State (the PID files) is kept in $XDG_RUNTIME_DIR/fairlib-lb-rig, or
# $HOME/.cache/fairlib-lb-rig without it; with neither set the rig exits 4.
# The levels gated against a baseline are the ones load run gates by default
# (fairlib.evaluation.load.GATED_LEVELS).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
OLLAMA_BIN="${LB_RIG_OLLAMA:-/usr/local/bin/ollama}"
MODELS_DIR="${LB_RIG_MODELS:-/usr/share/ollama/.ollama/models}"
MODEL="${LB_RIG_MODEL:-llama3.1:8b}"
PORTS=(11460 11461)
GPU_INDEXES=(2 3)
MANAGER_PORT=18123
MANAGER_URL="http://127.0.0.1:$MANAGER_PORT"
HOST_NAME="$(hostname -s)"
DOCS="$ROOT/docs/evaluation/load"
BASELINE="${LB_RIG_BASELINE:-$DOCS/baseline_$HOST_NAME.json}"
OUT="${LB_RIG_OUT:-$ROOT/outputs/load/$(date -u +%Y%m%dT%H%M%SZ)}"
STATE_BASE="${XDG_RUNTIME_DIR:-${HOME:+$HOME/.cache}}"
STATE="${STATE_BASE:+$STATE_BASE/fairlib-lb-rig}"
LEVELS=(1 16 30 60 120)
ENTRIES=(invoke ainvoke astream)
PEAK_LEVELS=" 30 60 120 "
# The levels load run gates against a baseline by default, read from
# fairlib.evaluation.load once the checks pass; a cell of another level runs
# without one, since it has no timing to compare.
GATED_LEVELS=""
REPS=3

GPU_UUIDS=""
FINGERPRINT=()
CELL_CODE=0
CELL_FOREIGN=""
# The sleep 'up' holds the rig on, while it runs.
HOLD_PID=""

log() { printf '%s lb_load_rig: %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
die() { log "$1"; exit "${2:-4}"; }

# State: one directory only this user can enter, never a symlink.

state_dir() {
    [ -n "$STATE" ] || die "no state directory: set XDG_RUNTIME_DIR or HOME"
    [ ! -L "$STATE" ] || die "refusing the state directory $STATE: it is a symlink"
    if [ -e "$STATE" ]; then
        [ -d "$STATE" ] && [ -O "$STATE" ] || die "refusing the state directory $STATE: not a directory this user owns"
    fi
    install -d -m 700 "$STATE" || die "cannot create the state directory $STATE"
    [ -d "$STATE" ] && [ ! -L "$STATE" ] && [ -O "$STATE" ] ||
        die "refusing the state directory $STATE: not a directory this user owns"
    [ "$(stat -c %a "$STATE")" = 700 ] || die "refusing the state directory $STATE: its mode is not 700"
}

# The start time the kernel reports for a PID (field 22 of /proc/<pid>/stat),
# or nothing when no such process exists. Its name, in parentheses, may hold
# spaces, so the fields are read after the last ')'.
start_of() {
    local stat rest
    stat="$(cat "/proc/$1/stat" 2>/dev/null)" || return 0
    rest="${stat##*) }"
    # shellcheck disable=SC2086
    set -- $rest
    printf '%s' "${20:-}"
}

# Whether PID still names the process that started at START.
same_process() {
    [ -n "$2" ] && [ "$(start_of "$1")" = "$2" ]
}

# Record PID and its start time in a state file, never through a symlink.
record_pid() {
    local file="$1" pid="$2"
    rm -f "$file"
    printf '%s %s\n' "$pid" "$(start_of "$pid")" >"$file"
}

# A state file's PID and start time, when the file holds exactly those: a
# positive integer and a start time. Anything else reads as no process.
read_pid() {
    local file="$1" pid start extra
    [ -f "$file" ] && [ ! -L "$file" ] || return 1
    read -r pid start extra <"$file" || true
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] && [[ "$start" =~ ^[0-9]+$ ]] && [ -z "$extra" ] || return 1
    printf '%s %s' "$pid" "$start"
}

# Teardown.

# Every PID in the trees rooted at the given PIDs.
tree_pids() {
    [ "$#" -gt 0 ] || return 0
    ps -eo pid=,ppid= | awk -v roots="$*" '
        BEGIN { n = split(roots, r, " "); for (i = 1; i <= n; i++) keep[r[i]] = 1 }
        { pid[NR] = $1; parent[NR] = $2 }
        END {
            grown = 1
            while (grown) {
                grown = 0
                for (i = 1; i <= NR; i++)
                    if (!(pid[i] in keep) && (parent[i] in keep)) { keep[pid[i]] = 1; grown = 1 }
            }
            for (p in keep) print p
        }'
}

# Signal each PID of a "PID START" list that still names the same process.
signal_same() {
    local signal="$1" pid start
    shift
    while [ "$#" -ge 2 ]; do
        pid="$1" start="$2"
        shift 2
        if same_process "$pid" "$start"; then
            kill "-$signal" "$pid" 2>/dev/null || true
        fi
    done
}

# Stop the process tree whose root the state file records, then remove the
# file. The root is signalled only while its PID still names the recorded
# process, and the tree is taken from that root alone.
stop_tree() {
    local file="$1" record root start pid members=()
    [ -e "$file" ] || [ -L "$file" ] || return 0
    record="$(read_pid "$file")" || record=""
    rm -f "$file"
    [ -n "$record" ] || { log "ignoring $file: it does not hold a PID and start time"; return 0; }
    read -r root start <<<"$record"
    same_process "$root" "$start" || return 0
    for pid in $(tree_pids "$root"); do
        members+=("$pid" "$(start_of "$pid")")
    done
    signal_same TERM "${members[@]}"
    for _ in $(seq 1 100); do
        same_process "$root" "$start" || break
        sleep 0.2
    done
    signal_same KILL "${members[@]}"
}

down() {
    stop_tree "$STATE/cli.pid"
    stop_tree "$STATE/sampler.pid"
    stop_tree "$STATE/manager.pid"
    for port in "${PORTS[@]}"; do
        stop_tree "$STATE/ollama-$port.pid"
    done
    for port in "${PORTS[@]}" "$MANAGER_PORT"; do
        if ss -ltnH "sport = :$port" | grep -q .; then
            log "port $port is still listening after teardown"
        fi
    done
}

# The sleep 'up' holds the rig on is the rig's own child and still running
# (wait has not reaped it), so its PID names no other process.
stop_hold() {
    [ -z "$HOLD_PID" ] || kill "$HOLD_PID" 2>/dev/null || true
    HOLD_PID=""
}

# Called once the checks have passed: from here every exit stops what the
# rig started. Before it, a refused invocation leaves a running rig alone.
guard() {
    trap 'stop_hold; down' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
}

# Environment checks.

rig_pids() {
    local roots=() record root start
    for port in "${PORTS[@]}"; do
        record="$(read_pid "$STATE/ollama-$port.pid")" || continue
        read -r root start <<<"$record"
        same_process "$root" "$start" && roots+=("$root")
    done
    tree_pids "${roots[@]}"
}

# The PIDs on GPU2 or GPU3 that are not the rig's, one per line.
foreign_pids() {
    local rig
    rig=" $(rig_pids | tr '\n' ' ') "
    nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null |
        while IFS=', ' read -r pid uuid; do
            [[ " $GPU_UUIDS " == *" $uuid "* ]] || continue
            [[ "$rig" == *" $pid "* ]] || echo "$pid"
        done
}

preflight() {
    [ -x "$PY" ] || die "no venv python at $PY"
    [ -x "$OLLAMA_BIN" ] || die "no ollama binary at $OLLAMA_BIN"
    case "$(readlink -f "$OLLAMA_BIN")" in
        /bin/ollama | /usr/bin/ollama) die "refusing the system ollama binary; set LB_RIG_OLLAMA" ;;
    esac
    [ -d "$MODELS_DIR" ] || die "no models directory $MODELS_DIR"
    for port in "${PORTS[@]}" "$MANAGER_PORT"; do
        if ss -ltnH "sport = :$port" | grep -q .; then
            die "port $port is in use; run 'scripts/lb_load_rig.sh down' or free it"
        fi
    done
    GPU_UUIDS=""
    for index in "${GPU_INDEXES[@]}"; do
        GPU_UUIDS+="$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader) "
    done
    local busy
    busy="$(foreign_pids | tr '\n' ' ')"
    [ -z "${busy// /}" ] || die "GPU2/GPU3 are in use by PID(s) $busy"
}

# The Ollama servers and the manager.

wait_for() {
    local url="$1" seconds="$2"
    for _ in $(seq 1 $((seconds * 5))); do
        curl -sf -o /dev/null "$url" && return 0
        sleep 0.2
    done
    return 1
}

start_ollama() {
    local i
    mkdir -p "$OUT/logs"
    for i in 0 1; do
        local port="${PORTS[$i]}" uuid
        uuid="$(nvidia-smi -i "${GPU_INDEXES[$i]}" --query-gpu=uuid --format=csv,noheader)"
        env CUDA_VISIBLE_DEVICES="$uuid" OLLAMA_HOST="127.0.0.1:$port" \
            OLLAMA_MODELS="$MODELS_DIR" OLLAMA_NUM_PARALLEL=8 OLLAMA_CONTEXT_LENGTH=8192 \
            OLLAMA_KEEP_ALIVE=-1 OLLAMA_NOPRUNE=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_VULKAN=0 \
            "$OLLAMA_BIN" serve >"$OUT/logs/ollama-$port.log" 2>&1 &
        record_pid "$STATE/ollama-$port.pid" "$!"
    done
    for port in "${PORTS[@]}"; do
        wait_for "http://127.0.0.1:$port/api/version" 60 || die "ollama on $port did not start"
    done
    for port in "${PORTS[@]}"; do
        log "warming $MODEL on 127.0.0.1:$port"
        curl -sf -o /dev/null --max-time 600 "http://127.0.0.1:$port/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d "{\"model\": \"$MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"Reply with only the integer that follows 1\"}], \"max_tokens\": 4, \"temperature\": 0}" ||
            die "warming $MODEL on $port failed"
    done
    local busy
    busy="$(foreign_pids | tr '\n' ' ')"
    [ -z "${busy// /}" ] || die "GPU2/GPU3 hold foreign PID(s) $busy after warm-up"
    placement_check
    log "rig PIDs on GPU2/GPU3: $(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader | tr '\n' ';')"
}

# Each server's processes hold memory on its own GPU only, and on no other.
# (Ollama's Vulkan backend ignores CUDA_VISIBLE_DEVICES, so the rig turns it
# off; this check refuses the run if a server landed elsewhere anyway.)
placement_check() {
    local i port uuid tree pid on
    for i in 0 1; do
        port="${PORTS[$i]}"
        uuid="$(nvidia-smi -i "${GPU_INDEXES[$i]}" --query-gpu=uuid --format=csv,noheader)"
        local record root start
        record="$(read_pid "$STATE/ollama-$port.pid")" || die "the Ollama server on $port has no PID record"
        read -r root start <<<"$record"
        tree=" $(tree_pids "$root" | tr '\n' ' ') "
        on=0
        while IFS=', ' read -r pid gpu; do
            [[ "$tree" == *" $pid "* ]] || continue
            [ "$gpu" = "$uuid" ] || die "the Ollama server on $port runs on $gpu, not GPU${GPU_INDEXES[$i]} ($uuid)"
            on=1
        done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader)
        [ "$on" -eq 1 ] || die "the Ollama server on $port holds no memory on GPU${GPU_INDEXES[$i]}"
    done
}

start_manager() {
    "$PY" "$ROOT/scripts/lb_reference_manager.py" --port "$MANAGER_PORT" --model "$MODEL" \
        --backend "http://127.0.0.1:${PORTS[0]}" --backend "http://127.0.0.1:${PORTS[1]}" "$@" \
        >>"$OUT/logs/manager.log" 2>&1 &
    record_pid "$STATE/manager.pid" "$!"
    wait_for "$MANAGER_URL/health" 30 || die "the reference manager did not start"
}

stop_manager() { stop_tree "$STATE/manager.pid"; }

start_sampler() {
    rm -f "$STATE/foreign.log"
    : >"$STATE/foreign.log"
    (
        while true; do
            foreign_pids >>"$STATE/foreign.log"
            sleep 2
        done
    ) &
    record_pid "$STATE/sampler.pid" "$!"
}

fingerprint() {
    local version digest gpu
    version="$(curl -sf "http://127.0.0.1:${PORTS[0]}/api/version" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["version"])')"
    digest="$(curl -sf "http://127.0.0.1:${PORTS[0]}/api/tags" | "$PY" -c 'import json,sys; m=[x for x in json.load(sys.stdin)["models"] if x["name"]==sys.argv[1]]; print(m[0]["digest"][:16] if m else "unknown")' "$MODEL")"
    gpu="$(nvidia-smi -i "${GPU_INDEXES[0]}" --query-gpu=name --format=csv,noheader | tr ' ' '_')"
    FINGERPRINT=(
        --fingerprint "gpu=2x$gpu" --fingerprint "ollama=$version"
        --fingerprint "model_digest=$digest" --fingerprint "num_parallel=8"
        --fingerprint "context_length=8192" --fingerprint "manager=reference"
    )
}

write_routes() {
    cat >"$OUT/routes.yml" <<EOF
api_keys: {}
default_model: lb
models:
  lb:
    provider: load_balancer
    model_name: $MODEL
    kwargs: {manager_ip: 127.0.0.1, port: $MANAGER_PORT, timeout: 120, preload_model: false, verbose: false}
EOF
}

# Cells.

# One run of one cell into DIR: CELL_CODE is load run's exit code, and
# CELL_FOREIGN names the foreign PIDs seen on GPU2/GPU3 while it ran (the
# run's files are then discarded). Arguments: level entry dir baseline
# settings [manager flags...]; baseline and settings may be empty.
run_one() {
    local level="$1" entry="$2" dir="$3" baseline="$4" settings="$5"
    shift 5
    local tmp="$OUT/.cell" extra=()
    rm -rf "$tmp"
    # A cell is compared to the baseline at its own level, when that level
    # is gated; load run refuses a baseline that measures no gated level.
    if [ -n "$baseline" ] && [[ "$GATED_LEVELS" == *" $level "* ]]; then
        extra+=(--baseline "$baseline" --gated-levels "$level")
    fi
    start_manager "$@"
    start_sampler
    local env_args=(-u FAIR_LLM_SETTINGS)
    [ -z "$settings" ] || env_args=(FAIR_LLM_SETTINGS="$settings")
    # In the background, so a signal reaches the rig's trap at once.
    env "${env_args[@]}" "$PY" -m fairlib.evaluation load run \
        --routes-file "$OUT/routes.yml" --route lb --cell "$level:$entry" --reps 1 \
        --out "$tmp" "${extra[@]}" "${FINGERPRINT[@]}" >>"$OUT/logs/load.log" 2>&1 &
    record_pid "$STATE/cli.pid" "$!"
    set +e
    wait "$!"
    CELL_CODE=$?
    set -e
    rm -f "$STATE/cli.pid"
    mkdir -p "$tmp"
    curl -sf "$MANAGER_URL/stats" >"$tmp/stats.json" || echo '{}' >"$tmp/stats.json"
    stop_tree "$STATE/sampler.pid"
    stop_manager
    foreign_pids >>"$STATE/foreign.log"
    CELL_FOREIGN="$(sort -u "$STATE/foreign.log" | tr '\n' ' ')"
    if [ -n "${CELL_FOREIGN// /}" ]; then
        log "cell $level:$entry discarded: foreign PID(s) $CELL_FOREIGN on GPU2/GPU3"
        rm -rf "$tmp"
        return 0
    fi
    mkdir -p "$dir/cells" "$dir/stats"
    local k=1
    while [ -e "$dir/cells/$level-$entry-rep$k.json" ]; do k=$((k + 1)); done
    if [ -f "$tmp/cells/$level-$entry-rep1.json" ]; then
        mv "$tmp/cells/$level-$entry-rep1.json" "$dir/cells/$level-$entry-rep$k.json"
        mv "$tmp/cells/$level-$entry-rep1.jsonl" "$dir/cells/$level-$entry-rep$k.jsonl"
    fi
    mv "$tmp/stats.json" "$dir/stats/$level-$entry-rep$k.json"
    rm -rf "$tmp"
    log "cell $level:$entry rep$k exit $CELL_CODE"
}

# The manager's peak admitted in flight for the newest repetition of a cell.
peak_of() {
    local level="$1" entry="$2" dir="$3" k=1
    while [ -e "$dir/stats/$level-$entry-rep$((k + 1)).json" ]; do k=$((k + 1)); done
    "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("peak_in_flight", -1))' \
        "$dir/stats/$level-$entry-rep$k.json"
}

# A normal cell under the rig's rules; returns 0, or the code the rig ends with.
normal_cell() {
    local level="$1" entry="$2" dir="$3" baseline="$4" discards=0 reran=0
    while true; do
        run_one "$level" "$entry" "$dir" "$baseline" ""
        if [ -n "${CELL_FOREIGN// /}" ]; then
            discards=$((discards + 1))
            [ "$discards" -lt 2 ] || die "cell $level:$entry discarded twice for foreign GPU tenants" 4
            continue
        fi
        if [ "$CELL_CODE" -eq 0 ] && [[ "$PEAK_LEVELS" == *" $level "* ]]; then
            local peak
            peak="$(peak_of "$level" "$entry" "$dir")"
            if [ "$peak" != "$level" ]; then
                log "cell $level:$entry: the manager's peak admitted in flight is $peak, not $level"
                return 3
            fi
        fi
        case "$CELL_CODE" in
            0) return 0 ;;
            1)
                [ "$reran" -eq 0 ] || return 1
                reran=1
                log "cell $level:$entry outside the margin; running it once more"
                ;;
            *) return "$CELL_CODE" ;;
        esac
    done
}

# A fault cell: its invariants hold and its outcome kinds are exactly as expected.
# Arguments: name level entry required allowed settings [manager flags...].
fault_cell() {
    local name="$1" level="$2" entry="$3" required="$4" allowed="$5" settings="$6"
    shift 6
    local dir="$OUT/faults/$name" discards=0
    while true; do
        run_one "$level" "$entry" "$dir" "" "$settings" "$@"
        if [ -n "${CELL_FOREIGN// /}" ]; then
            discards=$((discards + 1))
            [ "$discards" -lt 2 ] || die "fault cell $name discarded twice for foreign GPU tenants" 4
            continue
        fi
        break
    done
    [ "$CELL_CODE" -eq 0 ] || { log "fault cell $name: load run exit $CELL_CODE"; return 3; }
    "$PY" - "$dir/cells/$level-$entry-rep1.json" "$required" "$allowed" "$name" <<'PY' || return 3
import json
import sys

cell = json.load(open(sys.argv[1]))
required, allowed, name = set(sys.argv[2].split(",")), set(sys.argv[3].split(",")), sys.argv[4]
kinds = set(cell["outcomes"])
problems = []
if not required <= kinds:
    problems.append(f"missing {sorted(required - kinds)}")
if not kinds <= allowed:
    problems.append(f"unexpected {sorted(kinds - allowed)}")
problems += cell["invariant_breaches"]
sys.stderr.write(f"fault cell {name}: outcomes {cell['outcomes']}\n")
if problems:
    sys.stderr.write(f"fault cell {name} failed: {problems}\n")
    sys.exit(1)
PY
}

breaker_settings() {
    local file="$OUT/breaker_settings.yml"
    "$PY" - "$ROOT/fairlib/config/settings.yml" "$file" <<'PY'
import sys

import yaml

settings = yaml.safe_load(open(sys.argv[1]))
settings["breaker"]["enabled"] = True
settings["breaker"]["failure_threshold"] = 5
yaml.safe_dump(settings, open(sys.argv[2], "w"), sort_keys=False)
PY
    echo "$file"
}

# The load balancer section the rig appends to the report: the manager's spread
# and peak per normal cell, and the fault cells.
lb_section() {
    "$PY" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
lines = ["", "## Load balancer and reference manager", ""]
lines += [
    "Measured: fairlib's LoadBalancerAdapter plus the reference manager",
    "(scripts/lb_reference_manager.py: least in flight, no failover), not the lab",
    "service. Peak is the manager's peak count of admitted requests in flight;",
    "spread is the share of requests each backend served.",
    "",
    "| cell | rep | peak admitted | backend-0 requests | backend-1 requests | spread |",
    "|---|---|---|---|---|---|",
]
for path in sorted((out / "normal" / "stats").glob("*.json"), key=lambda p: (int(p.name.split("-")[0]), p.name)):
    stats = json.loads(path.read_text())
    level, entry, rep = path.stem.split("-")
    per = stats.get("per_backend", {})
    counts = [per.get(f"backend-{i}", {}).get("requests", 0) for i in range(2)]
    total = sum(counts) or 1
    lines.append(
        f"| {level} {entry} | {rep} | {stats.get('peak_in_flight')} | {counts[0]} | {counts[1]} "
        f"| {counts[0] / total:.0%} / {counts[1] / total:.0%} |"
    )
lines += [
    "",
    "### Fault cells",
    "",
    "| cell | level | entry | outcomes | failure share | p95 s | manager admitted / refused / dropped | backend requests / failed |",
    "|---|---|---|---|---|---|---|---|",
]
for cell_dir in sorted((out / "faults").glob("*")):
    for path in sorted((cell_dir / "cells").glob("*.json")):
        cell = json.loads(path.read_text())
        stats = json.loads((cell_dir / "stats" / path.name).read_text())
        failures = cell["calls"] - cell["outcomes"].get("reply", 0)
        per = stats.get("per_backend", {})
        backends = ", ".join(
            f"{name} {b.get('requests')}/{b.get('failed')}" for name, b in sorted(per.items())
        )
        p95 = cell["latency_p95_s"]
        lines.append(
            f"| {cell_dir.name} | {cell['level']} | {cell['entry']} "
            f"| {', '.join(f'{k} {v}' for k, v in sorted(cell['outcomes'].items()))} "
            f"| {failures / max(1, cell['calls']):.0%} | {'-' if p95 is None else f'{p95:.3f}'} "
            f"| {stats.get('admitted')} / {stats.get('refused')} / {stats.get('dropped')} | {backends} |"
        )
sys.stdout.write("\n".join(lines) + "\n")
PY
}

# Entries.

rig_up() {
    preflight
    guard
    GATED_LEVELS=" $("$PY" -c 'from fairlib.evaluation import load; print(*load.GATED_LEVELS)') " ||
        die "cannot read the gated levels from fairlib.evaluation.load"
    log "levels gated against a baseline:$GATED_LEVELS"
    mkdir -p "$OUT/logs"
    start_ollama
    fingerprint
    write_routes
    log "evidence in $OUT"
}

cmd_up() {
    rig_up
    start_manager
    log "rig up: manager $MANAGER_URL, Ollama on ${PORTS[*]}; interrupt to stop"
    while true; do
        # A background sleep, so a signal reaches the trap at once; the
        # trap stops it.
        sleep 3600 &
        HOLD_PID="$!"
        wait "$HOLD_PID" || true
        HOLD_PID=""
    done
}

cmd_baseline() {
    rig_up
    local code=0 rep level entry
    for rep in $(seq 1 "$REPS"); do
        for level in "${LEVELS[@]}"; do
            for entry in "${ENTRIES[@]}"; do
                log "baseline rep $rep cell $level:$entry"
                normal_cell "$level" "$entry" "$OUT/normal" "" || { code=$?; die "baseline cell $level:$entry failed" "$code"; }
            done
        done
    done
    local settings
    settings="$(breaker_settings)"
    fault_cell slow 30 ainvoke reply reply "" --slow-backend 1 --slow-seconds 2 || die "fault cell slow failed" 3
    fault_cell down-backend 30 ainvoke server_error reply,server_error "" --down-backend 1 || die "fault cell down-backend failed" 3
    fault_cell chat-down 30 ainvoke connection connection "" --chat-down || die "fault cell chat-down failed" 3
    fault_cell chat-down-breaker 30 ainvoke connection,circuit_open connection,circuit_open "$settings" --chat-down || die "fault cell chat-down-breaker failed" 3
    fault_cell admission-16 60 ainvoke reply reply,server_error "" --admit 16 || die "fault cell admission-16 failed" 3
    mkdir -p "$DOCS"
    local report
    report="$DOCS/LOAD_$(date -u +%Y-%m-%d).md"
    "$PY" -m fairlib.evaluation load merge "$OUT/normal" --report "$report" \
        --write-baseline "$BASELINE" || die "load merge failed" 3
    lb_section >>"$report"
    log "wrote $report and $BASELINE"
    return "$code"
}

cmd_check() {
    [ -f "$BASELINE" ] || die "no baseline at $BASELINE; run 'make load-baseline' first" 2
    rig_up
    local level entry code
    for level in "${LEVELS[@]}"; do
        for entry in "${ENTRIES[@]}"; do
            log "check cell $level:$entry"
            code=0
            normal_cell "$level" "$entry" "$OUT/check" "$BASELINE" || code=$?
            [ "$code" -eq 0 ] || die "check cell $level:$entry failed with exit $code" "$code"
        done
    done
    "$PY" -m fairlib.evaluation load compare "$OUT/check" --baseline "$BASELINE"
}

cmd_demo() {
    rig_up
    start_manager
    local code
    set +e
    (
        cd "$ROOT"
        env -u FAIR_LLM_SETTINGS FAIR_LLM_LB_HOST=127.0.0.1 FAIR_LLM_LB_PORT="$MANAGER_PORT" \
            FAIR_LLM_LB_MODEL="$MODEL" "$PY" demos/multi_agent/demo_multi_agent_load_balancer.py
    ) 2>&1 | tee "$OUT/demo.log"
    code="${PIPESTATUS[0]}"
    set -e
    log "demo exit $code; log in $OUT/demo.log"
    return "$code"
}

case "${1:-}" in
    up | down | baseline | check | demo) state_dir ;;
esac

case "${1:-}" in
    up) cmd_up ;;
    down) down ;;
    baseline) cmd_baseline ;;
    check) cmd_check ;;
    demo) cmd_demo ;;
    *)
        sed -n '2,47p' "$0" >&2
        exit 2
        ;;
esac
