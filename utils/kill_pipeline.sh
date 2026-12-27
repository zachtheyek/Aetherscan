#!/usr/bin/env bash
# Stop one Aetherscan run owned by the invoking user, from a separate shell on
# the same machine. Use --pid for a live main, or --tag with the full round-data
# directory name to find a live run or orphan through its producer.pid. With no
# selector, stop a sole main or, when no main exists, a sole orphan producer.
# Source and container launches both expose the Python main and its workers.
#
# By default, send SIGTERM to the main (or orphan producer) for cleanup and
# wait up to 120 seconds before SIGKILL. --force skips the wait; --dry-run
# previews the target. SIGKILL can leave shared memory behind (KNOWN_ISSUES.md).

set -euo pipefail

# Full-cmdline match for the pipeline. Matches the direct Python invocation, its
# fork workers (same argv), and the container wrapper (whose argv is
# "... python -m aetherscan.main ..."). The `-m ` anchor keeps it from matching
# unrelated processes that merely have "aetherscan" in a path.
PATTERN='(^|[[:space:]])-m[[:space:]]+aetherscan\.main([[:space:]]|$)'

# Where RoundDataProducer.start() drops its per-tag producer.pid (config default:
# {data_path}/training/round_data — see config.py get_training_file_path).
ROUND_DATA_ROOT="${AETHERSCAN_DATA_PATH:-/datax/scratch/zachy/data/aetherscan}/training/round_data"

TIMEOUT=120
FORCE=0
DRYRUN=0
SELECT_PID=
TAG=

usage() {
    cat <<'EOF'
Stop one Aetherscan run owned by the invoking user from a separate shell on
the same machine. With no selector, stop a sole main or, if none, a sole
orphan producer.

Usage: ./utils/kill_pipeline.sh [--pid PID | --tag TAG] [options]
      --pid PID     select a live Aetherscan main (including inference)
      --tag TAG     select via the producer.pid in the full tag directory
  (default)         graceful: SIGTERM, then SIGKILL after the timeout
  -n, --dry-run     show what would be killed, send nothing
  -f, --force       skip graceful shutdown, SIGKILL immediately
  -t, --timeout N   seconds to wait for graceful shutdown (default 120)
  -r, --round-data-root DIR
                    where to look for producer pidfiles (default: AETHERSCAN_DATA_PATH-based)
  -h, --help        show this help
EOF
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
    --force | -f) FORCE=1 ;;
    --dry-run | -n) DRYRUN=1 ;;
    --pid | --tag)
        if [[ -n "$SELECT_PID" || -n "$TAG" ]]; then
            echo "Error: choose one selector, --pid or --tag." >&2
            exit 2
        fi
        if [[ "$1" == --pid ]]; then
            SELECT_PID="${2:-}"
            if [[ ! "$SELECT_PID" =~ ^[1-9][0-9]*$ ]]; then
                echo "Error: --pid needs a positive integer PID." >&2
                exit 2
            fi
        else
            TAG="${2:-}"
            if [[ -z "$TAG" || "$TAG" == */* || "$TAG" == . || "$TAG" == .. || "$TAG" == -* ]]; then
                echo "Error: --tag needs a full tag directory name." >&2
                exit 2
            fi
        fi
        shift
        ;;
    --timeout | -t)
        TIMEOUT="${2:-}"
        [[ "$TIMEOUT" =~ ^[0-9]+$ ]] || {
            echo "Error: --timeout needs an integer (seconds)." >&2
            exit 2
        }
        shift
        ;;
    --round-data-root | -r)
        ROUND_DATA_ROOT="${2:-}"
        [[ -n "$ROUND_DATA_ROOT" ]] || {
            echo "Error: --round-data-root needs a directory." >&2
            exit 2
        }
        shift
        ;;
    --help | -h) usage 0 ;;
    *)
        echo "Error: unknown argument '$1'." >&2
        usage 2 >&2
        ;;
    esac
    shift
done

USER_ID=$(id -u)

# Bash's kill -0 also succeeds for zombies. Treat them as exited: the parent
# still has to reap their status, but signals cannot affect them anymore.
validate_main() {
    local pid=$1 info uid stat ppid comm args parent_comm
    info=$(ps -o uid= -o stat= -o ppid= -o comm= -p "$pid" 2>/dev/null) || {
        echo "PID $pid does not exist."
        return 1
    }
    read -r uid stat ppid comm <<<"$info"
    if [[ "$stat" == Z* ]]; then
        echo "PID $pid has already exited."
        return 1
    fi
    if [[ "$uid" != "$USER_ID" ]]; then
        echo "PID $pid belongs to another user."
        return 1
    fi
    args=$(ps -ww -o args= -p "$pid" 2>/dev/null) || args=
    if [[ "${comm##*/}" != python* || ! "$args" =~ $PATTERN ]]; then
        echo "PID $pid is not a Python Aetherscan main (-m aetherscan.main)."
        return 1
    fi
    parent_comm=$(ps -o comm= -p "$ppid" 2>/dev/null) || parent_comm=
    if [[ "${parent_comm##*/}" == python* ]]; then
        echo "PID $pid has a Python parent and is a worker, not the main."
        return 1
    fi
}

find_main_pids() {
    local pids pid status=0
    pids=$(pgrep -u "$USER_ID" -f -- "$PATTERN") || status=$?
    if ((status > 1)); then
        echo "Could not list Aetherscan processes for UID $USER_ID." >&2
        return 1
    fi
    MAIN_PIDS=()
    for pid in $pids; do
        if validate_main "$pid" >/dev/null; then
            MAIN_PIDS+=("$pid")
        fi
    done
}

list_main_pids() {
    local pid started args save_tag load_tag
    local save_pattern='(^|[[:space:]])--save-tag[[:space:]]+([^[:space:]]+)'
    local load_pattern='(^|[[:space:]])--load-tag[[:space:]]+([^[:space:]]+)'
    for pid in "$@"; do
        started=$(ps -o lstart= -p "$pid" 2>/dev/null) || started='(exited)'
        args=$(ps -ww -o args= -p "$pid" 2>/dev/null) || args=
        save_tag=
        load_tag=
        if [[ "$args" =~ $save_pattern ]]; then save_tag=" --save-tag=${BASH_REMATCH[2]}"; fi
        if [[ "$args" =~ $load_pattern ]]; then load_tag=" --load-tag=${BASH_REMATCH[2]}"; fi
        printf '  PID %s | started %s%s%s | %.100s\n' "$pid" "$started" "$save_tag" "$load_tag" "$args"
    done
}

remove_stale_pidfile() {
    if ((DRYRUN)); then
        echo "[dry-run] would remove stale producer pidfile: $1" >&2
    else
        echo "Removing stale producer pidfile: $1" >&2
        rm -f -- "$1"
    fi
}

# Read and verify the existing producer identity marker before using its parent.
read_producer() {
    local pidfile=$1 info uid stat args
    [[ -f "$pidfile" ]] || return 1
    PRODUCER_PID=$(<"$pidfile") || return 1
    if [[ ! "$PRODUCER_PID" =~ ^[1-9][0-9]*$ ]] ||
        ! info=$(ps -o uid= -o stat= -o ppid= -p "$PRODUCER_PID" 2>/dev/null); then
        remove_stale_pidfile "$pidfile"
        return 1
    fi
    read -r uid stat PRODUCER_PARENT <<<"$info"
    [[ "$uid" == "$USER_ID" ]] || return 1
    if [[ "$stat" == Z* ]]; then
        remove_stale_pidfile "$pidfile"
        return 1
    fi
    args=$(ps -ww -o args= -p "$PRODUCER_PID" 2>/dev/null) || args=
    if [[ ! "$args" =~ python|spawn_main ]]; then
        remove_stale_pidfile "$pidfile"
        return 1
    fi
}

TARGET_PID=
ORPHAN_PIDFILE=
TARGET_NAME=Pipeline
if [[ -n "$SELECT_PID" ]]; then
    if ! error=$(validate_main "$SELECT_PID"); then
        echo "Error: $error" >&2
        exit 3
    fi
    TARGET_PID=$SELECT_PID
elif [[ -n "$TAG" ]]; then
    pidfile="$ROUND_DATA_ROOT/$TAG/producer.pid"
    if ! read_producer "$pidfile"; then
        echo "No live producer is recorded for tag '$TAG'. Use --pid for a run without a producer, such as inference." >&2
        find_main_pids
        echo "Live Aetherscan main processes for UID $USER_ID:" >&2
        list_main_pids ${MAIN_PIDS[@]+"${MAIN_PIDS[@]}"} >&2
        exit 3
    fi
    if validate_main "$PRODUCER_PARENT" >/dev/null; then
        TARGET_PID=$PRODUCER_PARENT
    else
        TARGET_PID=$PRODUCER_PID
        ORPHAN_PIDFILE=$pidfile
    fi
else
    find_main_pids
    if [[ -n "${MAIN_PIDS[1]:-}" ]]; then
        echo "Multiple Aetherscan main processes found. Choose with --pid or --tag." >&2
        list_main_pids "${MAIN_PIDS[@]}" >&2
        exit 3
    fi
    TARGET_PID=${MAIN_PIDS[0]:-}
    if [[ -z "$TARGET_PID" ]]; then
        orphans=()
        for pidfile in "$ROUND_DATA_ROOT"/*/producer.pid; do
            if read_producer "$pidfile" && ! validate_main "$PRODUCER_PARENT" >/dev/null; then
                orphans+=("  ${pidfile%/producer.pid} (PID $PRODUCER_PID)")
                TARGET_PID=$PRODUCER_PID
                ORPHAN_PIDFILE=$pidfile
            fi
        done
        if [[ -n "${orphans[1]:-}" ]]; then
            echo "Multiple orphaned producers found. Choose with --tag." >&2
            printf '%s\n' "${orphans[@]}" >&2
            exit 3
        fi
        if [[ -z "$TARGET_PID" ]]; then
            echo "Nothing to stop."
            exit 0
        fi
    fi
fi

# Descend only through processes owned by the invoking user.
descendants() {
    local children child status=0
    children=$(pgrep -u "$USER_ID" -P "$1" -- '.') || status=$?
    ((status <= 1)) || return 1
    for child in $children; do
        echo "$child"
        descendants "$child" || return 1
    done
}

# Save the start time with each PID so a reused PID does not join the target
# tree during the grace period. Check ownership again before sending signals.
process_start() {
    local info uid stat started
    info=$(ps -o uid= -o stat= -o lstart= -p "$1" 2>/dev/null) || return 1
    read -r uid stat started <<<"$info"
    [[ "$uid" == "$USER_ID" && "$stat" != Z* && -n "$started" ]] || return 1
    printf '%s\n' "$started"
}

still_running() {
    local started
    started=$(process_start "$1") && [[ "$started" == "${STARTED[$1]}" ]]
}

check_survivors() {
    local pid
    SURVIVORS=()
    for pid in "${!STARTED[@]}"; do
        if still_running "$pid"; then
            SURVIVORS+=("$pid")
        fi
    done
}

finish() {
    if [[ -n "$ORPHAN_PIDFILE" && -f "$ORPHAN_PIDFILE" && $(<"$ORPHAN_PIDFILE") == "$TARGET_PID" ]]; then
        rm -f -- "$ORPHAN_PIDFILE" || printf 'Could not remove %s.\n' "$ORPHAN_PIDFILE" >&2
    fi
    echo "$TARGET_NAME $1."
    exit 0
}

declare -A STARTED
if ! STARTED[$TARGET_PID]=$(process_start "$TARGET_PID"); then
    echo "Error: selected PID $TARGET_PID has exited or no longer belongs to this user." >&2
    exit 3
fi
if [[ -n "$ORPHAN_PIDFILE" ]]; then
    TARGET_NAME="Orphaned producer"
    echo "Orphaned producer: $TARGET_PID [$ORPHAN_PIDFILE]"
else
    echo "Main process: $TARGET_PID"
fi

# Snapshot before SIGTERM since children can be reparented when the root exits.
if ! children=$(descendants "$TARGET_PID"); then
    echo "Could not list descendants of PID $TARGET_PID. No signals sent." >&2
    exit 1
fi
WORKERS=()
for pid in $children; do
    if started=$(process_start "$pid"); then
        STARTED[$pid]=$started
        WORKERS+=("$pid")
    fi
done
echo "Worker PIDs: ${WORKERS[*]:-(none spawned yet)}"

if ((DRYRUN)); then
    echo "[dry-run] would terminate ${#STARTED[@]} process(es). No signals sent."
    exit 0
fi

if ((!FORCE)); then
    if still_running "$TARGET_PID"; then
        echo "Sending SIGTERM to PID $TARGET_PID for graceful cleanup."
        kill -TERM "$TARGET_PID" 2>/dev/null || true
    fi
    for ((waited = 0; waited < 10#$TIMEOUT; waited++)); do
        check_survivors
        [[ -n "${SURVIVORS[0]:-}" ]] || finish "stopped gracefully"
        sleep 1
    done
    check_survivors
    [[ -n "${SURVIVORS[0]:-}" ]] || finish "stopped gracefully"
    echo "Grace period (${TIMEOUT}s) elapsed. Escalating to SIGKILL."
fi

if [[ -z "$ORPHAN_PIDFILE" ]] && still_running "$TARGET_PID"; then
    # Main processes can respawn workers during the wait. Include those in the
    # force sweep and in the final check.
    if children=$(descendants "$TARGET_PID"); then
        for pid in $children; do
            if started=$(process_start "$pid") && [[ "${STARTED[$pid]:-}" != "$started" ]]; then
                STARTED[$pid]=$started
                WORKERS+=("$pid")
            fi
        done
    else
        echo "Could not refresh descendants of PID $TARGET_PID." >&2
        exit 1
    fi
fi

# Preserve signal order: workers first for a main, producer first for an orphan.
if [[ -n "$ORPHAN_PIDFILE" ]]; then
    ordered=("$TARGET_PID" ${WORKERS[@]+"${WORKERS[@]}"})
else
    ordered=(${WORKERS[@]+"${WORKERS[@]}"} "$TARGET_PID")
fi
killed=0
for pid in "${ordered[@]}"; do
    if still_running "$pid" && kill -KILL "$pid" 2>/dev/null; then
        killed=1
    fi
done

sleep 1
check_survivors
if [[ -n "${SURVIVORS[0]:-}" ]]; then
    printf '  Surviving PID %s\n' "${SURVIVORS[@]}" >&2
    echo "${#SURVIVORS[@]} process(es) survived." >&2
    exit 1
fi

if ((!killed)); then
    finish "stopped"
fi
if [[ -z "$ORPHAN_PIDFILE" ]]; then
    echo "SIGKILL skips ResourceManager cleanup. Check /dev/shm for stale psm_* segments."
fi
if ((FORCE)); then
    finish "killed by SIGKILL"
fi
finish "killed after the grace period"
