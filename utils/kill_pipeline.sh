#!/usr/bin/env bash
# Stop one Aetherscan run owned by the invoking user, from a separate shell on
# the same machine. Use --pid for a live main, or --tag with the full round-data
# directory name to find a live run or orphan through its producer.pid. With no
# selector, stop a sole main or, when no main exists, a sole orphan producer.
# Source and container launches both expose the Python main and its workers.
# A fork worker and its parent both match the Python Aetherscan command line.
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
  -t, --timeout N   seconds to wait for graceful shutdown (0–86400, default 120)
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
        if [[ ! "${2:-}" =~ ^0*([0-9]{1,5})$ ]] || ((10#${BASH_REMATCH[1]} > 86400)); then
            echo "Error: --timeout needs an integer from 0 to 86400 seconds." >&2
            exit 2
        fi
        TIMEOUT=$((10#${BASH_REMATCH[1]}))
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

is_pipeline_python() {
    local info uid stat comm args
    [[ "$1" != 0 ]] || return 1
    info=$(ps -o uid= -o stat= -o comm= -p "$1" 2>&1) || {
        [[ -z "$info" ]] && return 1
        printf 'Could not inspect PID %s: %s\n' "$1" "$info" >&2
        return 2
    }
    read -r uid stat comm <<<"$info"
    [[ "$uid" == "$USER_ID" && "$stat" != Z* && "${comm##*/}" == python* ]] || return 1
    args=$(ps -ww -o args= -p "$1" 2>&1) || {
        [[ -z "$args" ]] && return 1
        printf 'Could not inspect PID %s: %s\n' "$1" "$args" >&2
        return 2
    }
    [[ "$args" =~ $PATTERN ]]
}

# Bash's kill -0 also succeeds for zombies. Treat them as exited: the parent
# still has to reap their status, but signals cannot affect them anymore.
validate_main() {
    local pid=$1 info uid stat ppid comm args parent_status=0
    if ((${#pid} > 10)) || ((pid > 2147483647)); then
        echo "PID $pid does not exist."
        return 1
    fi
    info=$(ps -o uid= -o stat= -o ppid= -o comm= -p "$pid" 2>&1) || {
        if [[ -n "$info" ]]; then
            printf 'Could not inspect PID %s: %s\n' "$pid" "$info" >&2
            return 2
        fi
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
    args=$(ps -ww -o args= -p "$pid" 2>&1) || {
        if [[ -n "$args" ]]; then
            printf 'Could not inspect PID %s: %s\n' "$pid" "$args" >&2
            return 2
        fi
        echo "PID $pid has already exited."
        return 1
    }
    if [[ "${comm##*/}" != python* || ! "$args" =~ $PATTERN ]]; then
        echo "PID $pid is not a Python Aetherscan main (-m aetherscan.main)."
        return 1
    fi
    is_pipeline_python "$ppid" || parent_status=$?
    if ((parent_status == 0)); then
        echo "PID $pid is a worker of Python Aetherscan PID $ppid."
        return 1
    fi
    ((parent_status == 1)) || return 2
}

find_main_pids() {
    local pids pid status=0 validation
    pids=$(pgrep -u "$USER_ID" -f -- "$PATTERN") || status=$?
    if ((status > 1)); then
        echo "Could not list Aetherscan processes for UID $USER_ID." >&2
        return 3
    fi
    MAIN_PIDS=()
    for pid in $pids; do
        validation=0
        validate_main "$pid" >/dev/null || validation=$?
        if ((validation == 0)); then
            MAIN_PIDS+=("$pid")
        elif ((validation == 2)); then
            return 3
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

producer_matches() {
    local pidfile=$1 info uid stat started mtime epoch args
    PRODUCER_PID=$(<"$pidfile") || return 1
    [[ "$PRODUCER_PID" =~ ^[1-9][0-9]{0,9}$ ]] && ((PRODUCER_PID <= 2147483647)) || return 1
    info=$(LC_ALL=C TZ=UTC0 ps -o uid= -o stat= -o ppid= -o lstart= -p "$PRODUCER_PID" 2>/dev/null) || return 1
    read -r uid stat PRODUCER_PARENT started <<<"$info"
    [[ "$uid" == "$USER_ID" && "$stat" != Z* && -n "$started" ]] || return 1

    # Compare numeric UTC timestamps on GNU and BSD userlands. A producer
    # was already running when its parent wrote the pidfile.
    if mtime=$(stat -c %Y -- "$pidfile" 2>/dev/null); then
        epoch=$(LC_ALL=C TZ=UTC0 date -d "$started" +%s 2>/dev/null) || return 1
    else
        mtime=$(stat -f %m "$pidfile" 2>/dev/null) || return 1
        epoch=$(LC_ALL=C TZ=UTC0 date -j -f '%a %b %e %T %Y' "$started" +%s 2>/dev/null) || return 1
    fi
    [[ "$mtime" =~ ^-?[0-9]+$ && "$epoch" =~ ^-?[0-9]+$ ]] && ((epoch <= mtime + 1)) || return 1

    # CPython's spawn command calls spawn_main(...) via -c and passes
    # --multiprocessing-fork. A generic Python interpreter is insufficient.
    local spawn_call='(^|[[:space:]])spawn_main\('
    local spawn_flag='(^|[[:space:]])--multiprocessing-fork([[:space:]]|$)'
    args=$(ps -ww -o args= -p "$PRODUCER_PID" 2>/dev/null) || return 1
    [[ "$args" =~ $spawn_call && "$args" =~ $spawn_flag ]]
}

read_producer() {
    [[ -f "$1" ]] || return 1
    if ! producer_matches "$1"; then
        echo "Stale or unverifiable producer pidfile: $1 (left in place)." >&2
        return 1
    fi
}

producer_is_orphan() {
    local parent_status=0
    is_pipeline_python "$PRODUCER_PARENT" || parent_status=$?
    ((parent_status != 2)) || exit 3
    ((parent_status == 1))
}

TARGET_PID=
ORPHAN_PIDFILE=
TARGET_NAME=Pipeline
if [[ -n "$SELECT_PID" ]]; then
    if ! error=$(validate_main "$SELECT_PID"); then
        [[ -z "$error" ]] || echo "Error: $error" >&2
        exit 3
    fi
    TARGET_PID=$SELECT_PID
elif [[ -n "$TAG" ]]; then
    pidfile="$ROUND_DATA_ROOT/$TAG/producer.pid"
    if ! read_producer "$pidfile"; then
        echo "No live producer is recorded for tag '$TAG'. Use --pid for a run without a producer, such as inference." >&2
        find_main_pids || exit 3
        echo "Live Aetherscan main processes for UID $USER_ID:" >&2
        list_main_pids ${MAIN_PIDS[@]+"${MAIN_PIDS[@]}"} >&2
        exit 3
    fi
    if producer_is_orphan; then
        TARGET_PID=$PRODUCER_PID
        ORPHAN_PIDFILE=$pidfile
    else
        TARGET_PID=$PRODUCER_PARENT
    fi
else
    find_main_pids || exit 3
    if [[ -n "${MAIN_PIDS[1]:-}" ]]; then
        echo "Multiple Aetherscan main processes found. Choose with --pid or --tag." >&2
        list_main_pids "${MAIN_PIDS[@]}" >&2
        exit 3
    fi
    TARGET_PID=${MAIN_PIDS[0]:-}
    if [[ -z "$TARGET_PID" ]]; then
        orphans=()
        for pidfile in "$ROUND_DATA_ROOT"/*/producer.pid; do
            if read_producer "$pidfile" && producer_is_orphan; then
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
    if ((signalled)) && [[ -n "$ORPHAN_PIDFILE" && -f "$ORPHAN_PIDFILE" && $(<"$ORPHAN_PIDFILE") == "$TARGET_PID" ]]; then
        rm -f -- "$ORPHAN_PIDFILE" || printf 'Could not remove %s.\n' "$ORPHAN_PIDFILE" >&2
    fi
    echo "$TARGET_NAME $1."
    exit 0
}

# Snapshot before SIGTERM and refresh while the root is alive. Once it exits,
# reparented children can only be checked by their recorded identities.
refresh_descendants() {
    local children pid started
    still_running "$TARGET_PID" || return 0
    if ! children=$(descendants "$TARGET_PID"); then
        if ((signalled)); then
            echo "Could not refresh descendants of PID $TARGET_PID after signals were sent." >&2
            exit 1
        fi
        echo "Could not list descendants of PID $TARGET_PID. No signals sent." >&2
        exit 3
    fi
    for pid in $children; do
        if started=$(process_start "$pid"); then
            if [[ ! ${STARTED[$pid]+tracked} ]]; then
                WORKERS+=("$pid")
            fi
            STARTED[$pid]=$started
        fi
    done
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

WORKERS=()
signalled=0
refresh_descendants
echo "Worker PIDs: ${WORKERS[*]:-(none spawned yet)}"

if ((DRYRUN)); then
    echo "[dry-run] would terminate ${#STARTED[@]} process(es). No signals sent."
    exit 0
fi

if ((!FORCE)); then
    if still_running "$TARGET_PID"; then
        echo "Sending SIGTERM to PID $TARGET_PID for graceful cleanup."
        if kill -TERM "$TARGET_PID" 2>/dev/null; then
            signalled=1
        fi
    fi
    for ((waited = 0; waited < TIMEOUT; waited++)); do
        refresh_descendants
        check_survivors
        [[ -n "${SURVIVORS[0]:-}" ]] || finish "stopped gracefully"
        sleep 1
    done
    refresh_descendants
    check_survivors
    [[ -n "${SURVIVORS[0]:-}" ]] || finish "stopped gracefully"
    echo "Grace period (${TIMEOUT}s) elapsed. Escalating to SIGKILL."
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
        signalled=1
    fi
done

sleep 1
check_survivors
if [[ -n "${SURVIVORS[0]:-}" ]]; then
    printf '  Surviving PID %s\n' "${SURVIVORS[@]}" >&2
    if ((!signalled)); then
        echo "Could not signal the selected processes. No signals sent." >&2
        exit 3
    fi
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
