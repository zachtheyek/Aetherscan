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

# Match the interpreter's own -m invocation, including interpreter flag
# clusters such as -uB. A driver passing that invocation as data does not match.
PATTERN='^[^[:space:]]*python[0-9.]*([[:space:]]+-[A-Za-z]+)*[[:space:]]+-m[[:space:]]+aetherscan\.main([[:space:]]|$)'
INTEGER='^[0-9]+$'
PID_PATTERN='^[1-9][0-9]*$'
START_PATTERN='^[A-Za-z]{3}[[:space:]]+[A-Za-z]{3}[[:space:]]+[0-9]{1,2}[[:space:]]+[0-9]{2}:[0-9]{2}:[0-9]{2}[[:space:]]+[0-9]{4}$'

# A pidfile's PID is believed only if that process was already running when the pidfile
# was written. The two times can come from different clocks: the process start is this
# node's, the file's is whatever holds the round-data directory (a file server, perhaps).
# A minute survives ordinary skew, and a PID recycled within a minute by another spawn
# child of the same user is not a realistic event.
PIDFILE_CLOCK_SLACK=60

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
orphan producer (one whose parent is not a Python process).

Start the pipeline as python -m aetherscan.main ... to make it selectable.
Interpreter flags such as -uB are supported. Interpreter paths with spaces
and flags with separate arguments, such as -X faulthandler, are unsupported.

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

if ! USER_ID=$(id -u 2>/dev/null) || [[ ! "$USER_ID" =~ $INTEGER ]]; then
    echo "Could not determine the invoking user's UID." >&2
    exit 3
fi

# 1 means no process record was available; 2 means a malformed record.
inspect_process() {
    local info
    info=$(ps -o uid= -o stat= -o ppid= -o comm= -p "$1" 2>/dev/null) || return 1
    if [[ "$info" == *$'\n'* ]] ||
        ! read -r PROC_UID PROC_STATE PROC_PARENT PROC_COMM <<<"$info" ||
        [[ ! "$PROC_UID" =~ $INTEGER || ! "$PROC_PARENT" =~ $INTEGER || -z "$PROC_STATE" || -z "$PROC_COMM" ]]; then
        printf 'Could not inspect PID %s: malformed ps record.\n' "$1" >&2
        return 2
    fi
}

is_pipeline_python() {
    local args status=0
    [[ "$1" != 0 ]] || return 1
    inspect_process "$1" || status=$?
    ((status != 1)) || return 3
    ((status == 0)) || return 2
    [[ "$PROC_UID" == "$USER_ID" && "$PROC_STATE" != Z* && "${PROC_COMM##*/}" == python* ]] || return 1
    args=$(ps -ww -o args= -p "$1" 2>/dev/null) || return 3
    [[ "$args" =~ $PATTERN ]]
}

# Bash's kill -0 also succeeds for zombies. Treat them as exited: the parent
# still has to reap their status, but signals cannot affect them anymore.
validate_main() {
    local pid=$1 ppid args status=0
    if ((${#pid} > 10)) || ((pid > 2147483647)); then
        echo "PID $pid does not exist."
        return 1
    fi
    inspect_process "$pid" || status=$?
    if ((status)); then
        if ((status == 1)); then
            echo "PID $pid does not exist or could not be inspected."
        fi
        return "$status"
    fi
    if [[ "$PROC_STATE" == Z* ]]; then
        echo "PID $pid has already exited."
        return 1
    fi
    if [[ "$PROC_UID" != "$USER_ID" ]]; then
        echo "PID $pid belongs to another user."
        return 1
    fi
    ppid=$PROC_PARENT
    args=$(ps -ww -o args= -p "$pid" 2>/dev/null) || {
        echo "Could not inspect the command line of PID $pid."
        return 1
    }
    if [[ "${PROC_COMM##*/}" != python* || ! "$args" =~ $PATTERN ]]; then
        echo "PID $pid is not a Python Aetherscan main (-m aetherscan.main)."
        return 1
    fi
    status=0
    is_pipeline_python "$ppid" || status=$?
    if ((status == 0)); then
        echo "PID $pid is a worker of Python Aetherscan PID $ppid."
        return 1
    fi
    ((status != 1)) || return 0
    return "$status"
}

find_main_pids() {
    local pids pid status=0 validation
    MAIN_PIDS=()
    pids=$(pgrep -u "$USER_ID" -f -- "$PATTERN" 2>/dev/null) || status=$?
    if ((status > 1)); then
        echo "Could not list Aetherscan processes for UID $USER_ID." >&2
        return 3
    fi
    [[ -n "$pids" ]] || return 0
    while IFS= read -r pid; do
        if [[ ! "$pid" =~ $PID_PATTERN ]]; then
            echo "Could not list Aetherscan processes: malformed pgrep record." >&2
            return 3
        fi
        validation=0
        validate_main "$pid" >/dev/null || validation=$?
        if ((validation == 0)); then
            MAIN_PIDS+=("$pid")
        elif ((validation == 2)); then
            return 3
        elif ((validation == 3)); then
            echo "Could not inspect the parent of PID $pid. No signals sent." >&2
            return 3
        fi
    done <<<"$pids"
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
    if [[ "$info" == *$'\n'* ]] ||
        ! read -r uid stat PRODUCER_PARENT started <<<"$info" ||
        [[ ! "$uid" =~ $INTEGER || ! "$PRODUCER_PARENT" =~ $INTEGER || -z "$stat" || ! "$started" =~ $START_PATTERN ]]; then
        printf 'Could not inspect producer PID %s: malformed ps record.\n' "$PRODUCER_PID" >&2
        return 2
    fi
    [[ "$uid" == "$USER_ID" && "$stat" != Z* && -n "$started" ]] || return 1

    # Compare numeric UTC timestamps on GNU and BSD userlands. A producer
    # was already running when its parent wrote the pidfile.
    if mtime=$(stat -c %Y -- "$pidfile" 2>/dev/null); then
        epoch=$(LC_ALL=C TZ=UTC0 date -d "$started" +%s 2>/dev/null) || return 1
    else
        mtime=$(stat -f %m "$pidfile" 2>/dev/null) || return 1
        epoch=$(LC_ALL=C TZ=UTC0 date -j -f '%a %b %e %T %Y' "$started" +%s 2>/dev/null) || return 1
    fi
    [[ "$mtime" =~ ^-?[0-9]+$ && "$epoch" =~ ^-?[0-9]+$ ]] &&
        ((epoch <= mtime + PIDFILE_CLOCK_SLACK)) || return 1

    # CPython's spawn command calls spawn_main(...) via -c and passes
    # --multiprocessing-fork. A generic Python interpreter is insufficient.
    local spawn_call='(^|[[:space:]])spawn_main\('
    local spawn_flag='(^|[[:space:]])--multiprocessing-fork([[:space:]]|$)'
    args=$(ps -ww -o args= -p "$PRODUCER_PID" 2>/dev/null) || return 1
    [[ "$args" =~ $spawn_call && "$args" =~ $spawn_flag ]]
}

read_producer() {
    local status=0
    [[ -f "$1" ]] || return 1
    producer_matches "$1" || status=$?
    if ((status == 1)); then
        echo "Stale or unverifiable producer pidfile: $1 (left in place)." >&2
    fi
    return "$status"
}

# 0 selects the parent, 1 selects the orphan, and 2 leaves both alone.
# Malformed process records abort selection entirely.
#
# The parent is always looked at, PID 1 included: in a container the main can
# itself be PID 1, and its producer is then no orphan. An orphan has been handed
# to init or a subreaper, which is not a Python process. That is a test by name,
# and a miss means signalling a live run's producer, so the name is compared
# without regard to case (the macOS framework interpreter is "Python").
classify_producer_parent() {
    local status=0 name
    if [[ "$PRODUCER_PARENT" != 0 ]]; then
        inspect_process "$PRODUCER_PARENT" || status=$?
        ((status != 2)) || exit 3
        if ((status == 0)) && [[ "$PROC_STATE" != Z* ]]; then
            name=${PROC_COMM##*/}
            [[ "${name,,}" == python* ]] || return 1
            validate_main "$PRODUCER_PARENT" >/dev/null || status=$?
            ((status != 2)) || exit 3
            ((status != 0)) || return 0
            if ((status == 3)); then
                echo "Could not inspect the parent of PID $PRODUCER_PARENT, the Python parent of producer PID $PRODUCER_PID. Leaving both alone." >&2
            else
                echo "Producer PID $PRODUCER_PID has a Python parent (PID $PRODUCER_PARENT) that is not this run's main. Leaving both alone." >&2
            fi
            return 2
        fi
    fi
    echo "Could not inspect parent PID $PRODUCER_PARENT of producer PID $PRODUCER_PID. Leaving both alone." >&2
    return 2
}

TARGET_PID=
ORPHAN_PIDFILE=
TARGET_NAME=Pipeline
if [[ -n "$SELECT_PID" ]]; then
    validation=0
    error=$(validate_main "$SELECT_PID") || validation=$?
    if ((validation)); then
        [[ -z "$error" ]] || echo "Error: $error" >&2
        if ((validation == 3)); then
            echo "Could not inspect the parent of PID $SELECT_PID. No signals sent." >&2
        fi
        exit 3
    fi
    TARGET_PID=$SELECT_PID
elif [[ -n "$TAG" ]]; then
    pidfile="$ROUND_DATA_ROOT/$TAG/producer.pid"
    producer_status=0
    read_producer "$pidfile" || producer_status=$?
    if ((producer_status)); then
        ((producer_status != 2)) || exit 3
        echo "No live producer is recorded for tag '$TAG'. Use --pid for a run without a producer, such as inference." >&2
        find_main_pids || exit 3
        if [[ -n "${MAIN_PIDS[0]:-}" ]]; then
            echo "Live Aetherscan main processes for UID $USER_ID:" >&2
            list_main_pids "${MAIN_PIDS[@]}" >&2
        else
            echo "No live Aetherscan main process for UID $USER_ID." >&2
        fi
        exit 3
    fi
    parent_status=0
    classify_producer_parent || parent_status=$?
    case "$parent_status" in
        0) TARGET_PID=$PRODUCER_PARENT ;;
        1) TARGET_PID=$PRODUCER_PID; ORPHAN_PIDFILE=$pidfile ;;
        *) exit 3 ;;
    esac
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
            producer_status=0
            read_producer "$pidfile" || producer_status=$?
            ((producer_status != 2)) || exit 3
            ((producer_status == 0)) || continue
            parent_status=0
            classify_producer_parent || parent_status=$?
            if ((parent_status == 1)); then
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

snapshot_failure() {
    if ((signalled)); then
        echo "Could not refresh the process snapshot after signals were sent: $1." >&2
        exit 1
    fi
    echo "Could not read the process snapshot: $1. No signals sent." >&2
    exit 3
}

take_snapshot() {
    local table pid parent uid state started
    table=$(LC_ALL=C TZ=UTC0 ps -e -o pid= -o ppid= -o uid= -o stat= -o lstart= 2>/dev/null) ||
        snapshot_failure "ps failed"
    SNAPSHOT_PARENT=()
    SNAPSHOT_START=()
    while read -r pid parent uid state started; do
        if [[ ! "$pid" =~ $INTEGER || ! "$parent" =~ $INTEGER || ! "$uid" =~ $INTEGER ||
            ! "$state" =~ ^[A-Za-z?] ]]; then
            snapshot_failure "malformed ps record"
        fi
        # BSD ps can include the kernel process, which is never signalable.
        [[ "$pid" != 0 ]] || continue
        [[ "$started" =~ $START_PATTERN ]] || snapshot_failure "malformed start time for PID $pid"
        if [[ "$uid" == "$USER_ID" && "$state" != Z* ]]; then
            SNAPSHOT_PARENT[$pid]=$parent
            SNAPSHOT_START[$pid]=$started
        fi
    done <<<"$table"
}

still_running() {
    [[ "${SNAPSHOT_START[$1]:-}" == "${STARTED[$1]}" ]]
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

# Expand the live tree from the snapshot. Once the root exits, keep checking
# the recorded children, which may now have been reparented.
record_descendants() {
    local pid parent changed=1
    local -A reachable=()
    still_running "$TARGET_PID" || return 0
    reachable[$TARGET_PID]=1
    while ((changed)); do
        changed=0
        for pid in "${!SNAPSHOT_PARENT[@]}"; do
            parent=${SNAPSHOT_PARENT[$pid]}
            if [[ -n "${reachable[$parent]:-}" && -z "${reachable[$pid]:-}" ]]; then
                reachable[$pid]=1
                changed=1
                if [[ ! ${STARTED[$pid]+tracked} ]]; then
                    WORKERS+=("$pid")
                    STARTED[$pid]=${SNAPSHOT_START[$pid]}
                fi
            fi
        done
    done
}

declare -A STARTED SNAPSHOT_PARENT SNAPSHOT_START
WORKERS=()
signalled=0
take_snapshot
if [[ -z "${SNAPSHOT_START[$TARGET_PID]:-}" ]]; then
    echo "Error: selected PID $TARGET_PID has exited or no longer belongs to this user." >&2
    exit 3
fi
STARTED[$TARGET_PID]=${SNAPSHOT_START[$TARGET_PID]}
record_descendants
if [[ -n "$ORPHAN_PIDFILE" ]]; then
    TARGET_NAME="Orphaned producer"
    echo "Orphaned producer: $TARGET_PID [$ORPHAN_PIDFILE]"
else
    echo "Main process: $TARGET_PID"
fi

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
    # SECONDS counts whole wall-clock seconds, so the first one may be almost over: one more
    # makes the grace period at least TIMEOUT seconds, never shorter.
    deadline=$((SECONDS + TIMEOUT + (TIMEOUT > 0)))
    while :; do
        take_snapshot
        record_descendants
        check_survivors
        [[ -n "${SURVIVORS[0]:-}" ]] || finish "stopped gracefully"
        ((SECONDS < deadline)) || break
        sleep 1
    done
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
take_snapshot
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
