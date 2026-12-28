#!/usr/bin/env bash
set -euo pipefail

execution_file="${EXECUTION_FILE:-}"
issue_marker="${ISSUE_MARKER:-}"
summary_file="${GITHUB_STEP_SUMMARY:-/dev/null}"
if ! { : >> "$summary_file"; } 2>/dev/null; then
  summary_file=/dev/null
fi

unknown() {
  printf '%s\n' '::warning::Refused actions unknown. See the job summary.'
  {
    printf '### Refused actions: unknown\n\n%s\n' "$1"
    if [[ -n "${2:-}" ]]; then
      printf '\n    %s\n' "$2"
    fi
  } >> "$summary_file"
  exit 0
}

describe_structure() {
  jq -r '
    # Count recognized message types without echoing arbitrary type-field values.
    def message_type:
      if type != "object" then "non-object"
      elif (.type | type) != "string" then "missing/non-string type"
      elif (.type | IN("assistant", "user", "system", "result", "stream_event",
                       "tool_progress", "tool_use_summary", "rate_limit_event", "auth_status")) then .type
      else "other"
      end;
    "JSON type: " + type +
    (if type == "array" then
      "; entries: \(length)" +
      "; message types: [\(map(message_type) | group_by(.) | map("\(.[0])=\(length)") | join(", "))]" +
      "; result keys: [\([.[] | objects | select(.type == "result") | keys[]] | unique | join(", "))]"
    elif type == "object" then "; keys: [\(keys | join(", "))]"
    else ""
    end)
    | gsub("[[:cntrl:]\u2028\u2029]"; " ") | .[:500]
  ' <<< "$document" 2>/dev/null || printf '%s\n' 'JSON structure unavailable.'
}

if [[ -z "$execution_file" ]]; then
  unknown 'The assistant step gave no execution file path.'
fi
if [[ ! -f "$execution_file" || ! -r "$execution_file" ]]; then
  unknown 'The execution file does not exist or cannot be read.'
fi
if ! document="$(jq -cs '
  if length == 0 then empty elif length == 1 then .[0] else . end
' -- "$execution_file" 2>/dev/null)" || [[ -z "$document" ]]; then
  unknown 'The execution file is not valid JSON.'
fi
if ! jq -e 'type == "array"' <<< "$document" >/dev/null 2>&1; then
  unknown 'The execution file is not the expected list of messages.' "$(describe_structure)"
fi

if ! refusals="$(jq -ce '
  # Merge every result list. A string tool use ID identifies an action; otherwise use the whole entry.
  [.[] | objects | select(.type == "result") | .permission_denials | arrays]
  | select(length > 0) | add
  | unique_by(if ((objects // {}) | .tool_use_id | type) == "string"
              then [0, .tool_use_id] else [1, .] end)
' <<< "$document" 2>/dev/null)" || ! count="$(jq -er 'length' <<< "$refusals" 2>/dev/null)"; then
  unknown 'No result message carries a list of refused actions.' "$(describe_structure)"
fi

if [[ "$count" == 0 ]]; then
  printf '%s\n' 'no refused actions' >> "$summary_file"
  exit 0
fi

action='actions'
if [[ "$count" == 1 ]]; then
  action='action'
fi
printf '::warning::%s assistant %s refused by the allow-list. See the job summary.\n' "$count" "$action"
details="$(jq -r '
  def one_line: gsub("[[:cntrl:]\u2028\u2029]"; " ");
  map(
    (objects // {})
    | (try (.tool_name | one_line) catch "Unknown tool") + ": " +
    (try (
      if (.tool_input | type) != "object" then error("expected tool input object")
      elif .tool_name == "Bash" then
        (.tool_input.command | one_line | if length > 200 then .[:200] + " [truncated]" else . end)
      else (.tool_input | keys | map(one_line) | join(", "))
      end
    ) catch "(details unavailable)")
  )
  | group_by(.)[] | "    \(.[0]) (\(length)x)"
' <<< "$refusals" 2>/dev/null)" || details='    Refusal details unavailable.'
printf '### Refused actions (%s)\n\n%s\n' "$count" "$details" >> "$summary_file"

no_matching_issue() {
  printf '\n%s\n' "No open issue carries this week's marker, so no footer was added." >> "$summary_file"
}

append_footer() {
  local issues issue current footer_marker check decision matches run_url
  if [[ "$issue_marker" != *[![:space:]]* ]]; then
    printf '%s\n' '::warning::The weekly issue marker is blank. No refused-actions footer was added.'
    return 0
  fi
  if ! issues="$(gh issue list --state open --limit 200 --json number,body 2>/dev/null)"; then
    printf '%s\n' '::warning::Could not list open issues for the refused-actions footer.'
    return 0
  fi
  if ! issue="$(jq -er --arg marker "$issue_marker" '
    if type != "array" then error("expected an issue list")
    else first(.[] | select((.body // "") | contains($marker)) | .number) // ""
    end
  ' <<< "$issues" 2>/dev/null)"; then
    printf '%s\n' '::warning::Could not parse the open issue list for the refused-actions footer.'
    return 0
  fi
  if [[ -z "$issue" ]]; then
    no_matching_issue
    return 0
  fi
  if ! current="$(gh issue view "$issue" --json body,state 2>/dev/null)"; then
    printf '%s\n' '::warning::Could not read the issue for the refused-actions footer.'
    return 0
  fi

  footer_marker='<!-- aetherscan-refused-actions -->'
  if ! check="$(jq -er --arg marker "$issue_marker" --arg footer "$footer_marker" '
    if type != "object" or (.body | type) != "string" or (.state | type) != "string" then
      error("expected issue state and body")
    else
      (.state == "OPEN" and (.body | contains($marker))) as $matches
      | [(if $matches and (.body | contains($footer) | not) then "append" else "skip" end),
         $matches] | @tsv
    end
  ' <<< "$current" 2>/dev/null)"; then
    printf '%s\n' '::warning::Could not determine whether to append the refused-actions footer.'
    return 0
  fi
  read -r decision matches <<< "$check"
  if [[ "$matches" == false ]]; then
    no_matching_issue
  elif [[ "$decision" == append ]]; then
    run_url="${GITHUB_SERVER_URL:-}/${GITHUB_REPOSITORY:-}/actions/runs/${GITHUB_RUN_ID:-}"
    {
      jq -j '.body' <<< "$current"
      printf '\n\n**Refused actions:** The allow-list refused %s of the run’s actions. ' "$count"
      printf 'The report above may therefore be incomplete. [Workflow run](%s). %s\n' \
        "$run_url" "$footer_marker"
    } | gh issue edit "$issue" --body-file - >/dev/null 2>&1 ||
      printf '%s\n' '::warning::Could not append the refused-actions footer to the issue.'
  fi
}

append_footer

# Change this to exit 1 to fail on refusals after the diagnostic weekly run.
exit 0
