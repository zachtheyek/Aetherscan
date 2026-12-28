#!/usr/bin/env bash
set -euo pipefail

if [[ ! -f "$EXECUTION_FILE" || ! -r "$EXECUTION_FILE" ]] || ! refusals="$(jq -ce '
  select(type == "array") | map(select(.type == "result"))
  | last | .permission_denials | select(type == "array")
' -- "$EXECUTION_FILE" 2>/dev/null)" ||
  ! count="$(jq -er 'length' <<< "$refusals" 2>/dev/null)"; then
  printf '%s\n' '::warning::Refused actions unknown (execution file or result list unavailable).'
  exit 0
fi

if [[ "$count" == 0 ]]; then
  printf '%s\n' 'no refused actions' >> "$GITHUB_STEP_SUMMARY"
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
      elif .tool_name == "Bash" then (.tool_input.command | one_line | .[:200])
      else (.tool_input | keys | map(one_line) | join(", "))
      end
    ) catch "(details unavailable)")
  )
  | group_by(.)[] | "    \(.[0]) (\(length)x)"
' <<< "$refusals" 2>/dev/null)" || details='    Refusal details unavailable.'
printf '### Refused actions (%s)\n\n%s\n' "$count" "$details" >> "$GITHUB_STEP_SUMMARY"

append_footer() {
  local issues issue current footer_marker run_url
  if ! issues="$(gh issue list --state open --limit 200 --json number,body 2>/dev/null)"; then
    printf '%s\n' '::warning::Could not list open issues for the refused-actions footer.'
    return 0
  fi
  if ! issue="$(jq -er --arg marker "$ISSUE_MARKER" '
    if type != "array" then error("expected an issue list")
    else first(.[] | select((.body // "") | contains($marker)) | .number) // ""
    end
  ' <<< "$issues" 2>/dev/null)"; then
    printf '%s\n' '::warning::Could not parse the open issue list for the refused-actions footer.'
    return 0
  fi
  if [[ -z "$issue" ]]; then
    return 0
  fi
  if ! current="$(gh issue view "$issue" --json body,state 2>/dev/null)"; then
    printf '%s\n' '::warning::Could not read the issue for the refused-actions footer.'
    return 0
  fi

  footer_marker='<!-- aetherscan-refused-actions -->'
  if jq -e --arg marker "$ISSUE_MARKER" --arg footer "$footer_marker" '
    .state == "OPEN" and (.body | contains($marker) and (contains($footer) | not))
  ' <<< "$current" >/dev/null 2>&1; then
    run_url="${GITHUB_SERVER_URL}/${GITHUB_REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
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
