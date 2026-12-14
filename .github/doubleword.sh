#!/usr/bin/env bash
set -euo pipefail
umask 077
export DOUBLEWORD_TOKEN_FILE="$RUNNER_TEMP/doubleword-token"
cleanup() {
  if [[ -n "${refresh_pid:-}" ]]; then kill "$refresh_pid" 2>/dev/null || true; fi
  rm -f "$DOUBLEWORD_TOKEN_FILE" "$DOUBLEWORD_TOKEN_FILE.tmp"
}
trap cleanup EXIT

exchange() {
  local jwt response token
  echo "Requesting GitHub OIDC token"
  jwt=$(curl -fsS --max-time 30 \
    -H "Authorization: Bearer $ACTIONS_ID_TOKEN_REQUEST_TOKEN" \
    "$ACTIONS_ID_TOKEN_REQUEST_URL&audience=https%3A%2F%2Fapi.doubleword.ai%2Fv1" |
    jq -er '.value | strings | select(length > 0)')
  echo "::add-mask::$jwt"
  echo "Exchanging token with Doubleword"
  response=$(curl -sS --fail-with-body --max-time 30 https://api.doubleword.ai/oauth/token \
    --data-urlencode 'grant_type=urn:ietf:params:oauth:grant-type:token-exchange' \
    --data-urlencode 'subject_token_type=urn:ietf:params:oauth:token-type:jwt' \
    --data-urlencode "subject_token=$jwt" \
    --data-urlencode 'organization_id=2b9e3eb7-c357-456d-9bae-7771b0c080be' \
    --data-urlencode 'scope=models:read batches files') || {
    jq -r '"Exchange failed: " + ([.error, .error_description] | map(select(type == "string")) | join(" ") | gsub("[A-Za-z0-9_.-]{60,}"; "[redacted]") | @json)' <<< "$response"
    return 1
  }
  token=$(jq -er '.access_token | strings | select(length > 0)' <<< "$response")
  echo "::add-mask::$token"
  printf '%s' "$token" > "$DOUBLEWORD_TOKEN_FILE.tmp"
  mv "$DOUBLEWORD_TOKEN_FILE.tmp" "$DOUBLEWORD_TOKEN_FILE"
  refresh_after=$(jq -er '(.expires_in // 300) * 0.75 | floor | select(. > 0)' <<< "$response")
}

exchange
echo "Checking model access"
curl -fsS --max-time 30 https://api.doubleword.ai/v1/models \
  -H "Authorization: Bearer $(cat "$DOUBLEWORD_TOKEN_FILE")" |
  jq -e --arg model "$DOUBLEWORD_MODEL" 'any(.data[]; .id == $model)' >/dev/null || {
    echo "Could not verify the selected model via /v1/models" >&2
    exit 1
  }
echo "Authenticated and verified model access"

if [[ "$SUBMIT_BATCH" == true ]]; then
  # The transport rereads the token before each request, including polls.
  (while sleep "$refresh_after"; do exchange; done) &
  refresh_pid=$!
  RUN_DOUBLEWORD=1 python -m pytest -q tests/test_doubleword.py
fi
