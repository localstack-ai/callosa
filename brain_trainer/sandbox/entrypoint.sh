#!/usr/bin/env bash
set -euo pipefail

# Generate Pi Agent models.json pointing to the user's OpenAI-compatible LLM endpoint
mkdir -p /root/.pi/agent
LLM_BASE="${LLM_BASE_URL:-http://host.docker.internal:8000/v1}"
LLM_MODEL_ID="${LLM_MODEL:-local}"
LLM_KEY="${LLM_API_KEY:-callosa}"

cat > /root/.pi/agent/models.json <<EOF
{
  "providers": {
    "local_llm": {
      "baseUrl": "${LLM_BASE}",
      "api": "openai-completions",
      "apiKey": "${LLM_KEY}",
      "models": [
        { "id": "${LLM_MODEL_ID}", "name": "${LLM_MODEL_ID}", "contextWindow": 65536, "maxTokens": 8192 }
      ]
    }
  }
}
EOF

echo "[SANDBOX] Configured Pi models.json -> ${LLM_BASE} (${LLM_MODEL_ID})"
echo "[SANDBOX] Websearch provider: ${WEBSEARCH_PROVIDER:-duckduckgo} (enabled=${ENABLE_WEBSEARCH:-true})"

if command -v pi >/dev/null 2>&1 && [[ -f /workspace/agent_task.txt ]]; then
  echo "[SANDBOX] Launching Pi agent with locira-brain-builder skill..."
  EXT_ARGS=()
  if [[ "${ENABLE_WEBSEARCH:-true}" == "true" ]]; then
    EXT_ARGS+=(--extension /opt/pi-ext/pi-websearch-ext.mjs)
  fi
  pi --provider local_llm --model "${LLM_MODEL_ID}" "${EXT_ARGS[@]}" -p "$(cat /workspace/agent_task.txt)" || {
    echo "[SANDBOX] Pi agent exited non-zero; falling back to status marker."
    exit 1
  }
else
  echo "[SANDBOX] Pi CLI or /workspace/agent_task.txt not found; running command passthrough."
  exec "$@"
fi
