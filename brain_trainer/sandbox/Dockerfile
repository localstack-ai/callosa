FROM node:22-bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip curl ca-certificates git jq \
    && rm -rf /var/lib/apt/lists/*

# Install Pi coding agent CLI globally
RUN npm install -g @mariozechner/pi-coding-agent || true

WORKDIR /sandbox
COPY pi-websearch-ext.mjs /opt/pi-ext/pi-websearch-ext.mjs
COPY entrypoint.sh /opt/entrypoint.sh
RUN chmod +x /opt/entrypoint.sh

# Non-root workspace mount target
RUN mkdir -p /workspace /root/.pi/agent
ENV PI_OFFLINE_SKILL=/opt/skills/locira-brain-builder/SKILL.md

ENTRYPOINT ["/opt/entrypoint.sh"]
