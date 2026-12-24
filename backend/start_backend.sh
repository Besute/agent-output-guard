#!/bin/sh
set -eu

# Remount the existing named volume at the new agent home, preserving state.
# Only adjust ownership on migration; never follow links out of the volume.
agent_home=/home/mai_hermes/.hermes
agent_owner=$(id -u mai_hermes):$(id -g mai_hermes)
if [ "$(stat -c '%u:%g' "$agent_home")" != "$agent_owner" ]; then
    chown -hRP "$agent_owner" "$agent_home"
fi
chmod 0700 "$agent_home"

# Earlier compose .env files used . or /app as the working directory.
case "${HERMES_CWD:-}" in
    ''|.|/app) export HERMES_CWD=/workspace ;;
esac

python -m app.init_databases
alembic upgrade head
# History locks and Telegram polling belong to a single Backend process.
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
