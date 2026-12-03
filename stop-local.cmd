@echo off
cd /d "%~dp0"
rem Leave PostgreSQL, RabbitMQ and Qdrant running.
docker compose --env-file .env --env-file .env.middleware -f compose.middleware.yml -f compose.qdrant.yml -f compose.local.yml stop app mcp publisher worker
pause
