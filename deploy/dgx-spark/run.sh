#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Qwen4 GB10 contributors
# run.sh start|stop|logs [IMAGE] : run the server container "qwen4" on this DGX Spark.
# env: MODELS (host directory holding the model artifact named in the config, mounted read-only at /models),
#      CONFIG (optional host path of an edited qwen4-spark.toml; default: the copy inside the image),
#      START_TIMEOUT (seconds to wait for /health, default 600).
set -euo pipefail
IMG=${2:-${IMAGE:-qwen4-spark:latest}}
fail() { echo "$1" >&2; docker logs --tail 40 qwen4 2>&1 || true
         docker rm -f qwen4 >/dev/null 2>&1 || true; exit 1; }
case ${1:-start} in
  start)
    : "${MODELS:?set MODELS to the directory holding the model artifact named in the config}"
    extra=(); [[ -n ${CONFIG:-} ]] && extra=(-v "$CONFIG:/etc/qwen4/qwen4-spark.toml:ro")
    docker run -d --name qwen4 --restart unless-stopped --gpus all --network host --ipc host \
      --ulimit memlock=-1 -v "$MODELS:/models:ro" "${extra[@]}" "$IMG" >/dev/null
    echo "started qwen4 ($IMG); waiting for /health"
    t0=$SECONDS
    while (( SECONDS - t0 < ${START_TIMEOUT:-600} )); do
      # Any restart before the first healthy answer means the server crashed during startup.
      [[ $(docker inspect -f '{{.RestartCount}}' qwen4 2>/dev/null || echo x) == 0 ]] || fail "server exited during startup"
      [[ $(docker inspect -f '{{.State.Running}}' qwen4 2>/dev/null) == true ]] || fail "server is not running"
      timeout 10 docker exec qwen4 /opt/qwen4/bin/healthcheck 2>/dev/null && { echo "ready after $((SECONDS - t0))s"; exit 0; }
      sleep 1
    done; fail "no healthy answer within ${START_TIMEOUT:-600}s" ;;
  stop) docker stop -t 60 qwen4 >/dev/null 2>&1 || true; docker rm qwen4 >/dev/null 2>&1 || true; echo "stopped qwen4" ;;
  logs) docker logs -f qwen4 ;;
esac
