#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Qwen4 GB10 contributors
# build_image.sh [TAG] : build the production image from this source tree on an arm64 Docker host (a DGX Spark).
#   1. builds the CUDA 13.4 builder image (Dockerfile.builder),
#   2. compiles ninfer-serve for dgx_spark / sm_121a into $BD (incremental; default build/release),
#   3. packages the binaries, libraries and qwen4-spark.toml into the runtime image (Dockerfile).
# env: BD (build dir, relative to the source root), J (parallel jobs, default 12; ~2-3 GiB RAM per job).
set -euo pipefail
SRC=$(cd "$(dirname "$0")/../.." && pwd)
D=$SRC/deploy/dgx-spark
BD=${BD:-build/release}
J=${J:-12}
REV=$(git -C "$SRC" rev-parse --short=9 HEAD)$(git -C "$SRC" diff --quiet HEAD -- . ':!deploy' || echo -dirty)
TAG=${1:-qwen4-spark:$(date +%Y%m%d)-$REV}
BUILDER=qwen4-spark-builder:cu1341

docker build -q -t $BUILDER -f "$D/Dockerfile.builder" "$D" >/dev/null
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$SRC:$SRC" -w "$SRC" $BUILDER bash -c "
  set -e
  [[ -f $BD/build.ninja ]] || cmake -S . -B $BD -G Ninja -DCMAKE_BUILD_TYPE=Release -DNINFER_TARGET=dgx_spark \
      -DCMAKE_CUDA_ARCHITECTURES=121a -DNINFER_BUILD_APPS=ON -DNINFER_BUILD_ENGINE=ON
  cmake --build $BD -j $J --target ninfer-serve ninfer"

STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/share"
cp "$SRC/$BD/apps/ninfer-serve" "$SRC/$BD/apps/ninfer" "$D/healthcheck" "$STAGE/bin/"
cp -a "$SRC/$BD"/lib/*.so* "$STAGE/lib/"
cp "$D/qwen4-spark.toml" "$STAGE/"
cp "$SRC/LICENSE" "$SRC/NOTICE" "$STAGE/share/"
cp "$D/langfix_v4.nlfx" "$STAGE/share/" # language-mixing logit correction, loaded at startup
printf 'revision %s\nbuilt %s\n' "$REV" "$(date -u +%FT%TZ)" > "$STAGE/share/BUILD_INFO"
chmod 755 "$STAGE/bin/"*
docker build -t "$TAG" --label org.opencontainers.image.revision="$REV" -f "$D/Dockerfile" "$STAGE"
echo "$TAG"
