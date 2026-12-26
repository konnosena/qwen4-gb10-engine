# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Qwen4 GB10 contributors
# Build environment for the DGX Spark (GB10, sm_121a) image. CUDA 13.4 is required: older ptxas rejects
# the NVFP4/FP8 conversion instructions used by the kernels. CPU-only: links against the toolkit libcuda stub.
FROM nvidia/cuda:13.4.1-devel-ubuntu24.04
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install --yes --no-install-recommends cmake ninja-build pkg-config libavcodec-dev libavformat-dev \
      libavutil-dev libcurl4-openssl-dev libhwloc-dev libjpeg-dev libswscale-dev liburing-dev \
 && rm -rf /var/lib/apt/lists/* \
 && ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1
# CPU-only image: the stub satisfies link-time and transitive (rpath-link) libcuda lookups. Never run GPU code here.
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64/stubs
