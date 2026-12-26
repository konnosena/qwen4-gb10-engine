# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Qwen4 GB10 contributors
# Qwen4-35B-A3B inference server for DGX Spark (GB10). Built by build_image.sh from a staging directory
# (bin/, lib/, config); the model artifact is mounted at /models at run time.
FROM nvidia/cuda:13.4.1-runtime-ubuntu24.04
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install --yes --no-install-recommends ca-certificates curl libavcodec60 libavformat60 libavutil58 \
      libcurl4t64 libhwloc15 libjpeg-turbo8 libswscale7 liburing2 \
 && rm -rf /var/lib/apt/lists/*
COPY bin/ /opt/qwen4/bin/
COPY lib/ /opt/qwen4/lib/
COPY share/ /opt/qwen4/share/
COPY qwen4-spark.toml /etc/qwen4/qwen4-spark.toml
ENV PATH=/opt/qwen4/bin:${PATH} NVIDIA_DRIVER_CAPABILITIES=compute,utility HOME=/tmp
USER 1000:1000
WORKDIR /tmp
EXPOSE 8101
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m --retries=3 CMD ["/opt/qwen4/bin/healthcheck"]
ENTRYPOINT ["/opt/qwen4/bin/ninfer-serve"]
CMD ["--config", "/etc/qwen4/qwen4-spark.toml"]
