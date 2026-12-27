# Server image for DGX Spark

Container image that serves Qwen4-35B-A3B on one DGX Spark (GB10, `sm_121a`): up to 64 concurrent
requests and up to 256K tokens of context per request. It does not run on other GPUs.

Model preparation (base artifact, drafter patch) is described in the
[top-level README](../../README.md#models).

## Contents

- `/opt/qwen4/bin/`: the OpenAI-compatible HTTP server, the CLI and `healthcheck`.
- `/etc/qwen4/qwen4-spark.toml`: the configuration. It is the only file to edit.
- `/opt/qwen4/share/langfix_v4.nlfx`: the table of the language-consistency correction on the output
  logits, loaded at startup.
- `/opt/qwen4/share/LICENSE`, `NOTICE`: license and notices.
- `/opt/qwen4/share/BUILD_INFO`: source revision and build time.

The model is not part of the image. At run time a host directory is mounted read-only at `/models`.

## Build

Run from the repository root on an arm64 Docker host (the DGX Spark itself):

```sh
deploy/dgx-spark/build_image.sh            # tag qwen4-spark:<date>-<revision>
deploy/dgx-spark/build_image.sh qwen4-spark:local
```

One command builds the CUDA 13.4 builder image, compiles into `build/release` and creates the runtime
image. The first build is a full build; later builds are incremental. `J=8` sets the number of parallel
jobs (about 2 to 3 GiB of memory per job).

## Start and stop

```sh
MODELS=/path/to/models deploy/dgx-spark/run.sh start qwen4-spark:local   # directory that holds the artifact
deploy/dgx-spark/run.sh logs
deploy/dgx-spark/run.sh stop
```

`run.sh start` is equivalent to:

```sh
docker run -d --name qwen4 --restart unless-stopped --gpus all --network host --ipc host --ulimit memlock=-1 \
  -v /path/to/models:/models:ro qwen4-spark:local
```

To change settings, copy `qwen4-spark.toml`, edit it and start with `CONFIG=/path/to/qwen4-spark.toml`;
the edited file is mounted over `/etc/qwen4/qwen4-spark.toml`. Loading takes one to two minutes. The
server is ready when `/health` returns 200. `run.sh start` waits up to 600 seconds (`START_TIMEOUT`). If
the server crashes and restarts during startup, or does not answer in time, it prints the end of the
log, removes the container and fails.

## Move the image to another DGX Spark

```sh
docker save qwen4-spark:local | zstd -T0 > qwen4-spark-local.tar.zst
# on the other machine
zstd -dc qwen4-spark-local.tar.zst | docker load
```

## Configuration highlights

| Key | Value | Meaning |
|---|---|---|
| `server.host` / `port` | `127.0.0.1` / `8101` | Use `0.0.0.0` to accept LAN clients |
| `server.api_key` | unset | When set, Bearer authentication is required |
| `engine.max_concurrency` | 64 | Requests processed at the same time |
| `engine.max_context` | 262144 | Context limit of one request |
| `engine.kv_dtype` | `nvfp4` | KV cache format. `k8v4` (FP8 keys, NVFP4 values, about 7.0M tokens) and `fp8` (the previous default, about 5.8M tokens) are also available; example configurations `qwen4-spark-k8v4.toml` (48 concurrent requests) and `qwen4-spark-fp8.toml` (32), passed with `CONFIG=` |
| `engine.memory_headroom` | 10GiB | Memory kept free for the OS and other processes |
| `engine.prefill_chunk` | 32768 | Prefill tokens per step while no request is decoding |
| `engine.prefill_chunk_during_decode` | 8192 | Per-step prefill cap while any request decodes |
| `speculative.draft_tokens` | 3 | Maximum draft length (adjusted per request) |
| `generation.sampling.presence_penalty` | 0.0 | Used when a request omits it |

The language-consistency correction is on by default. To turn it off, add `-e NINFER_LANGFIX=0` to the
`docker run` command above.

## Rolling back

Start the previous image again. The container keeps no state besides the image.
