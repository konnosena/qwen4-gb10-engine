# Qwen4-35B-A3B inference engine for DGX Spark (GB10)

A C++/CUDA inference server built for one model on one machine: **Qwen4-35B-A3B** on an
**NVIDIA DGX Spark** (GB10, `sm_121a`). Kernels, memory layout and defaults are tuned for this pair.
Other GPUs, other models and multi-node setups are out of scope for this repository.

[日本語の要約](#日本語の要約)

- OpenAI-compatible HTTP API, up to 32 concurrent requests, up to 262,144 tokens of context per request.
- Prefill: NVFP4 W4A4 dense input projections (the 4-bit weights are built from the FP8 weights on the
  GPU at startup), a fused single-sequence GatedDeltaNet prefill kernel, a packed gated-residual chain,
  FP8 sparse attention with pooled indexer selection, L2-sized GEMM slices and multistage MoE tiles.
- Decode: register-direct gated-residual kernels, NVFP4 W4A16 input projections, a BF16
  GatedDeltaNet state and CUDA graphs.
- Speculative decoding with a DFlash2 drafter (3 draft tokens, adjusted per request). A drafter tuned
  for Japanese with a 64K proposal vocabulary is published separately (see [Models](#models)).
- Copy-based drafts: when the newest tokens repeat an earlier part of the prompt or the output, the
  tokens that followed are proposed as drafts (up to 31 per step when the request is verified alone,
  15 otherwise). Always on; no setting.
- A language-consistency correction on the output logits keeps Japanese answers from mixing in stray
  English words and Simplified Chinese characters (on by default; `NINFER_LANGFIX=0` turns it off).

No prebuilt Docker image is distributed. Build the image yourself with `deploy/dgx-spark/build_image.sh`.

## Requirements

- One NVIDIA DGX Spark (GB10). The build also runs on the Spark (arm64 Docker host).
- NVIDIA driver with CUDA 13.x support (580 series or newer), Docker and the NVIDIA Container Toolkit.
- Disk: about 110 GB free while preparing the model (three 34 GB artifacts exist at once; the
  intermediate one can be deleted afterwards), plus about 30 GB for the builder image, the build
  directory and the runtime image.
- For the drafter patch step only: Python 3 with PyTorch (CUDA) and `safetensors`, for example an NGC
  PyTorch container.

## Models

| What | Where | License |
|---|---|---|
| Qwen4-35B-A3B | Hugging Face [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Apache-2.0 |
| Japanese DFlash2 drafter, 64K proposal vocabulary | Hugging Face [`konnosena/qwen4-35b-a3b-ja-dflash2-drafter`](https://huggingface.co/konnosena/qwen4-35b-a3b-ja-dflash2-drafter) | Apache-2.0 |

### 1. Base artifact

The engine loads a single-file `.ninfer` artifact (weights, tokenizer, chat template and configuration
in one file). Start from the Qwen4-35B-A3B artifact that contains Text, Vision, MTP, the Q4 proposal
head and a DFlash2 component, placed at `models/qwen4_35b_a3b.ninfer`:

| File | Size | SHA-256 |
|---|---|---|
| `qwen4_35b_a3b.ninfer` | 34,205,684,228 bytes | `7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072` |

### 2. Drafter and proposal vocabulary

```sh
hf download konnosena/qwen4-35b-a3b-ja-dflash2-drafter --local-dir models/ja-drafter
```

### 3. Patch the drafter into the artifact

Run from the repository root. The first step re-encodes only the drafter weights (PyTorch with CUDA);
the second keeps the 65,536 proposal-head rows listed in the vocabulary file (standard library only,
about a minute). The target model's weights are not touched.

```sh
PYTHONPATH=. python3 tools/distill/patch_dflash2.py \
  --src models/qwen4_35b_a3b.ninfer \
  --weights models/ja-drafter/qwen4_35b_a3b.dflash2ja.drafter.safetensors \
  --out models/qwen4_35b_a3b.dflash2ja.ninfer
PYTHONPATH=. python3 tools/distill/revocab_artifact.py \
  --src models/qwen4_35b_a3b.dflash2ja.ninfer \
  --ids models/ja-drafter/dflash2ja-vocab64k.i32 \
  --out models/qwen4_35b_a3b.dflash2ja-v64k.ninfer
rm models/qwen4_35b_a3b.dflash2ja.ninfer   # intermediate, no longer needed
```

The unpatched `qwen4_35b_a3b.ninfer` also works: set `model.path` in the configuration to it.
Japanese decode is faster with the patched artifact; the output distribution is the same.

## Build

```sh
git clone https://github.com/konnosena/qwen4-gb10-engine
cd qwen4-gb10-engine
deploy/dgx-spark/build_image.sh qwen4-spark:local
```

`build_image.sh` builds a CUDA 13.4 builder image, compiles the server for `sm_121a` into
`build/release` (incremental after the first run) and packages the runtime image. Set the number of
parallel compile jobs with `J=8` (about 2 to 3 GiB of memory per job).

## Run

```sh
MODELS=$PWD/models deploy/dgx-spark/run.sh start qwen4-spark:local   # waits for /health
curl -s http://127.0.0.1:8101/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"こんにちは"}]}'
deploy/dgx-spark/run.sh logs
deploy/dgx-spark/run.sh stop
```

Loading takes one to two minutes. To change settings, copy `deploy/dgx-spark/qwen4-spark.toml`,
edit it and start with `CONFIG=/path/to/qwen4-spark.toml`. See
[deploy/dgx-spark/README.md](deploy/dgx-spark/README.md) for details.

## Configuration highlights

| Key | Value | Notes |
|---|---|---|
| `engine.max_concurrency` | 32 | Requests processed at the same time |
| `engine.max_context` | 262144 | Per-request context limit; KV capacity is planned from the remaining memory |
| `engine.prefill_chunk` | 32768 | Prefill tokens per step while no request is decoding |
| `engine.prefill_chunk_during_decode` | 8192 | Per-step prefill cap while any request decodes |
| `engine.linear_state_dtype` | `bf16` | GatedDeltaNet recurrent state |
| `engine.kv_dtype` | `fp8` | KV cache |
| `speculative.backend` / `draft_tokens` | `dflash2` / 3 | Draft length adapts per request |
| `generation.sampling.presence_penalty` | 0.0 | Used when a request omits it (see [Language consistency](#language-consistency)) |
| `server.host` / `port` | `127.0.0.1` / 8101 | Use `0.0.0.0` to accept LAN clients |
| `server.api_key` | unset | When set, Bearer authentication is required |

With `engine.memory_headroom = "10GiB"` the shared KV capacity is about 5.77 million tokens:
22 full 262,144-token contexts, or about 180K tokens per request with 32
concurrent requests.

## Language consistency

Qwen4-35B-A3B sometimes mixes English words, Simplified Chinese characters or Hangul into Japanese
answers; this comes from the model itself. The engine applies a language-consistency correction on the
output logits: it estimates the language of the text from the last hidden state and lowers the logits
of tokens whose script that language does not use. The correction applies to decode, prefill and
speculative verification; speculative decoding stays exact for the corrected distribution. The
correction table ships in the image (`/opt/qwen4/share/langfix_v4.nlfx`). To turn it off, start the
container with the environment variable `NINFER_LANGFIX=0` (for example `docker run -e NINFER_LANGFIX=0`,
see [deploy/dgx-spark/README.md](deploy/dgx-spark/README.md)).

20 Japanese prompts, 3 answers each (temperature 0.7, top_p 0.8, top_k 20, presence_penalty 0), counted
in the answer text:

| | Without correction | With correction |
|---|---:|---:|
| Answers with any mixed-in language | 67% | 45% |
| Simplified Chinese characters per 10K tokens | 22.0 | 2.6 |
| English words per 10K tokens (prompts about LLM evaluation excluded) | 18.7 | 6.8 |
| Hangul, Cyrillic and other scripts per 10K tokens | 0.27 | 0 |

The correction lowers the perplexity NLL by 1.4% on Japanese and 0.3% on
English text, and slows decode by 1 to 2%. The default `presence_penalty` for requests that
omit it is 0: the value 1.5 often recommended for non-thinking requests nearly doubles the mixing on
Japanese. A request may still set its own value.

## Performance

One DGX Spark, the configuration above with the patched artifact. Baseline: the unmodified baseline
build with the same model. Single measurements; expect about 5% variation.

Prefill, one request, cold cache, prefill chunk 32768:

| Prompt (actual tokens) | Baseline tok/s | This engine tok/s | Speedup | TTFT |
|---|---:|---:|---:|---:|
| 8K (9,166) | 8,274 | 17,798 | 2.15x | 0.515 s |
| 32K (31,113) | 8,253 | 19,843 | 2.40x | 1.568 s |
| 128K (123,164) | 7,706 | 19,675 | 2.55x | 6.260 s |

Decode, total throughput in steady state, Japanese prompts, temperature 1, 1,024 generated tokens per
request:

| Concurrent requests | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline tok/s | 91.2 | 136.6 | 201.6 | 286.5 | 390.0 | 543.5 |
| This engine tok/s | 127.9 | 167.6 | 243.8 | 345.0 | 464.0 | 708.4 |
| Speedup | 1.40x | 1.23x | 1.21x | 1.20x | 1.19x | 1.30x |

Copy-based drafts, one request, temperature 1:

| Task | Without copying tok/s | With copying tok/s |
|---|---:|---:|
| Code editing | 154 | 213 |
| JSON editing | 171 | 354 |

Japanese prose runs at the same speed. Copied drafts are verified with the same speculative sampling,
so the output distribution does not change.

The tables above were measured without the language-consistency correction; with it (the default),
decode is 1 to 2% slower and prefill is unchanged.

## Quality

Without the language-consistency correction, the NLL on Japanese and English text differs from the
baseline configuration by −0.16% (mean of two runs). The lower-precision paths (NVFP4 prefill
projections, BF16 recurrent state, pooled sparse-attention selection) are included in this measurement.
With the correction (the default), the NLL is 1.8% lower on Japanese and 0.3% higher
on English than the baseline configuration. A 69K-token needle test passes.

The drafter and the copy-based drafts only propose tokens. Every proposal is verified by the target
model with distribution-preserving speculative sampling, so they change speed, not the output
distribution.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the license and notices.
Vendored dependencies under `third_party/` keep their own licenses.
The model weights are licensed separately (see [Models](#models)).

## 日本語の要約

DGX Spark (GB10、`sm_121a`) 1 台で Qwen4-35B-A3B を動かすための推論エンジンです。
このモデルとこの機材に絞って、カーネルと既定値を調整しています。

- OpenAI 互換の HTTP API。最大 32 同時リクエスト、1 リクエストの文脈長は最大 262,144 トークンです。
- 投機デコードには DFlash2 の drafter を使います。日本語向けに追加学習し、提案語彙を 64K に絞った
  drafter を Hugging Face の `konnosena/qwen4-35b-a3b-ja-dflash2-drafter` で公開しています。
  提案は本体のモデルが分布を保つ方式で検証するので、drafter によって出力の分布は変わりません。
- 直前の token 列がプロンプトや出力の前の部分と一致したときは、その続きを複写して下書きにします。
  コードや JSON の編集が速くなります。複写した下書きも同じ方式で検証するので、出力の分布は変わりません。
- 日本語の回答に英単語や簡体字が混ざるのを抑える補正を、出力の logits にかけています（既定で有効。
  環境変数 `NINFER_LANGFIX=0` で止められます）。
- 公式の Docker イメージは配布しません。`deploy/dgx-spark/build_image.sh` で各自ビルドしてください。
- 手順は、上の「Models」(モデルの準備)、「Build」、「Run」の順に進めます。
- 性能と品質は「Performance」と「Quality」の表を見てください。
- ライセンスは Apache-2.0 です。表記は LICENSE と NOTICE にあります。
