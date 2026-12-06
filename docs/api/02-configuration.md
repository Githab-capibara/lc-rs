# 02. Configuration

- **Status:** Living document
- **Date:** 2026-11-28
- **Deciders:** @Githab-capibara
- **Researcher:** @Githab-capibara
- **Purpose:** Documents every environment variable and the filesystem layout.
- **Feeds into:** [adr/07-route-every-outbound-request-through-the-proxy.md](../adr/07-route-every-outbound-request-through-the-proxy.md), [models/01-model-registry.md](../models/01-model-registry.md)

## Environment variables

Every variable of the reference implementation is honoured under both its
original `LOCALCAPTION_` prefix and the Rust-native `LCRS_` prefix. When
both are set, `LCRS_` wins.

| Variable | Default | Purpose |
|---|---|---|
| `LCRS_PROXY` / `LOCALCAPTION_PROXY` | `socks5h://127.0.0.1:9050` | the SOCKS5 proxy for every outbound request; an unset or empty value falls back to the default |
| `LCRS_TOR_CONTROL` / `LOCALCAPTION_TOR_CONTROL` | — | the Tor control endpoint (`host:port`) used by `--rotate-tor` |
| `LCRS_TOR_DATADIR` / `LOCALCAPTION_TOR_DATADIR` | — | the directory holding Tor's control cookie |
| `LCRS_YTDLP_COOKIES` / `LOCALCAPTION_YTDLP_COOKIES` | — | a Netscape cookie jar for `yt-dlp` |
| `LCRS_YTDLP_COOKIE_BROWSERS` / `LOCALCAPTION_YTDLP_COOKIE_BROWSERS` | — | a comma-separated list of browsers to harvest cookies from |
| `LCRS_MODELS_DIR` / `LOCALCAPTION_MODELS_DIR` | `$XDG_DATA_HOME/lc-rs/models` | where the checkpoints live |
| `LCRS_INDEX_PATH` / `LOCALCAPTION_INDEX_PATH` | `$XDG_DATA_HOME/lc-rs/index.redb` | where the search index lives |
| `LCRS_SUMMARY_ENDPOINT` / `LOCALCAPTION_SUMMARY_ENDPOINT` | `http://localhost:11434/api/generate` | the Ollama endpoint used by `--summary` |
| `LCRS_SUMMARY_MODEL` / `LOCALCAPTION_SUMMARY_MODEL` | `llama3.1:8b` | the default Ollama model |
| `LCRS_THREADS` / `LOCALCAPTION_THREADS` | the number of logical CPUs | the ONNX Runtime intra-op thread count |
| `LCRS_CUDA` / `LOCALCAPTION_CUDA` | on | in a `--features cuda` build: the GPU is tried first and this variable is the override; `0` (or `false`, `no`, `off`) forces the CPU |
| `LCRS_GPU_FREE_MIB` | — | free VRAM in MiB, forced instead of measured; `lc-rs` then places every checkpoint against this number |
| `LCRS_YTDLP_BUDGET_SECS` | `1800` | wall-clock ceiling in seconds on the whole `yt-dlp` client-retry loop of one download; `0` lifts it |
| `XDG_DATA_HOME` | `~/.local/share` on Linux | the platform data root |
| `XDG_CONFIG_HOME` | `~/.config` on Linux | the platform config root |
| `XDG_CACHE_HOME` | `~/.cache` on Linux | the platform cache root |
| `RUST_LOG` | `info` | the `tracing` filter; `RUST_LOG=debug` shows the download progress, `RUST_LOG=warn` silences the progress lines |

The diagnostics go to **stderr**, so that stdout carries only the
artefacts — the transcript and the reports the user asked for:

```text
 INFO language: Ukrainian (uk, p=0.45)
 INFO done (Ukrainian, nemotron-3.5-asr-streaming-0.6b)
```

The proxy URL is validated before use. Only the `http`, `https`, `socks5`
and `socks5h` schemes are accepted.

The `--summary` timeout is not configurable: it is the constant
`config::DEFAULT_SUMMARY_TIMEOUT_SECS` (120 seconds, defined in
`src/config.rs` and re-exported by `src/summary.rs` as
`summary::DEFAULT_TIMEOUT_SECS`).

The proxy applies to every request except the ones addressed to the
loopback interface (`localhost`, `127.0.0.1`, `::1`), so a local Ollama
instance and the proxy itself stay direct. The child processes — `yt-dlp`
above all — inherit the proxy through `ALL_PROXY`, `HTTP_PROXY` and
`HTTPS_PROXY`, and the loopback hosts are excluded through `NO_PROXY`.

`--no-proxy` disables the proxy **for that run**: the variables are
removed from the environment of the child processes, so a tool that honours
the environment does not fall back to an ambient `HTTP_PROXY`.

## Cookie detection

The cookies for `yt-dlp` are resolved in this order:

1. `LCRS_YTDLP_COOKIES` — a Netscape cookie jar;
2. `~/.localcaption/yt-dlp-cookies.txt` — the default jar;
3. the browsers of `LCRS_YTDLP_COOKIE_BROWSERS`, or `chrome,firefox` when
   the variable is not set.

A browser is only accepted when its **cookie database** exists — `Cookies`
for the Chromium family, `cookies.sqlite` for Firefox — in the directory
`yt-dlp` itself searches for that browser. An empty profile directory is
not enough: `yt-dlp --cookies-from-browser` then aborts the download with
"could not find chrome cookies database".

The Chromium family is matched strictly, so a Chromium profile in
`~/.config/chromium` never makes the tool claim that *Chrome* cookies are
available. To use the Chromium profile, name it explicitly:

```sh
LCRS_YTDLP_COOKIE_BROWSERS=chromium lc-rs <url>
```

## Filesystem layout

```text
$XDG_DATA_HOME/lc-rs/
├── models/
│   ├── langid-ecapa/
│   │   └── langid_inline.onnx
│   ├── qwen3-asr-0.6b/
│   │   ├── config.json
│   │   ├── decoder_init.onnx
│   │   ├── decoder_step.onnx
│   │   ├── decoder_weights.data
│   │   ├── embed_tokens.bin
│   │   ├── encoder.onnx
│   │   ├── preprocessor_config.json
│   │   └── tokenizer.json
│   ├── qwen3-asr-0.6b-int4/       (optional — the quantised decoder)
│   │   ├── config.json
│   │   ├── decoder_init.int4.onnx
│   │   ├── decoder_step.int4.onnx
│   │   ├── decoder_weights.int4.data
│   │   ├── embed_tokens.bin
│   │   ├── encoder.onnx
│   │   ├── preprocessor_config.json
│   │   └── tokenizer.json
│   ├── parakeet-tdt-0.6b-v3/
│   │   ├── config.json
│   │   ├── decoder_joint-model.onnx
│   │   ├── encoder-model.onnx
│   │   ├── encoder-model.onnx.data
│   │   ├── nemo128.onnx
│   │   └── vocab.txt
│   ├── parakeet-tdt-0.6b-v3-int8/
│   │   ├── config.json
│   │   ├── decoder_joint-model.int8.onnx
│   │   ├── encoder-model.int8.onnx
│   │   ├── nemo128.onnx
│   │   └── vocab.txt
│   └── nemotron-3.5-asr-streaming-0.6b/
│       ├── decoder.onnx
│       ├── decoder.onnx.data
│       ├── encoder.onnx
│       ├── encoder.onnx.data
│       ├── genai_config.json
│       ├── joint.onnx
│       ├── joint.onnx.data
│       └── vocab.txt
└── index.redb
```

On macOS the data root is `~/Library/Application Support`; on Linux it is
`~/.local/share`.

The output directory is chosen by the user (`-o`, default `./transcripts`)
and holds the transcripts plus the `.work/` directory of the intermediates.

## The proxy and the child processes

`yt-dlp` is spawned with the proxy exported into its environment, in both
the upper-case and the lower-case spelling, because different tools honour
different ones:

```text
ALL_PROXY=socks5h://127.0.0.1:9050
HTTP_PROXY=socks5h://127.0.0.1:9050
HTTPS_PROXY=socks5h://127.0.0.1:9050
all_proxy=…
http_proxy=…
https_proxy=…
NO_PROXY=localhost,127.0.0.1,::1
no_proxy=localhost,127.0.0.1,::1
```

The loopback hosts are always excluded, so a local Ollama instance and the
proxy itself stay reachable.

## Build-time configuration

| Cargo feature | Default | Effect |
|---|---|---|
| `cuda` | off | compiles the ONNX Runtime CUDA execution provider, and symlinks the provider libraries next to the built binary |

```bash
cargo build --release --features cuda
```

With the feature built in, the GPU is tried first and the placement falls
back to the CPU on its own — the policy is described in
[design/01-pipeline-stages.md](../design/01-pipeline-stages.md) and decided
in [adr/17-place-inference-by-the-measured-vram-budget.md](../adr/17-place-inference-by-the-measured-vram-budget.md).
A `cuda` build still needs the CUDA 13 runtime on the machine at run time
(`libcudart`, `libcublas`, `libcurand`); without it the provider refuses to
register, the run says so once and stays on the CPU. `LCRS_CUDA=0` forces
the CPU in such a build even when the libraries are there.

`LCRS_GPU_FREE_MIB` replaces the measurement, which makes every branch of
the placement policy replayable on one machine:

```bash
# a card with room for the whole checkpoint
LCRS_GPU_FREE_MIB=9000 lc-rs lecture.mp4
# a card that is full: everything on the CPU
LCRS_GPU_FREE_MIB=100 lc-rs lecture.mp4
```

What a run would decide right now is printed by `lc-rs model info <key>` —
one line, measured live — and the whole table is printed under
`lc-rs doctor`'s "GPU placement" heading.
