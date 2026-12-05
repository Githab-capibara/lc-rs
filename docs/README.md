# lc-rs documentation

The authoritative documentation for `lc-rs` — a fully-local
YouTube/file → transcript orchestrator written in Rust. `yt-dlp` fetches the
media, `ffmpeg` normalises it, an embedded ECAPA-TDNN classifier picks one
of three specialist ASR models, and everything runs in-process through ONNX
Runtime. All traffic goes through a SOCKS5 proxy, and no API key exists
anywhere.

## Start here

| Guide | Purpose |
|---|---|
| [design/01-pipeline-stages.md](design/01-pipeline-stages.md) | The end-to-end five-stage pipeline and the files it produces |
| [design/09-local-summaries.md](design/09-local-summaries.md) | Local Ollama summaries and shared default constants |
| [api/01-command-line-interface.md](api/01-command-line-interface.md) | Every CLI flag and subcommand |
| [api/02-configuration.md](api/02-configuration.md) | Every environment variable and the filesystem layout |
| [adr/01-run-models-in-process-through-onnx-runtime.md](adr/01-run-models-in-process-through-onnx-runtime.md) | Why the Python runtimes are gone |
| [repo root README.md](../README.md) | User-facing overview and install |

## Directory map

| Folder | What lives here | README |
|---|---|---|
| [`adr/`](adr/) | Architectural Decision Records (Michael Nygard format) | [adr/README.md](adr/README.md) |
| [`design/`](design/) | Design documents: pipeline, model selection, the three ASR backends, output formats, batch, chapters, summaries | [design/README.md](design/README.md) |
| [`api/`](api/) | CLI reference, configuration, error model | [api/README.md](api/README.md) |
| [`models/`](models/) | Model registry and language identification | [models/README.md](models/README.md) |
| [`operations/`](operations/) | Installation and `doctor --fix` | [operations/README.md](operations/README.md) |
| [`assets/`](assets/) | The diagrams the README and this documentation embed | [assets/README.md](assets/README.md) |

## Key entry points

| Page | What it answers |
|---|---|
| [design/01-pipeline-stages.md](design/01-pipeline-stages.md) | What does a run actually do, and what files come out? |
| [design/09-local-summaries.md](design/09-local-summaries.md) | How does local Ollama summarisation work? |
| [design/02-model-selection.md](design/02-model-selection.md) | Which model serves which language? |
| [design/03-qwen3-asr-backend.md](design/03-qwen3-asr-backend.md) | How does the Russian model actually work? |
| [adr/02-pin-the-onnx-graph-optimisation-level.md](adr/02-pin-the-onnx-graph-optimisation-level.md) | Why is the graph optimisation level pinned to `ORT_ENABLE_ALL`? |
| [adr/09-reproduce-the-reference-front-end-quirks.md](adr/09-reproduce-the-reference-front-end-quirks.md) | Which reference behaviours are reproduced on purpose? |
| [adr/13-load-every-model-once-per-process.md](adr/13-load-every-model-once-per-process.md) | Why does a batch load each checkpoint only once? |
| [adr/14-fuse-the-mel-front-end-into-the-fft-loop.md](adr/14-fuse-the-mel-front-end-into-the-fft-loop.md) | How did the front-end get 4.7× faster without changing a bit? |
| [adr/16-reject-caching-the-redb-connection.md](adr/16-reject-caching-the-redb-connection.md) | Why is the search index *not* cached the way the models are? |
| [adr/17-place-inference-by-the-measured-vram-budget.md](adr/17-place-inference-by-the-measured-vram-budget.md) | When does a model run on the video card, and when does it stay on the CPU? |
| [api/03-error-handling.md](api/03-error-handling.md) | What exit codes and error variants exist? |
| [operations/02-doctor-self-healing.md](operations/02-doctor-self-healing.md) | What does `lc-rs doctor --fix` do? |

## The module map

The crate is organised as follows; the documentation above follows the same
division.

| Module | Responsibility |
|---|---|
| `src/cli.rs` | the command-line definitions and the dispatch |
| `src/config.rs` | the environment-driven configuration (proxy, models, index) |
| `src/downloader.rs` | the `yt-dlp` driver (media download, metadata) |
| `src/audio.rs` | the `ffmpeg` driver and the 16 kHz mono normalisation |
| `src/formatter.rs` | the transcript serialisers (md/txt/srt/vtt/json) |
| `src/chapters.rs` | the chapter markers and the transcript slicing |
| `src/search.rs` | the redb-backed search index |
| `src/summary.rs` | the optional local Ollama summary |
| `src/batch.rs` | sequential multi-source runs from a URL list |
| `src/playlist.rs` | `yt-dlp` playlist expansion |
| `src/pipeline.rs` | the end-to-end orchestration |
| `src/ml/` | the ONNX Runtime backends: `langid`, `parakeet`, `nemotron`, `qwen`, plus the shared `asr`, `features` and `wav` helpers |
| `src/gpu.rs` | the VRAM budget and the GPU/CPU placement decision |
| `src/models.rs` | the checkpoint registry, sizes and integrity checks |
| `src/languages.rs` | language name ↔ ISO code normalisation |
| `src/net.rs` | the SOCKS5 proxy policy, Tor control rotation and bot-block detection |
| `src/proc.rs` | child-process spawning and proxy environment |
| `src/paths.rs` | data and index directory resolution |
| `src/doctor.rs` | the diagnostics |
| `src/errors.rs` | the error taxonomy |

## Related project

`lc-rs` is a from-scratch Rust port of the Python project `localcaption`.
The command surface, the artefacts and the routing decisions are one-to-one;
the Python virtualenvs and the `torch` runtimes are gone. The decisions
that differ from the Python implementation are recorded in
[adr/](adr/README.md).
