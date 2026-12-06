# 01. Command-line interface

- **Status:** Living document
- **Date:** 2026-11-09
- **Deciders:** @Githab-capibara
- **Researcher:** @Githab-capibara
- **Purpose:** Documents every command, flag and exit code of the `lc-rs` binary.
- **Feeds into:** [adr/05-keep-the-command-line-surface-one-to-one.md](../adr/05-keep-the-command-line-surface-one-to-one.md), [design/01-pipeline-stages.md](../design/01-pipeline-stages.md)

## Commands

```text
lc-rs <url-or-file> [options]    transcribe a video (default)
lc-rs --batch FILE [options]     transcribe a list of URLs/files
lc-rs doctor [--fix]             diagnose a local install
lc-rs model <subcommand>         list / download / remove models
lc-rs search <term>              search past transcripts
```

The transcription command is the default. `lc-rs transcribe URL` is accepted
as well and behaves identically — the subcommands are dispatched by hand in
`src/cli.rs` so that the URL form *is* the transcribe form.

## Transcription flags

| Flag | Default | Purpose |
|---|---|---|
| `<URL>` | — | the source: a `YouTube` URL, any URL `yt-dlp` supports, a bare video id, or a path to a local video/audio file |
| `--batch <FILE>` | — | transcribe every non-empty, non-`#` line of `FILE` sequentially; mutually exclusive with `<URL>` |
| `--model <KEY>` | — | force a specific ASR model key, skipping the language routing |
| `-o, --out <DIR>` | `transcripts` | the output directory |
| `-l, --language <LANG>` | `auto` | an ISO code or a language name, or `auto` to detect |
| `--output-format <FORMAT>` | `md` | `md`, `txt`, `srt`, `vtt`, `json`, `all`, `full`, `complete` |
| `--keep-audio` | off | keep the downloaded audio and the intermediate WAV under `<out>/.work/` |
| `--no-print` | off | do not echo the transcript to stdout |
| `--cookies <BROWSER_OR_FILE>` | — | a browser name (`firefox`, `chrome`, `edge`, `brave`, `vivaldi`) or a Netscape cookie file; auto-detected when omitted |
| `--no-proxy` | off | bypass the configured proxy for this run |
| `--rotate-tor` | off | request a fresh Tor exit circuit before downloading |
| `--no-playlist` | off | transcribe only the first video of a playlist URL |
| `--playlist-limit <N>` | — | transcribe only the first `N` videos of a playlist URL |
| `--auto-download` | off | download a missing checkpoint without asking |
| `--summary` | off | write a Markdown summary via a local Ollama instance |
| `--summary-model <MODEL>` | `llama3.1:8b` | the Ollama model used by `--summary` |
| `--summary-prompt <FILE>` | built-in | a prompt template for `--summary` |
| `-V, --version` | — | print the version |

Exactly one of `<URL>` and `--batch` must be given. Giving both, or
neither, is a usage error:

```console
$ lc-rs --batch urls.txt https://example.com/v
lc-rs: error: provide a URL/file or --batch FILE, not both
```

### Examples

```bash
# Transcribe a YouTube video, detecting the language.
lc-rs https://www.youtube.com/watch?v=dQw4w9WgXcQ

# Russian audio with a forced language, all output formats.
lc-rs lecture.mp4 -l ru --output-format all -o ./out

# A batch of videos, resuming after an interruption.
lc-rs --batch urls.txt -o ./out

# Force a specific model.
lc-rs talk.mp3 --model qwen3-asr-0.6b

# Every format plus a local summary.
lc-rs talk.mp3 --output-format all --summary --summary-model llama3.1:8b
```

## What a source may be

Four forms are accepted, and they are told apart by *shape* — a bare word is
an extractor id, a slash or a media extension makes it a path:

| Form | Example | Handled by |
|---|---|---|
| A URL | `https://www.youtube.com/watch?v=…` | `yt-dlp` |
| A bare video id | `dQw4w9WgXcQ` | `yt-dlp`'s extractors |
| An absolute path | `/mnt/media/podcast.wav` | the local branch of the pipeline |
| A relative path | `./lecture.mp4`, `../clip.mkv` | the local branch |

A source shaped like a path that is not on disk is an error on the first
pass, not after the retry loop: `yt-dlp` reports `'…' is not a valid URL`
once per attempt, and ten answers to a mistyped path cost a Tor rotation
each. The message names the path and, for a relative one, the working
directory the lookup started from:

```console
$ lc-rs ./missing.wav
lc-rs: local file not found: ./missing.wav (looked in /home/user/media)
```

## `lc-rs doctor`

Diagnoses the local installation: the binary, the external tools, the
network path, the ONNX Runtime and the checkpoints.

| Flag | Purpose |
|---|---|
| `--fix` | install the missing system tools and download the missing checkpoints |

The output is one row per check, marked with ✅ or ❌:

```text
lc-rs 0.1.0


System tools:
  ✅ lc-rs  (0.1.0)
  ✅ ffmpeg  (/usr/bin/ffmpeg)
  ✅ git  (/usr/bin/git)
  ✅ curl  (/usr/bin/curl)

Downloader:
  ✅ yt-dlp  (/usr/bin/yt-dlp)

Network:
  ✅ proxy  (socks5h://127.0.0.1:9050 (reachable))

YouTube / Tor bot-check mitigations:
  ✅ cookies  (browser: chrome)
  ✅ tor-rotate  (ok (rotated the current circuit))

Model runtimes:
  ✅ onnxruntime  (in-process (CPU))

Models:
  ✅ langid-ecapa (~84 MB)  (ECAPA-TDNN language identifier, 45 languages (routing))
  ✅ qwen3-asr-0.6b (~4.0 GB)  (Qwen3-ASR 0.6B — Russian (WER 5.13), fp32 decoder)
  ✅ qwen3-asr-0.6b-int4 (~2.0 GB)  (Qwen3-ASR 0.6B — Russian, quantised decoder (smaller, less faithful))
  ✅ parakeet-tdt-0.6b-v3 (~2.5 GB)  (NVIDIA Parakeet TDT 0.6B v3 — English (Open ASR #1), fp32 graphs)
  ➖ parakeet-tdt-0.6b-v3-int8 (~670 MB)  (NVIDIA Parakeet TDT 0.6B v3 — English, int8 graphs (smaller, less faithful))
  ✅ nemotron-3.5-asr-streaming-0.6b (~1021 MB)  (NVIDIA Nemotron 3.5 ASR Streaming 0.6B — 40 languages, int8 graphs)

A `cuda` build adds a `GPU placement` section after the models: the card, the
provider's verdict and every installed checkpoint's placement.

All checks passed. You're good to go: lc-rs <url-or-file>
```

The cookie row reflects the real state of the machine: a browser only
counts when its cookie database exists, so a machine without a logged-in
browser shows `❌ cookies (none — see LCRS_YTDLP_COOKIES / --cookies)`.

Exit code `0` when every check passed, `1` otherwise. An optional model
variant that is not installed is reported with a `➖` and does not make the
sweep fail.

## `lc-rs model`

| Subcommand | Purpose |
|---|---|
| `list` | every supported model, its role, its size and its install status |
| `download <KEY>` | download one model; `--all` downloads every model, `--force` re-downloads, `-y` skips the confirmation |
| `rm <KEY>` | remove an installed model; the aliases `remove` and `delete` work too, `-y` skips the confirmation |
| `info <KEY>` | the details of one model: role, description, size, execution, source, local path, missing artefacts |

```console
$ lc-rs model list
Models used by lc-rs:

  Key                           Role                Size   Status
  ------------------------------------------------------   -----------
  langid-ecapa                  language-id        84 MB   ✅ installed
  qwen3-asr-0.6b                russian           4.0 GB   ✅ installed
  qwen3-asr-0.6b-int4           russian           2.0 GB   ✅ installed
  parakeet-tdt-0.6b-v3          english           2.5 GB   ✅ installed
  parakeet-tdt-0.6b-v3-int8     english           670 MB   ✅ installed
  nemotron-3.5-asr-streaming-0.6b multilingual     1021 MB   ✅ installed
```

`qwen3-asr-0.6b-int4` and `parakeet-tdt-0.6b-v3-int8` are optional variants
of the Russian and the English model: the `--all` download does not fetch
them, and `doctor` reports them as optional rather than as missing models.

The `info` line for the execution is the placement the model would get
right now, measured against the card's free VRAM:

```console
$ lc-rs model info parakeet-tdt-0.6b-v3-int8
Approx size:  670 MB
Execution:    ONNX Runtime (GPU, arena capped at 1116 MiB, the rest on the CPU)
```

`ONNX Runtime (CPU)` means either that the build has no CUDA provider, that
`LCRS_CUDA=0` was set, that the card has no room for the checkpoint, or that
the provider is compiled in but cannot register on this machine — a missing
CUDA runtime. The provider's own verdict is read through the same probe the
session uses, so a build whose CUDA libraries are absent reports the CPU
instead of a GPU placement it could never take.
[design/01-pipeline-stages.md](../design/01-pipeline-stages.md) has the
rules; `lc-rs doctor` prints the numbers behind the decision.

## `lc-rs search`

```bash
lc-rs search "climate policy"
```

Searches the indexed transcripts for a case-insensitive substring. The
results are ranked by the number of occurrences, and carry the timestamp of
the matched segment when the transcript has timed segments:

```text
dQw4w9WgXcQ  00:01:23  and that is the climate policy we discussed
        The talk — Chapter 3
```

Exit code `1` when nothing matched.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | success |
| `1` | the run failed — a missing dependency, a failed download, a failed transcription |
| `2` | a usage error — an unknown flag, an invalid value, both `<URL>` and `--batch` |
| `130` | a confirmation was aborted (EOF on stdin — `lc-rs model rm` declined without a reply) |
