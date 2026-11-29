# 08. Chapters and the search index

- **Status:** Living document
- **Date:** 2026-11-09
- **Deciders:** @Githab-capibara
- **Researcher:** @Githab-capibara
- **Purpose:** Establishes how chapter markers are persisted and how past transcripts are searched.
- **Feeds into:** [adr/06-store-the-transcript-search-index-in-redb.md](../adr/06-store-the-transcript-search-index-in-redb.md), [design/06-output-formats.md](06-output-formats.md)

## Flow

### The index

After a successful run, the private helper `pipeline::build_index_entry`
(`src/pipeline.rs`) assembles the row that describes the transcript:

| Field | Source |
|---|---|
| `id` | the yt-dlp video id, or the sanitised file stem for a local file |
| `url` | the `webpage_url` of the metadata, or the original source |
| `title` | the title of the metadata, or the id |
| `duration` | the duration of the metadata, when known |
| `language` | the routed or detected language code |
| `model` | the registry key of the model that produced the transcript |
| `chapters` | the chapter list, when the source has one |
| `transcript` | the path of the transcript file on disk |

The row and the timed segments are written into two `redb` tables
(`src/search.rs`), `transcripts` (one JSON `IndexEntry` per transcript,
keyed by id) and `segments` (one JSON array of timed segments, keyed by
the same id) — see
[adr/06-store-the-transcript-search-index-in-redb.md](../adr/06-store-the-transcript-search-index-in-redb.md)
for the rationale. The write is transactional and happens *after* the
transcript artefacts are on disk, so a failed index update can never lose a
transcript. When a row lands in the index without its timed segments (an
older build, or a run that never wrote them), search falls back to the
sibling `.json` or `.srt` artefact and, failing that, splits the transcript
file itself into one synthetic segment per line.

### The search

`lc-rs search TERM` scans the index for the needle:

1. every transcript is matched against the needle, case-insensitively;
2. every timed segment is matched as well, so a hit carries a timestamp.
   When a transcript has no indexed segments, `search::fallback_segments`
   falls back to the sibling `.json` or `.srt` on disk, and failing that to
   one synthetic segment per non-empty line of the transcript (those hits
   carry no timestamp);
3. the chapter titles are matched, and a chapter hit gets a `+2` bonus.

The ranking rules are the ones of the reference implementation; ties break
by id, then by start time:

```text
score = occurrences of the needle in the matched text
      + occurrences of the needle in the title
      + 2 (when the hit came from a chapter title)
```

The output is one block per hit:

```text
dQw4w9WgXcQ  00:01:23  the exact matched segment
        Talk title — Chapter 3
```

A hit without a timestamp shows `--:--`.

### The chapter artefacts

`src/chapters.rs` persists the chapter markers and slices a transcript by
time. The chapter list is written as `<stem>.chapters.json`:

```json
[
  { "title": "Introduction", "start_time": 0.0, "end_time": 65.5 },
  { "title": "Main topic", "start_time": 65.5, "end_time": null }
]
```

The chaptered Markdown is the transcript sliced at the chapter boundaries,
each section headed by a `## MM:SS Title` line.

## Constants

| Constant | Value | Owner |
|---|---|---|
| Index location | `$XDG_DATA_HOME/lc-rs/index.redb` | `paths::index_path` |
| Chapter bonus | 2 | `src/search.rs` |

## Failure modes

- **The index cannot be written** (locked by another process, corrupt
  file). A warning is logged; the run succeeds.
- **The index file is missing when searching.** `Error::Dependency` with a
  hint to run a transcription first.
- **A transcript file was deleted after it was indexed.** The index entry
  survives; the search still reports the hit and the timestamp.
- **The needle matches nothing.** `No matches for …`, exit code `1`.
