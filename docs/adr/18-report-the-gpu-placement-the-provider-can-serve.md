# 18. Report the GPU placement the provider can actually serve

- **Status:** Accepted
- **Date:** 2026-12-05
- **Deciders:** @Githab-capibara
- **Related:** [adr/17-place-inference-by-the-measured-vram-budget.md](17-place-inference-by-the-measured-vram-budget.md), [adr/08-compile-cuda-support-as-an-opt-in-feature.md](08-compile-cuda-support-as-an-opt-in-feature.md)

## Context

[adr/17](17-place-inference-by-the-measured-vram-budget.md) placed inference
by the card's measured free VRAM, and [adr/08](08-compile-cuda-support-as-an-opt-in-feature.md)
kept CUDA behind a cargo feature. Those two leave a hole between them: the
placement asked *whether the card has room*, and never asked *whether this
build can put anything on it*.

On this machine the hole is not theoretical. The `--features cuda` build
reports

```text
$ lc-rs model info parakeet-tdt-0.6b-v3
Execution:    ONNX Runtime (GPU, full arena)
```

and every session it creates prints

```text
 WARN the CUDA execution provider is unavailable on this machine
      (… libcublasLt.so.13: cannot open shared object file …);
      every session stays on the CPU
```

The card has room, the plan says GPU, and the run is on the CPU. The reason
is real — the CUDA 13 runtime libraries are not installed — but it surfaced
only as a warning on a run that had already started working, so the one
artifact a user reads first (`model info`) stated the opposite of what would
happen.

The same gap shows in `lc-rs doctor`, where the `onnxruntime` row carries a
✅ as long as the ONNX Runtime environment can be created. It always can:
the provider registers *inside* the environment, and a provider that refuses
to register is recovered from rather than raised. So the row reported a
healthy in-process runtime on a build that cannot use a GPU at all, and the
`gpu` row beside it said `no NVIDIA card found` when the truth is that the
runtime behind the card's libraries is missing.

Two facts bound the fix. The verdict is already computed once per process in
`ml::cuda_support()` — registering the provider is the only way to ask, and
it is not free, so it is cached. And `gpu::plan_for` is the single gate every
placement already goes through: `model info`, `doctor`'s sweep and the
session that actually loads a checkpoint all call it.

## Decision

The placement plan consults the provider's verdict, not only the card's
numbers.

`gpu::plan_for` returns `Placement::Cpu` when `ml::cuda_support()` is
`Unavailable`, and `Decision::cpu_reason` reports the provider's own reason
for it — the ONNX Runtime message naming the missing library — instead of
"the card is too busy" or "the card could not be measured". The two causes
have different fixes, so they do not share wording.

`doctor` marks the `onnxruntime` and `cuda execution provider` rows as failed
when the provider cannot register. Both carry the reason in their detail, so
the exit code and the message agree rather than contradicting each other.

## Consequences

- **Easier:** `lc-rs model info <key>` is now a prediction, not a guess: a
  CUDA build with no runtime reads `ONNX Runtime (CPU)`, and a build with
  the runtime installed reads whatever the card's free VRAM earns.
- **Harder:** `doctor` exits non-zero on a build that works fine on the CPU.
  A CUDA build without the CUDA libraries is a broken install, not a broken
  tool, but the exit code is what CI will see.
- **Given up:** the ✅ on the `onnxruntime` row as a statement about the
  runtime's own health. The row now answers "can this build use a GPU?",
  which is the question the row is read next to.
- **Migration:** none. No output a downstream tool parses changes shape, and
  the failure rows already had a "How to fix" hint for the missing-runtime
  case.

## Alternatives considered

- **Warn at the top of every run instead.** Rejected: that is what the code
  did. The run succeeded on the CPU, so the warning was noise against the
  result a user came for, and the artifact they read first still lied.
- **Attempt the GPU session and let the fallback report it.** Rejected:
  `ml::plan_for` would still have said GPU, the session would still have paid
  the failed provider registration, and the honest answer would arrive after
  the work.
- **Make the CUDA library a hard dependency of the `cuda` feature.** Rejected:
  it would turn a machine that runs fine on the CPU into an install failure,
  and it is exactly the case the `error_on_failure` recovery exists for.
- **Read the library path with a filesystem probe before trusting the
  feature.** Rejected: it answers a narrower question than ORT does. A
  library can be present and still refuse to register on a given card, and
  the registration itself is the only answer that cannot be second-guessed.
