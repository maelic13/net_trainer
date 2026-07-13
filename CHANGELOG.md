# Changelog

All notable changes to this project will be documented in this file.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions are
SemVer-adapted.

## [0.5.0] - 2026-07-13

Architecture chosen by analysis (see `docs/architecture.md`) instead of the
0.4.0 placeholder: **chess768 → (H×2) → 1×8 material output buckets**,
SCReLU, H=1024 default. Output buckets are bullet progression stage 2 —
solid Elo for a ~3-line engine-side cost; Stockfish-style king-bucket
inputs and multi-layer heads are analysed and deliberately deferred (v2/v3
upgrade path documented).

### Added
- `docs/architecture.md` — component-by-component analysis against
  Stockfish SFNNv9, with adopt/defer/reject verdicts and the upgrade path.

### Changed
- `trainer` — output buckets (`MaterialCount<8>`), `l1w` saved bucket-major
  (`.transpose()`), default `--hidden` 1024, cosine-decay LR schedule
  (`--lr-final` replaces `--lr-step`/`--lr-gamma`).
- Format contract: `l1w` is `8 × 2H` bucket-major, `l1b` is 8 values;
  payload `2*(785H + 8)` bytes; bucket = `(piece_count - 2) / 4`, kings
  included. Reference implementations (numpy, C++, Rust) and conformance
  net/vectors regenerated for the new layout.

## [0.4.0] - 2026-07-13

Training moved from the in-house PyTorch/`.mnn` stack to
[bullet](https://github.com/jw1912/bullet), the de-facto standard NNUE
trainer. The network file is now bullet's `quantised.bin` output directly —
same architecture (chess768 → H×2 → 1 SCReLU, QA=255/QB=64/SCALE=400), no
custom container. Nets are engine-agnostic: anything implementing
`docs/nnue_format.md` can load them.

### Added
- `trainer/` — Rust trainer binary on bullet (pinned rev): `convert`
  (text → bulletformat), `shuffle`, `train` with CLI-tunable hidden size,
  schedule, and WDL blend. Requires CUDA for the actual training step
  (bullet has no CPU training backend; its default backend is a
  compile-only mock).
- `examples/cpp/`, `examples/rust/` — complete dependency-free reference
  inference implementations + conformance runners.
- `docs/nnue_format.md` (the contract: layout, feature encoding,
  truncating-division integer math, value-range guarantees) and
  `docs/engine_integration.md` (loader/accumulator/eval how-to,
  verification workflow, common bugs).
- `net_trainer/nnue/vectors.py` — conformance-vector generator/checker.
- `models/test/test_h32.bin` + `test_vectors.json` — committed conformance
  net (trained on synthetic material labels) with exact expected evals;
  verified integer-identical across the numpy, C++, and Rust
  implementations.
- `tools/make_tiny_dataset.py` — synthetic material-labelled data for
  fast pipeline verification.

### Changed
- `net_trainer/nnue/inference.py` reads bullet `quantised.bin` (hidden size
  inferred from file size; int16 wrapping accumulators; division truncates
  toward zero, matching C/C++/Rust `/` — the old `.mnn` contract floored).
- `pyproject.toml`: torch dependency dropped; the Python package is now
  engine-side reference + data tooling only.

### Removed
- The PyTorch trainer line: `net_trainer/nnue/{model,train,export,verify,
  dataset}.py`, the `.mnn` format, its docs (`docs/mnn_format.md`,
  `docs/integration_{python,cpp,rust}.md`), and the `.mnn` test net.

## [0.3.0] - 2026-07-12

The repository is now a fully self-contained, **engine-agnostic** NNUE
pipeline: any UCI engine can be dropped in to generate data, and any engine
in any language can consume the trained network via the documented contract.

### Added
- `tools/datagen.py` — engine-agnostic self-play data generation (fastchess
  wrapper; fixed nodes, diverse EPD book, score comments on; book-size
  diversity warning).
- `tools/sample_fens.py` — build a diverse EPD opening book from any FEN
  source (reservoir sampling + validation).
- `models/test/test_h16.mnn` + `models/test/test_vectors.json` — a committed
  tiny network with exact expected evaluations: every engine-side inference
  port must reproduce these integer-exactly before it is trusted.
- `CHANGELOG.md`.

### Changed
- README rewritten around the end-to-end training walkthrough and the
  cross-engine contract. Scope note: NNUE targets Basilisk, Rarog, and Hydra;
  Beast and Whitespine stay on their existing evaluation.

## [0.2.0] - 2026-07-12

### Added
- `net_trainer/nnue/` — the NNUE line (PyTorch): chess768 perspective
  feature encoding (`features.py`, the reference), dataset packing
  (`dataset.py`), the 768→(H×2)→1 SCReLU model (`model.py`), the CLI trainer
  with blended score/result targets (`train.py`), quantized `.mnn` export
  (`export.py`, QA=255/QB=64/SCALE=400), numpy reference inference
  (`inference.py`), and the arithmetic-parity verifier (`verify.py`).
- `tools/extract_nnue.py` — parallel PGN → `FEN | cp | result` extractor
  (moved in from basilisk; reads fastchess/cutechess score comments).
- `docs/mnn_format.md` — the `.mnn` binary format specification (the
  cross-language contract) + integration guides for Python, C++, and Rust.

### Changed
- `pyproject.toml`: PyTorch replaces Keras/TensorFlow as the core stack; the
  pre-NNUE Keras→ONNX line moved to the `[legacy]` extra (code unchanged
  under `net_trainer/infra`, `net_trainer/net_inputs`, `notebooks/`).

## [0.1.0] - 2026-07-01

### Added
- Initial notebook-first Keras→ONNX training workspace for Beast and
  Whitespine (`net_trainer/infra`, `net_trainer/net_inputs`,
  `notebooks/parse_pgn.ipynb`, `notebooks/train_net.ipynb`, ONNX models v1).
