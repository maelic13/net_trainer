# Changelog

All notable changes to this project will be documented in this file.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions are
SemVer-adapted (the `.mnn` format has its own version policy in
`docs/mnn_format.md`).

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
