# Net Trainer

Notebook-first training workspace for chess engines.
- [Beast](https://github.com/maelic13/beast)
- [Whitespine](https://github.com/maelic13/whitespine)

## Layout

- `net_trainer/`: shared local Python helpers for PGN parsing, dataset loading, ONNX export, and network input formats
- `notebooks/`: training and exploratory notebooks
- `models/`: published ONNX models
- `data/`: local training data workspace
- `pyproject.toml`: Python version, dependency, and tool configuration

## Requirements

- Python 3.12

## Environment

1. Create and activate a Python virtual environment, or use a suitable system Python.
2. Install dependencies:
```bash
pip install .
```
or install optional dependencies for GPU training;
CUDA-enabled setup on Linux or WSL2:

```bash
pip install ".[cuda]"
```

Native Windows GPU TensorFlow is not supported for the current TensorFlow line used here. If you want GPU training on Windows, use WSL2 or Linux.

## Workflow

The repository is organized around two main notebooks:

- `notebooks/parse_pgn.ipynb`: extract positions from PGN files and evaluate them with Stockfish
- `notebooks/train_net.ipynb`: load evaluated positions, train a Keras model, and export it to ONNX

Typical flow:

1. Put raw PGN files into `data/pgn/`.
2. Run `notebooks/parse_pgn.ipynb` to extract FEN positions.
3. Evaluate those positions with Stockfish and save the scored dataset into `data/evaluated/`.
4. Run `notebooks/train_net.ipynb` to train a network from the evaluated data.
5. Export the trained model to `models/` as ONNX.

## Notebook Usage

### `parse_pgn.ipynb`

This notebook has three logical stages:

1. Parse one or more PGN files into raw FEN positions.
2. Optionally reload previously extracted positions from `data/txt/positions.txt`.
3. Evaluate those positions with Stockfish in batches and save batch outputs into `data/evaluated/`.

Expected inputs:

- PGN files in `data/pgn/`
- a Stockfish executable at `data/stockfish.exe`

Outputs:

- extracted positions in `data/txt/positions.txt`
- evaluated position batches in `data/evaluated/`

Important notes:

- Position evaluation is intentionally batched because it can take a long time.
- The notebook uses an `already_evaluated` counter so long evaluation runs can be resumed manually.
- CPU parallelism is controlled by the `cpus` variable in the notebook.
- Evaluation currently uses Stockfish search depth 10 in `PgnConverter._evaluate_positions`.

### `train_net.ipynb`

This notebook:

1. Loads evaluated positions from a text file.
2. Converts each FEN into a tensor representation using a selected network input version.
3. Builds and trains a Keras model.
4. Plots training and validation loss.
5. Exports the trained model to ONNX with `model_version` metadata.

The notebook currently selects the input encoding with `NetInputVersion.V1` or `NetInputVersion.V2` through `NetInputFactory`.

Expected input:

- an evaluated dataset file such as `data/evaluated/evaluated_games.txt`

Output:

- an ONNX file written into `models/`

## Data Layout

The code uses repository-relative paths through `net_trainer.Constants`:

```bash
data/
  pgn/          raw PGN files
  txt/          extracted position lists
  evaluated/    scored training data
models/         exported ONNX models
```

Because the paths are computed relative to the repository root, moving notebooks or launching Jupyter from another working directory is likely to break imports or file resolution.

## Network Input Versions

The project currently supports two board encodings:

- `V1`
- `V2`

The selected version is part of the model contract. The training notebook writes this version into ONNX metadata during export, so downstream engine implementations can read the model version and match the correct input encoding.

## ONNX Export

Model export is handled by `net_trainer.infra.onnx.save_onnx_with_metadata`.

The exported model includes:

- the ONNX graph converted from Keras via `tf2onnx`
- `model_version` metadata describing the input encoding

This is useful because engines consuming the network are expected to implement the input pipeline themselves in their own language or runtime.

## Practical Notes

- Large datasets are not tracked in Git. Keep generated training files under `data/`.
- The current training notebook is a starting point, not a full experiment framework. You will likely want to duplicate and adapt it per architecture, target, and input version.
