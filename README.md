# glanced-io

Trace and tune the I/O of deep learning weather models with DFTracer.

This is the cleaned-up code from the paper [GLANCED-IO: Taming I/O Optimization for Deep Learning at Scale](https://doi.org/10.1145/3806645.3807588) (HPDC 2026).
It does the same work as the paper runs, but your times will differ.

## Install

Run this repo from a clone, because the settings are files in `configs`.
You need [uv](https://docs.astral.sh/uv/) and an MPI library with `mpirun`.

```bash
uv sync --extra proxy
```

uv installs Python 3.11 and the locked versions of PyTorch, DFTracer and DLIO.
DFTracer makes traces only on Linux.
On macOS the runs work, but they make no traces.

On Tuolumne, use the setup script in place of `uv sync`, because PyTorch must be the ROCm build:

```bash
scripts/tuolumne/setup.sh
# in a login shell
source scripts/tuolumne/env.sh
source .venv/bin/activate
```

Short runs of `sfno-lg` on 2 nodes open the same number of files and read the same amount of data per sample as the paper runs.

## Quickstart

This writes 40 small random files and trains on the CPU for 2 short epochs.
With an active virtual environment, leave out `uv run`.

```bash
uv run glanced-io data sfno-sm original --max-files 40
uv run glanced-io run sfno-sm original --epochs 2 --max-steps 5 --set num_workers=2
uv run glanced-io run sfno-sm optimized --epochs 2 --max-steps 5 --set num_workers=2
```

Each run prints its output folder, which holds the settings, the log, the epoch times and the traces.
On Linux, to see what a run spent its time on, give that folder to `stats`:

```bash
uv run glanced-io stats runs/sfno-sm/train/optimized/<time>
```

## Workloads and versions

| Workload | Model and data | Nodes in the paper |
|---|---|---|
| `sfno-lg` | SFNO, 0.25 degree | 16 |
| `sfno-sm` | SFNO, 5.625 degree | 1 |
| `stormer-lg` | Stormer, 0.25 degree | 32 |
| `stormer-sm` | Stormer, 5.625 degree | 2 |
| `tst-lg` | small Stormer, 7 years of 0.25 degree | 2 |

- `original` is the pipeline of the model authors, with PyTorch Lightning.
- `optimized` fixes the slow startup, the HDF5 reads and the copies in the data loader.
- `tuned` is `optimized` with the best loader settings, and for the `lg` workloads also the best file layout.

## Repeat a paper run

A full `lg` dataset needs up to 32 TB.
`--dry-run` prints the size and the command and starts nothing.

```bash
glanced-io data sfno-lg tuned --dry-run
glanced-io data sfno-lg tuned --years 1979 1980
glanced-io run sfno-lg tuned
```

`data` writes random numbers, which cost the same I/O as real values.
To use real ERA5 files, give their folder with `--source`.
It needs one HDF5 file for each time step with one dataset for each variable, such as `train/1979_0000.h5`, and the `normalize_*.npz` and `lat.npy` files next to `train`.

The proxy repeats the I/O with DLIO and needs no GPU.
A sweep runs once for each value of one setting:

```bash
glanced-io proxy sfno-lg tuned --num-files 14656 --generate
glanced-io proxy sfno-lg tuned --num-files 14656
glanced-io sweep sfno-lg tuned num_workers 1 2 4 8 --num-files 14656 --proxy
```

The results of the paper runs are in `results/paper`.

## Change it

- **Your machine:** copy `configs/sites/local.toml`, set the launcher and the folders and pass its name with `--site`.
- **Your workload:** add a file to `configs/workloads`.
- **One setting:** pass `--set name=value`. The names are the fields of `TrainConfig` in `src/glanced_io/config.py`.

Run the tests with `uv run pytest -n 4`.

## License

MIT, see [LICENSE](LICENSE).
The SFNO model keeps the Apache License 2.0 of NVIDIA Modulus.
[NOTICE](NOTICE) lists the projects that parts of this code come from.
