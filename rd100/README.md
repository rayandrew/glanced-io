# GLANCED-IO evidence for the DFTracer R&D 100 entry

SFNO-LG ran on 16 nodes (64 GPUs) and STORMER-LG on 32 nodes (128 GPUs) of Tuolumne.
All numbers come from runs made in October to December 2025, except the tracing overhead in section 5.
We measured that overhead in December 2026 with DFTracer 2.2.0 and the cleaned-up code.

## 1. What DFTracer showed

The table compares the original code with the code-optimized version (runs of 2025-11-17 and 2025-12-17).
Counts and means use every trace file of each run.
The code-optimized version changes the trainer, data loader, worker settings and collation together.
So the traces show what changed, but not how much speed each fix gave alone.

| Fix | In the trace? | SFNO-LG | STORMER-LG | Figure |
|---|---|---|---|---|
| Runtime overhead | Yes | Worker starts 2,560 to 512, startup 43.2 s to 23.7 s | Worker starts 5,120 to 1,024, startup 33.4 s to 17.1 s | `figs/fix1_runtime_overhead.png` |
| Small I/O | Partly | Folder scans 64 to 16 | Folder scans 128 to 32 | `figs/fix2_small_io.png` |
| Preprocessing | Yes | Collate 0.41 s per sample to none, preprocess 1.21 s to 0.84 s | Collate 0.43 s to none, preprocess 1.41 s to 0.97 s | `figs/fix3_preprocessing.png` |
| Data movement | Not directly | Getitem 7.03 s to 6.19 s | Getitem 7.66 s to 6.02 s | `figs/fix4_data_movement.png` |

- **Small I/O:** the main processes made fewer folder scans (`opendir` calls).
  Reads (`pread`) under 4 KB stayed at 174 per sample in the original and code-optimized runs.
  They fell to 8 only in runs that pack the variables into one HDF5 dataset, such as tuned SFNO-LG.
  Tuned STORMER-LG keeps one dataset per variable and has 166.
- **Data movement:** the code change is real, but no trace event covers shared memory.
  Getitem time is the whole sample load, with reads and preprocessing in it.
  The `transfer` step got longer for SFNO-LG (0.32 s to 1.03 s), but the two trainers time different code there.
  So the saved traces do not prove this fix, and we suggest that the entry leads with the first three.
- **How we found them:** DFTracer traces led us to all four fixes.
  The paper lists the same fixes in "Impact of Code Optimization", but it does not say how we found each one.
  The saved original-version traces are newer than the first optimized run, so they show the effect and not the discovery.

The query is `trace_stats.py`, which counts and times every event that has a duration.

## 2. Traces

Root folder: `/p/vast1/dftracer-user/traces/glanced-io/`.
Members of the `dftracer-user` group can read it.
It holds 17 runs (21,883 files, about 24 GB), and `SHA256SUMS` lists a checksum for each file.
`runs.csv` and `sfno_lg_worker_sweep.csv` name the exact folder of each run.

- Original, code-optimized and tuned runs: `sfno-lg/versions/{v1,v2,v_opt}` and `stormer-lg/versions/{v1,v2,v_opt}`.
- Figure 3a sweep: `sfno-lg-dlio/opt/app/num-workers/{0,1,2,4,8,16,32,48}`.

## 3. Raw results

`runs.csv` has time per epoch, whole-app time, throughput, bandwidth and settings for 11 runs.
App time is the mean traced time per GPU process, for 5 epochs and setup.
It leaves out job launch, MPI and NCCL setup and shutdown.

**The tuned runs did not read real ERA5 data.**
Their logs name a folder that our data script filled with random values, in the same sample shape and the tuned layout.
The original and code-optimized runs read the ERA5 files.
All of these runs read the same number of large-read bytes (167.6 TB), but the file layout and contents differ.

| Workload | Version | 5 epochs, app time | Samples/s | Bandwidth, MB/s |
|---|---|---|---|---|
| SFNO-LG | Original | 7,383 s | 39.9 | 22,180 |
| SFNO-LG | Code-optimized, Oct run | 6,623 s | 45.5 | 25,079 |
| SFNO-LG | Code-optimized, Dec run | 5,942 s | 49.5 | 27,281 |
| SFNO-LG | Tuned, Nov run (in the paper) | 4,055 s | 72.6 | 40,167 |
| SFNO-LG | Tuned, Dec run | 3,946 s | 74.6 | 41,342 |
| STORMER-LG | Original | 5,098 s | 58.1 | 33,373 |
| STORMER-LG | Code-optimized, Nov run | 4,407 s | 66.8 | 37,483 |
| STORMER-LG | Code-optimized, Dec run | 4,553 s | 64.5 | 36,210 |
| STORMER-LG | Tuned, 23 Nov run (in the paper) | 3,836 s | 76.8 | 43,297 |

The original version ran once per workload.
The gain from the code fixes alone depends on the run: 1.14x or 1.24x for SFNO-LG and 1.15x or 1.11x for STORMER-LG.
An older STORMER-LG code-optimized run from October was slower than the original (56.2 samples/s, 0.97x).
The gain of the tuned version is larger.
SFNO-LG got 1.82x (17 Nov, in the paper) and 1.87x (15 Dec).
STORMER-LG got 1.32x (23 Nov, in the paper).
An earlier STORMER-LG tuned run (18 Nov) got 70.2 samples/s, or 1.21x.
Its traces are gone, so we cannot confirm that it used the same settings.

## 4. Tracing setup

- DFTracer `v1.0.15-22-gf6c74b4`, commit `f6c74b401604de53c60ddec90b2799d48249dcb3`.
- `pydftracer` from `rayandrew/pydftracer`, commit `9fee4ec6ab93d6cdc75fcd604a1a3f0bff574d5b`.
- Settings: `DFTRACER_ENABLE=1`, `DFTRACER_INC_METADATA=1` and `LD_PRELOAD` of `libdftracer_preload.so`.
- Captured: POSIX I/O and annotated Python steps (getitem, preprocess, collate, fetch, transfer, forward, backward, epoch).
- Not captured: GPU kernels, communication and CPU counters.
- Tracing was on during the reported runs.

## 5. Tracing cost

| Run | Trace lines | Files | Compressed size |
|---|---|---|---|
| SFNO-LG original | 97.3 million | 2,624 | 1.83 GB |
| SFNO-LG code-optimized | 96.9 million | 576 | 1.82 GB |
| SFNO-LG tuned | 8.5 million | 576 | 0.15 GB |
| STORMER-LG original | 97.5 million | 5,248 | 1.84 GB |
| STORMER-LG code-optimized | 96.9 million | 1,152 | 1.82 GB |
| STORMER-LG tuned | 94.5 million | 640 | 1.75 GB |

The table comes from the paper runs, which always had tracing on.
We measured the overhead later, on 26 December 2026, with 5 pairs of runs with and without tracing.
Each run trained SFNO-LG for 96 steps on 1 Tuolumne node (4 GPUs), with DFTracer 2.2.0.
The data, traces and checkpoints were in node memory, so shared Lustre traffic did not disturb the times.

| Version | Training time, tracing on | Tracing off | Mean change | 95% interval | Events per run | Trace size |
|---|---|---|---|---|---|---|
| Original | 97.31 s | 97.37 s | -0.07% | -0.40% to +0.27% | 134,779 | 2.42 MB |
| Tuned | 69.76 s | 69.68 s | +0.10% | -0.16% to +0.37% | 12,948 | 0.24 MB |

So tracing did not measurably change the training time, and an overhead above 0.4% is unlikely in this test.
Whole-run time, with startup and shutdown, changed by +0.40% (-0.27% to +1.08%) for the original and +0.16% (-1.03% to +1.35%) for the tuned version.
The data loader workers read ahead, so training time can hide a small cost inside the workers.
The same test on 2 nodes with data on Lustre was too noisy to show an overhead.
There the original version changed by +1.4% (-6.4% to +9.1%) in 5 pairs, and only 3 tuned pairs finished.
The runs are in `overhead_memory.csv` and `overhead_lustre.csv`.

We did not record the time to load the traces.

## 6. CPU contention

The measurement is preprocess time per sample in the Figure 3a sweep (`figs/worker_contention.png`).

| Workers per GPU | 1 | 8 | 16 | 32 | 48 |
|---|---|---|---|---|---|
| Samples/s | 15.7 | 44.9 | 44.2 | 44.5 | 41.7 |
| Preprocess, s per sample | 2.88 | 3.79 | 4.46 | 6.26 | 10.45 |
| Mean read call, ms | 2.9 | 3.9 | 5.4 | 11.5 | 16.2 |
| Wait for next sample, ms | 2,709 | 69.5 | 91 | 107 | 173 |

- 48 workers on each of 4 GPUs is 192 workers, equal to all 192 hardware threads of a node.
- The slower preprocessing fits CPU contention, but does not prove it.
  Memory contention can look the same, and reads got slower too.
  We have no CPU counters to separate them.
- The sweep uses the DLIO proxy on 1/4 of the dataset, not real training.
  Its preprocessing is a simulated NumPy load with a target time, not the real code.
- Throughput fell 7% from its peak at 8 workers to 48 workers.

## 7. Tuning cost

| Workload | Configs | Run time | Node-hours |
|---|---|---|---|
| SFNO-LG | 22 | 11.8 h | 188 |
| STORMER-LG | 22 | 13.6 h | 434 |

These cover the application and file-system sweeps.
Node-hours are traced run time times nodes, with repeat runs averaged per config.
STORMER-LG used 583 node-hours when we count all 31 sweep runs.
The final proxy check of the tuned settings adds 27 node-hours for SFNO-LG and 37 for STORMER-LG.
The totals leave out data generation, the subset study, failed jobs and job launch.

## 8. Rerun kit

- Code: https://github.com/rayandrew/glanced-io, public under the MIT license.
  It is a cleaned-up version of the paper code with all five workloads and DFTracer 2.2.0.
  The README has the setup script for Tuolumne and the commands for data, training, the proxy, sweeps and tuning.
  `tune` repeats the search of the paper, one setting at a time, and gives each run nodes that have not read the data before.
- What we checked: in short SFNO-LG runs on 2 Tuolumne nodes, the new code opened 2 files and read 573 MB per sample, the same as the paper runs.
  We have not run STORMER-LG, or any workload at the paper's node counts, with the new code.
  `tune` ran from start to end in a small SFNO-LG proxy test with 1 node per run, not at the paper's scale.
- Data: `glanced-io data sfno-lg tuned` writes random values in the tuned layout.
  The full SFNO-LG and STORMER-LG datasets need 17 to 32 TB.
  The option `--source` reads real ERA5 files in place of random values.
- Tuned settings are in `configs/workloads`.
  SFNO-LG uses 8 workers, prefetch 2 and a layout of 1 stripe of 128 MiB.
  STORMER-LG uses 4 workers, prefetch 4 and 2 stripes of 128 MiB.
- Source dataset (ERA5 at 0.25 degrees, 31 TB in the paper): `/p/lustre3/iopp/era5-dataset/era5-lg`, visible from Corona.
  The Tuolumne copy and the tuned copies are gone.
- To change scale, pass the node count, such as `glanced-io run sfno-lg tuned --nodes 64` for 256 GPUs or `--nodes 128` for 512.
- We have no results above 32 nodes.
