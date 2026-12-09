# Myriaplex

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25014909.svg)](https://doi.org/10.5281/zenodo.25014909)
[![PyPI](https://img.shields.io/pypi/v/myriaplex)](https://pypi.org/project/myriaplex/)

Retrieval-based demultiplexing of raw nanopore signal.

Signal-space demultiplexers in current use are fixed-vocabulary classifiers:
the barcodes live in a trained output layer, so adding one means retraining.
Myriaplex replaces that layer with a learned embedding and a nearest-neighbour
search against a reference index. Barcodes become reference data rather than
model parameters. An index is a small file you can build, inspect, extend and
cut down without touching the encoder, and a read that resembles nothing in it
can be rejected instead of being forced onto the nearest barcode.

It reads Oxford Nanopore's barcoded direct RNA kit, SQK-DRB004-24, and the same
architecture trained on DNA reads the rapid barcoding kit SQK-RBK114-96. There
is no basecalling step, so it runs on small hardware such as a Jetson Orin Nano
or a Raspberry Pi 4B.

This is research code supporting a manuscript. Read
[what it does well, and where it does not](#what-it-does-well-and-where-it-does-not)
before relying on it.

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Trained models](#trained-models)
- [Commands](#commands)
- [Training an encoder for your own barcodes](#training-an-encoder-for-your-own-barcodes)
- [What it does well, and where it does not](#what-it-does-well-and-where-it-does-not)
- [Signal inspector](#signal-inspector)
- [Repository layout](#repository-layout)
- [Citing](#citing)
- [Licence](#licence)

## Install

```
pip install myriaplex
```

Python 3.10 or newer. POD5 support is included. For older formats add an extra:

```
pip install "myriaplex[fast5]"    # fast5, with the VBZ compression plugin
pip install "myriaplex[slow5]"    # slow5 and blow5
```

A CUDA GPU is used when present, then Apple's GPU, then the CPU. Demultiplexing
works on any of them; training an encoder effectively needs a CUDA GPU.

To work from source instead:

```
git clone https://github.com/tansel/Myriaplex.git
cd Myriaplex
pip install -e ".[dev]"
pytest
```

## Quick start

Download a trained encoder and its index for your kit (see
[Trained models](#trained-models)), then point `demux` at a directory of reads:

```
V=v1.0.0
URL=https://github.com/tansel/Myriaplex/releases/download/$V
curl -LO $URL/myriaplex_SQK-RBK114-96_encoder.pt
curl -LO $URL/myriaplex_SQK-RBK114-96_index.npz

myriaplex demux --input pod5_dir/ \
    --checkpoint myriaplex_SQK-RBK114-96_encoder.pt \
    --index myriaplex_SQK-RBK114-96_index.npz \
    --out calls.tsv
```

`calls.tsv` has one line per read:

```
read_id                                 barcode     score
0a1b2c3d-...                            barcode17   0.9731
```

`score` is the cosine similarity between the read's embedding and the barcode's
reference, from -1 to 1. Higher is a closer match.

## Trained models

Attached to each [GitHub release](https://github.com/tansel/Myriaplex/releases).
Each is an encoder checkpoint plus an index built with it; use them as a pair.

| kit | chemistry | barcodes | window, from sample | agreement on a held-out run |
|---|---|---|---|---|
| SQK-DRB004-24 | RNA004 direct RNA | 4 present in the public data | 8,192, 1,000 | 0.99489 |
| SQK-RBK114-96 | R10.4.1 DNA rapid barcoding | 96 | 8,192, 500 | 0.99958 |

Agreement is with Dorado's barcode calls, on 100,000 reads of a sequencing run
that neither the encoder nor the index saw, scored on the released files through
`myriaplex demux`. It is agreement rather than accuracy, because Dorado's calls
are the only per-read label these public datasets carry. The window is recorded
in the index and `demux` uses it automatically.

The SQK-DRB004-24 model knows only the four barcodes present in Oxford
Nanopore's public data. The kit's other twenty barcodes share their design, so
`index add` from a few of their own reads is the intended route, but no public
data carries them and that has not been tested.

## Commands

`myriaplex --help` lists the commands, and every command has its own `--help`.

### `demux`: assign reads

```
myriaplex demux --input DIR --checkpoint ENC.pt --index IDX.npz --out calls.tsv
```

`--input` reads every pod5, fast5, slow5 or blow5 file in the directory.
`--manifest` takes a prebuilt manifest instead (see below).

`--threshold` sets the score below which a read is written as `unclassified`.
The default, -1, assigns every read. Raising it trades reads assigned for
accuracy. A single score threshold is a weak rejector of reads whose barcode is
not in the index; see [rejection](#what-it-does-well-and-where-it-does-not).

### `index`: build, edit and inspect a reference index

```
# Build from labelled reads, taking references only from some runs
myriaplex index build --manifest reads.npz --checkpoint ENC.pt \
    --runs run_A,run_B --max-per-barcode 500 --out IDX.npz

# What is in it, and what it was built from
myriaplex index show --index IDX.npz

# Add a barcode from its own reads. The encoder is not modified.
myriaplex index add --index IDX.npz --manifest new_barcode.npz \
    --checkpoint ENC.pt --name barcode25

# Remove one, writing a new file rather than editing in place
myriaplex index drop --index IDX.npz --name barcode25 --out smaller.npz
```

An index records the checkpoint's SHA-256, and `demux` and `index add` warn if
they are given a different checkpoint: references and reads embedded by
different encoders are not comparable.

Adding a barcode works for barcodes of a design the encoder has seen, such as
the remaining barcodes of a kit it was trained on. A barcode of a genuinely new
design needs a retrained encoder.

Indexes open without pickle, so a downloaded index cannot run code. Indexes
written by versions before 1.0.0 used a format that needs pickle; convert one
you made yourself with `myriaplex index upgrade --index old.npz --out new.npz`.

### Manifests

A manifest is a table of reads with their file, position, sequencing run and,
for training or building an index, their barcode label. Signal stays on disk.
`demux --input` builds one in memory. To build one with labels, give each
source a table mapping read identifiers to barcodes:

```python
from myriaplex.io import build_manifest, load_label_map

labels = load_label_map("labels.tsv", id_col=0, label_col=1)
man, _ = build_manifest([
    {"path": "run_A/*.pod5", "run_id": "run_A", "label_map": labels},
    {"path": "run_B/*.pod5", "run_id": "run_B", "label_map": labels},
])
man.save("reads.npz")
```

Reads missing from the label table are skipped rather than kept unlabelled.

## Training an encoder for your own barcodes

Needed for a barcode design no released encoder has seen. Split by sequencing
run, never by read: an encoder scored on reads from runs it trained on reports
an accuracy it does not have.

```
python benchmarks/p2_encoder/train_encoder.py --manifest reads.npz \
    --n-barcodes 96 --protocol named_runs \
    --runs-train run_A,run_B --runs-val run_C --runs-test run_D \
    --window 8192 --skip 500 --seed 0 --tag mykit
```

`--n-barcodes` must be given: the default configuration trains on four. The
window and skip depend on chemistry, so sweep them on the validation run before
training in earnest; `benchmarks/p7_dna/sweep_window.py` is the sweep used for
the DNA kit. Training writes a checkpoint and a JSON record to `results/`.
Build the index from the training runs with `index build --runs`, and keep the
test run out of it.

## What it does well, and where it does not

Figures are from the accompanying manuscript.

**It reads a kit that no other signal-space tool reads.** On SQK-DRB004-24,
across three seeds, it agrees with Dorado on 0.9945 ± 0.0005 of reads. On the
same reads SeqTagger's RNA004 model reaches 0.2167, WarpDemuX covers two of the
four barcodes and declines almost every read, and DeePlexiCon has no RNA004
model.

**Barcodes can be enrolled without retraining.** With the encoder frozen, one
read per barcode builds an index entry reaching 0.99425 ± 0.00057 agreement,
99.97% of what every available read gives.

**It is not specific to RNA.** Trained from scratch on DNA, the same
architecture reads all 96 barcodes of SQK-RBK114-96 at 0.99937 ± 0.00002
agreement across runs. Dorado already demultiplexes DNA well; what Myriaplex
adds there is the editable index, rejection, and no basecalling step.

**It runs on small hardware.** 99,980 reads per minute on an RTX A4000, 13,584
on a Jetson Orin Nano at 15 W, and 137 on a Raspberry Pi 4B's CPU.

**Rejection needs more than a threshold.** Keeping 95% of reads whose barcode
is in the index, a single score threshold rejects only 5.3% of reads whose
barcode is not. A two-stage rule, which first sets aside a cluster of
unscoreable reads the encoder forms on its own, rejects 79.3% ± 2.7%. The
`--threshold` option is the single-threshold rule; the two-stage rule is in
`benchmarks/p3_index/openset_operating_point.py` and is not yet a command.

**Enrolling a genuinely new barcode design works poorly.** From one example
read a barcode the encoder never trained on reaches 0.163 ± 0.113 against a
floor of 0.042. New designs need retraining.

**Reads carrying two barcodes are the worst case.** On 8.9% of reads the top
two references nearly tie, and accuracy there falls to 0.106 ± 0.018 while
SeqTagger holds 0.771 ± 0.011. Pooling averages two barcodes into one
embedding that sits between two references. Treat a near tie as a rejection.

**On a CPU alone it is slow.** WarpDemuX is 17 times faster on eight desktop
cores and 29.5 times faster on a Raspberry Pi. On a GPU the ordering reverses:
Myriaplex is 1.88 times faster on the Jetson Orin, whose GPU WarpDemuX cannot
use. On barcodes SeqTagger was trained for, SeqTagger is more accurate unless
you are prepared to discard about 15% of reads, and runs 2.78 times faster on
an A4000.

## Signal inspector

A viewer for raw current, in `viewer/`. It shows a read, the analysis window
drawn over it, and how much of the barcode segment that window covers.

[![The signal inspector](https://raw.githubusercontent.com/tansel/Myriaplex/main/viewer/img/inspector_thumb.png)](https://github.com/tansel/Myriaplex/blob/main/viewer/README.md)

The built page is self-contained, with no libraries and no network, so it opens
on a machine that has never seen the data. It draws the whole read with
drag-to-zoom, the current in picoamps or normalised units, and the Gramian
angular field. `viewer/signal_inspector_drb004.html` is a prebuilt page over
RNA004 reads; build one over your own with
`scripts/export_viewer_from_manifest.py`. See
[viewer/README.md](https://github.com/tansel/Myriaplex/blob/main/viewer/README.md).

## Repository layout

```
myriaplex/     the package: io, preprocess, splits, model, losses, index, train, cli
benchmarks/    one directory per experiment in the manuscript
configs/       YAML configurations for training
scripts/       measurement and orchestration
tests/         pytest suite
viewer/        the signal inspector
```

Every experiment writes a JSON record with the commit, configuration, hardware,
seed and per-read predictions, so any reported metric can be recomputed. Splits
are by sequencing run, and `myriaplex/splits.py` is the only place that decides
them.

## Citing

Cite the archived version you used. Version 1.0.0 is
[doi:10.5281/zenodo.25014909](https://doi.org/10.5281/zenodo.25014909);
[doi:10.5281/zenodo.25014908](https://doi.org/10.5281/zenodo.25014908) always
resolves to the newest version. GitHub's "Cite this repository" button reads
`CITATION.cff`. A manuscript describing the method is in preparation.

## Licence

Apache-2.0. See [LICENSE](https://github.com/tansel/Myriaplex/blob/main/LICENSE).
Apache rather than MIT for its explicit patent grant.
