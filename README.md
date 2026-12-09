# Myriaplex

Retrieval-based demultiplexing of raw nanopore direct RNA signal.

Every signal-space demultiplexer in current use is a fixed-vocabulary
classifier: the barcodes live in a trained output layer, so adding one means
retraining. Myriaplex replaces that layer with a learned embedding and
nearest-neighbour search against a reference index, which makes barcodes
reference data rather than model parameters. An index is a file you can build,
inspect, extend and cut down without touching the encoder.

This is research code supporting a manuscript. It is not a drop-in replacement
for SeqTagger or WarpDemuX, and the section on what it does and does not do
below is worth reading before you try to use it as one.

## Install

```
git clone https://github.com/tansel/Myriaplex.git
cd Myriaplex
pip install .
```

Python 3.10 or newer. A CUDA GPU is optional for demultiplexing and effectively
required for training.

## Usage

The `myriaplex` command has two halves: managing a reference index, and
assigning reads against one.

```
# Build an index from labelled reads and a trained encoder
myriaplex index build --manifest reads.npz --checkpoint enc.pt --out bc.npz

# See what is in an index and where it came from
myriaplex index show --index bc.npz

# Add a barcode without retraining anything
myriaplex index add --index bc.npz --manifest new_barcode.npz \
                    --checkpoint enc.pt --name SCBC-97

# Remove one, writing to a new file rather than editing in place
myriaplex index drop --index bc.npz --name SCBC-97 --out reduced.npz

# Assign reads
myriaplex demux --input pod5_dir --index bc.npz --checkpoint enc.pt \
                --out calls.tsv
```

`demux` writes a read id, a barcode and a score per line. `index show` reports
the checkpoint, window and read counts an index was built from, so a reference
set carries its own provenance.

## What it does well, and where it does not

Measured on 96 RNA002 barcodes with cross-run splits, three seeds.

**Rejecting reads whose barcode is not in the index.** This is the one thing
here that a classifier cannot do at all. A softmax must place every read on some
class, and its confidence compares classes it was trained on rather than
measuring distance to anything. A two-stage rule keeps 95% of in-index reads
while rejecting 79.3% ± 2.6% of out-of-index ones.

**Editing the vocabulary without retraining.** `index add` and `index drop`
work on a file with the encoder frozen.

**Accuracy is competitive, not superior.** SeqTagger leads by 4 to 5 points from
full coverage down to 0.90. Myriaplex leads at 0.75 and 0.50 coverage, because
its score keeps ranking errors after SeqTagger's saturates.

**Speed depends entirely on the hardware.** On an A4000, SeqTagger is 2.78 times
faster on matched reads. On a Jetson Orin we are 1.9 times faster than
WarpDemuX, because we use the GPU and WarpDemuX has no CUDA path. On CPU alone
WarpDemuX is far ahead: 29.5 times on a Raspberry Pi 4B.

**Reads carrying two barcodes are the worst case.** Where the top two references
nearly tie, about 9% of reads, accuracy falls to 0.106 while a basecalling tool
holds 0.771. Attentive pooling averages two barcodes into one embedding sitting
between two references. Treat a near tie as a rejection rather than a
prediction.

**Enrolling a genuinely unseen barcode works, but badly.** One-shot enrolment
reaches 0.163 ± 0.113 against a 0.042 floor, and which barcodes are held out
moves that by a factor of five. Zero-shot enrolment from simulated signal fails
at chance.

## Signal inspector

A viewer for raw current, in `viewer/`. It shows a read, the analysis window
drawn over it, and how much of the barcode segment that window covers.

[![The signal inspector](viewer/img/inspector_thumb.png)](viewer/README.md)

The built page is self-contained, with no libraries and no network, so it can be
opened on a machine that has never seen the data. It draws the whole read as an
envelope with drag-to-zoom, the current trace in picoamps or MAD normalised
units, and the Gramian angular field the two-dimensional arm consumes.

`viewer/signal_inspector_drb004.html` is a prebuilt page over RNA004 reads.
Build one over your own with `scripts/export_viewer_from_manifest.py`, which
works for fast5, blow5 and pod5 alike. See [viewer/README.md](viewer/README.md).

## Layout

```
myriaplex/     the method: io, preprocess, splits, model, losses, index, train, evaluate
benchmarks/    one directory per experiment
configs/       YAML, one per experiment run
scripts/       measurement and orchestration
```

Every experiment writes a JSON record carrying the commit, the config, the
hardware, the seed and the per-read predictions needed to recompute any reported
metric.

## Reproducing

Splits are by sequencing run, and `splits.py` is the only place
that decides this.

Simulated signal is generated single threaded. squigulator with `-t 4` produces
different noise on every run despite `--seed`, so anything generated with
multiple threads cannot be regenerated and has to be kept instead.

Training and data generation take separate seeds, because a single seed driving
both makes the spread across runs impossible to attribute to either.

## Licence

Apache-2.0. See `LICENSE`.

Apache rather than MIT for the explicit patent grant, which matters against
competitors licensed CC BY-NC-ND and CC BY-NC that bar commercial use and grant
no patent rights.
