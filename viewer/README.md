# Signal Inspector

A viewer for raw nanopore current. It shows a read, the analysis window drawn
over it, and how much of the barcode segment that window covers.

![The inspector with the analysis window drawn over the ionic current trace](img/inspector_window.png)

## What it shows

![The full page, with the Gramian angular field and the readout bar](img/inspector_full.png)

**Whole read.** The entire read as an envelope. Drag across it to select a span,
click once to clear. This is the overview: it shows where the adapter sits
relative to a transcript that may be twenty times longer.

**Ionic current.** The selected span at full resolution. The analysis window is
outlined in violet and the barcode segment shaded amber, so their overlap is
visible rather than inferred. The header reports how many samples are on screen
and the units in use.

**Gramian angular field.** The GASF of the visible span, which is the
representation the two-dimensional arm consumes. Scale the signal into [-1, 1],
take phi = arccos(x), then GASF[i][j] = cos(phi_i + phi_j).

**Readout bar.** Cursor position, time, current under the pointer, the visible
span, and the median and MAD of what is shown. The last field is **window vs
segment**, the percentage of the barcode segment the analysis window covers. It
turns red when that number is poor.

## Controls

### Read

| control | what it does |
|---|---|
| Loaded reads | every read baked into the page, labelled by read id, barcode and lab |
| Prev, Next | step through them without touching the dropdown |

### Analysis window

| control | what it does |
|---|---|
| `4000 / 0` | preset: 4,000 sample window starting at 0 |
| `8192 / 1000` | preset: the deployed window |
| Window | window length in samples |
| Skip | how far into the read the window starts |
| Show window | the violet outline |
| Show barcode segment | the amber shading, where the dataset provides segment coordinates |

Window and Skip are live: drag them and the readout bar updates, which is the
fastest way to find a window that covers a segment across several reads.

### Trace

| control | what it does |
|---|---|
| Raw pA | picoamps, as the instrument recorded them |
| MAD | median centred and MAD scaled, which is what the model sees |
| Grid | gridlines on the current plot |
| GAF resolution | downsample size for the angular field, 256 by default. The field is O(K²), so raising this is the one control that will make the page feel slow |
| Reset zoom | back to the whole read |

Comparing Raw pA against MAD is worth doing once on any new chemistry. The
normalisation is computed over the window, so a window that is mostly barcode
puts the barcode into its own scaling.

## Building a page for your own reads

The built page is self-contained: no libraries, no network, no server. Open the
HTML file and it works, including on a machine that has never seen the data.

`signal_inspector_template.html` carries a `/*__DATA__*/` marker where reads are
injected.

```bash
# from any manifest: works for fast5, blow5 and pod5 alike
python3 scripts/export_viewer_from_manifest.py \
    --manifest results/manifest_drb004.npz \
    --per-barcode 6 --samples 12000 \
    --out viewer_reads.json

python3 - <<'PY'
tpl = open("viewer/signal_inspector_template.html").read()
open("viewer/signal_inspector.html", "w").write(
    tpl.replace("/*__DATA__*/", open("viewer_reads.json").read()))
PY
```

The manifest route picks reads by barcode, so the page shows a balanced set
rather than whatever appears first in the file.

Where a dataset ships segment coordinates they are used directly. Pass
`--segment` to compute them instead, using ADAPTed, the adapter and poly(A)
detector WarpDemuX is built on.

## Caveats

**Some releases ship no segmentation table.** The DRB004 release is one.
`signal_inspector_drb004.html` in this directory is a prebuilt page over its
RNA004 reads: the barcode shading is empty and the window vs segment readout
shows 0%. Use `--segment` to fill it.

**Reads are baked in at build time.** This is an inspector, not a browser. It
will not open a POD5 file by itself.

**Page size grows with the reads you include.** A dozen reads at 12,000 samples
each is a few hundred kilobytes. The ceiling is the size of HTML file you are
willing to move around.

**GAF resolution is the one slow control.** The field is O(K²), so raising it
past the default 256 will make redraws visible.
