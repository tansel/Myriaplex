"""Reading raw nanopore signal from slow5, fast5 and pod5.

Two stages. First a scan builds a manifest: one row per read holding where the
read lives and what is known about it, but no signal. Then a reader pulls the
signal for a single read on demand by seeking to it.

Nothing here loads a whole run into memory. The box has 64 GB and the runs are
larger than that, so the manifest is the only thing held in RAM, and it is
stored as numeric codes plus small vocabularies rather than Python strings.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import warnings

import numpy as np

# Appended, never reordered: chem_code stores the position, so inserting
# anywhere but the end would silently relabel every manifest already built.
CHEMISTRIES = ("RNA002", "RNA004", "unknown", "DNA_R10.4.1")

# slow5 ASCII column order, from the header of the files we hold.
S5_READ_ID = 0
S5_DIGITISATION = 2
S5_OFFSET = 3
S5_RANGE = 4
S5_LEN_RAW = 6
S5_RAW_SIGNAL = 7


# --------------------------------------------------------------------------
# pod5 migration copies
# --------------------------------------------------------------------------
#
# Opening a pod5 file older than the library's format makes pod5 migrate its
# tables into `.tmp_pod5_vN_vM_migration_*` directories in the current working
# directory, ignoring TMPDIR. Reader.close() removes them, and so does a normal
# interpreter exit, but dataloader workers end through os._exit and skip both.
# Every worker that touched an old file therefore left its copies in the
# checkout: 666 GB of them on one GPU box by November 2026.
#
# So each process opens pod5 files from a scratch directory of its own, named
# for its pid, and any process sweeps away the directories of pids that have
# died. MYRIAPLEX_POD5_SCRATCH moves the root, for a box whose /tmp is small.

def _pod5_scratch_root() -> str:
    import tempfile
    return os.environ.get("MYRIAPLEX_POD5_SCRATCH") or os.path.join(
        tempfile.gettempdir(), f"myriaplex_pod5_{os.getuid()}")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_pod5_scratch() -> int:
    """Remove the scratch directories of processes that no longer exist."""
    import shutil
    root = _pod5_scratch_root()
    removed = 0
    if not os.path.isdir(root):
        return 0
    for name in os.listdir(root):
        if not name.startswith("pid"):
            continue
        try:
            pid = int(name[3:])
        except ValueError:
            continue
        if pid != os.getpid() and not _pid_alive(pid):
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
            removed += 1
    return removed


_POD5_SCRATCH: dict[int, str] = {}

# The main process exits normally, after its workers, so this catches the last
# epoch's copies. Workers inherit the registration but never run it.
import atexit  # noqa: E402
atexit.register(sweep_pod5_scratch)


def open_pod5(path: str):
    """pod5.Reader for `path`, with any migration copies kept out of the cwd."""
    import pod5

    path = os.path.abspath(path)
    pid = os.getpid()
    scratch = _POD5_SCRATCH.get(pid)
    if scratch is None:
        sweep_pod5_scratch()
        scratch = os.path.join(_pod5_scratch_root(), f"pid{pid}")
        os.makedirs(scratch, exist_ok=True)
        _POD5_SCRATCH[pid] = scratch
    here = os.getcwd()
    os.chdir(scratch)
    try:
        return pod5.Reader(path)
    finally:
        os.chdir(here)


@dataclass
class Manifest:
    """One row per read. Signal stays on disk.

    `locator` means different things per format and is only ever interpreted by
    the reader for that format: a byte offset for slow5, an index into the
    file's read list for fast5 and pod5.
    """

    files: list[str] = field(default_factory=list)
    formats: list[str] = field(default_factory=list)
    barcodes: list[str] = field(default_factory=list)
    runs: list[str] = field(default_factory=list)
    labs: list[str] = field(default_factory=list)

    read_id: np.ndarray = field(default_factory=lambda: np.empty(0, dtype="S48"))
    file_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    locator: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    barcode_code: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    run_code: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int16))
    lab_code: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8))
    chem_code: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8))
    n_samples: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))

    def __len__(self) -> int:
        return int(self.read_id.shape[0])

    @property
    def n_labelled(self) -> int:
        return int((self.barcode_code >= 0).sum())

    def subset(self, idx: np.ndarray) -> "Manifest":
        idx = np.asarray(idx, dtype=np.int64)
        out = Manifest(files=self.files, formats=self.formats,
                       barcodes=self.barcodes, runs=self.runs, labs=self.labs)
        for name in ("read_id", "file_idx", "locator", "barcode_code",
                     "run_code", "lab_code", "chem_code", "n_samples"):
            setattr(out, name, getattr(self, name)[idx])
        return out

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(
            path,
            files=np.array(self.files, dtype=object),
            formats=np.array(self.formats, dtype=object),
            barcodes=np.array(self.barcodes, dtype=object),
            runs=np.array(self.runs, dtype=object),
            labs=np.array(self.labs, dtype=object),
            read_id=self.read_id, file_idx=self.file_idx, locator=self.locator,
            barcode_code=self.barcode_code, run_code=self.run_code,
            lab_code=self.lab_code, chem_code=self.chem_code,
            n_samples=self.n_samples,
        )

    @classmethod
    def load(cls, path: str) -> "Manifest":
        # allow_pickle is required because the manifest stores variable-length
        # strings as object arrays, and numpy can only restore those through
        # pickle. That makes loading equivalent to trusting the file, so load a
        # manifest only from somewhere you control. Unlike checkpoints these are
        # generated locally rather than downloaded, which is why the weaker
        # guarantee is accepted here. Changing it means changing the on-disk
        # format and invalidating every existing manifest.
        z = np.load(path, allow_pickle=True)
        m = cls(files=list(z["files"]), formats=list(z["formats"]),
                barcodes=list(z["barcodes"]), runs=list(z["runs"]),
                labs=list(z["labs"]))
        for name in ("read_id", "file_idx", "locator", "barcode_code",
                     "run_code", "lab_code", "chem_code", "n_samples"):
            setattr(m, name, z[name])
        for problem in m.integrity_problems():
            warnings.warn(f"{path}: {problem}", stacklevel=2)
        return m

    def integrity_problems(self) -> list[str]:
        """Defects a manifest can carry silently. Empty means none found.

        This exists because `scan_blow5`'s fast path recorded n_samples as 0
        for a whole run and nothing noticed for weeks: no code on the training
        path reads the field, so the zeros only surfaced when a length filter
        used them and discarded an entire split. A defect that only appears
        when someone finally trusts the data is worth a warning at load.
        """
        out = []
        n = len(self)
        for name in ("read_id", "file_idx", "locator", "barcode_code",
                     "run_code", "lab_code", "chem_code", "n_samples"):
            col = getattr(self, name)
            if col.size != n:
                out.append(f"column {name} has {col.size} rows, expected {n}")
        if self.n_samples.size == n and n:
            bad = int((self.n_samples <= 0).sum())
            if bad:
                out.append(f"{bad:,} of {n:,} reads have no length recorded "
                           f"(n_samples <= 0). Anything filtering on length "
                           f"must treat these as unknown, not as short reads. "
                           f"scripts/repair_manifest_lengths.py fills them in.")
        if self.file_idx.size == n and n and len(self.files):
            hi = int(self.file_idx.max())
            if hi >= len(self.files):
                out.append(f"file_idx reaches {hi} but only "
                           f"{len(self.files)} files are listed")
        return out

    def summary(self) -> dict:
        return {
            "n_reads": len(self),
            "n_labelled": self.n_labelled,
            "n_barcodes": len(self.barcodes),
            "n_runs": len(self.runs),
            "n_files": len(self.files),
            "chemistries": {CHEMISTRIES[c]: int((self.chem_code == c).sum())
                            for c in np.unique(self.chem_code)},
            "reads_per_run": {self.runs[r]: int((self.run_code == r).sum())
                              for r in np.unique(self.run_code)},
        }


def merge_manifests(parts: list["Manifest"]) -> "Manifest":
    """Concatenate manifests, re-coding their vocabularies onto a shared one.

    Codes are per-manifest, so they cannot be concatenated directly: barcode
    code 3 means different things in two manifests. Names are the stable
    identity, so everything is re-interned by name. Two manifests that name a
    barcode the same way therefore end up sharing the class, which is the
    entire point of putting replicate 1 and replicate 2 in one split.
    """
    out = Manifest()
    files, fmts = _Vocab(), []
    bc, runs, labs = _Vocab(), _Vocab(), _Vocab()
    cols = {k: [] for k in ("read_id", "file_idx", "locator", "barcode_code",
                            "run_code", "lab_code", "chem_code", "n_samples")}

    for m in parts:
        for i in range(len(m)):
            fi = int(m.file_idx[i])
            code = files.code(m.files[fi])
            if len(fmts) <= code:
                fmts.append(m.formats[fi])
            cols["file_idx"].append(code)
            bcode = int(m.barcode_code[i])
            cols["barcode_code"].append(
                bc.code(m.barcodes[bcode]) if bcode >= 0 else -1)
            cols["run_code"].append(runs.code(m.runs[int(m.run_code[i])]))
            cols["lab_code"].append(labs.code(m.labs[int(m.lab_code[i])]))
        cols["read_id"].append(m.read_id)
        cols["locator"].append(m.locator)
        cols["chem_code"].append(m.chem_code)
        cols["n_samples"].append(m.n_samples)

    out.files, out.formats = files.items, fmts
    out.barcodes, out.runs, out.labs = bc.items, runs.items, labs.items
    out.read_id = np.concatenate(cols["read_id"])
    out.locator = np.concatenate(cols["locator"])
    out.chem_code = np.concatenate(cols["chem_code"])
    out.n_samples = np.concatenate(cols["n_samples"])
    out.file_idx = np.array(cols["file_idx"], dtype=np.int32)
    out.barcode_code = np.array(cols["barcode_code"], dtype=np.int32)
    out.run_code = np.array(cols["run_code"], dtype=np.int16)
    out.lab_code = np.array(cols["lab_code"], dtype=np.int8)
    return out


class _Vocab:
    """Interning helper so the manifest stores small integer codes."""

    def __init__(self):
        self.items: list[str] = []
        self._index: dict[str, int] = {}

    def code(self, value: str | None) -> int:
        if value is None:
            return -1
        got = self._index.get(value)
        if got is None:
            got = len(self.items)
            self._index[value] = got
            self.items.append(value)
        return got


# --------------------------------------------------------------------------
# Scanning
# --------------------------------------------------------------------------

def _barcode_from_read_id(read_id: str) -> str | None:
    """Simulated reads carry the truth in the read id, squigulator style:
    `S1_1!BARCODE-162-CATCGCACTCAGACGCTAGT!0!200!+`."""
    if "!" not in read_id:
        return None
    parts = read_id.split("!")
    return parts[1] if len(parts) >= 2 else None


def scan_slow5(path: str, lab: str = "sim", chemistry: str | None = None,
               run_id: str | None = None, max_reads: int | None = None) -> dict:
    """Scan an ASCII slow5 file, recording a byte offset per read.

    Stops cleanly at the first non-ASCII line. One of our files is damaged
    partway through and the point where it stops is reported rather than
    swallowed.
    """
    rows = {"read_id": [], "locator": [], "barcode": [], "n_samples": []}
    header: dict[str, str] = {}
    truncated_at = None
    offset = 0
    with open(path, "rb") as fh:
        for raw in fh:
            here, offset = offset, offset + len(raw)
            if any(b > 127 for b in raw):
                truncated_at = here
                break
            line = raw.decode("ascii")
            if line.startswith("#"):
                continue
            if line.startswith("@"):
                p = line.rstrip("\n").split("\t")
                if len(p) >= 2:
                    header[p[0].lstrip("@")] = p[1]
                continue
            # Only the leading fields are needed here; the signal column is
            # long and is left on disk until the reader asks for it.
            head = line.split("\t", S5_RAW_SIGNAL)
            if len(head) <= S5_LEN_RAW:
                continue
            rid = head[S5_READ_ID]
            try:
                n = int(head[S5_LEN_RAW])
            except ValueError:
                continue
            rows["read_id"].append(rid)
            rows["locator"].append(here)
            rows["barcode"].append(_barcode_from_read_id(rid))
            rows["n_samples"].append(n)
            if max_reads and len(rows["read_id"]) >= max_reads:
                break

    kit = header.get("sequencing_kit", "").lower()
    if chemistry is None:
        chemistry = ("RNA004" if "rna004" in kit else
                     "RNA002" if "rna002" in kit else "unknown")
    if run_id is None:
        run_id = header.get("run_id", os.path.basename(path))
    return {"rows": rows, "chemistry": chemistry, "run_id": run_id, "lab": lab,
            "header": header, "truncated_at_byte": truncated_at,
            "format": "slow5"}


def _import_h5py():
    """h5py plus the VBZ plugin.

    ONT fast5 stores the signal VBZ compressed. Without the plugin registered
    before the read, h5py fails with a confusing message about a missing
    /usr/local/lib/plugin directory rather than about compression.
    """
    try:
        import vbz_h5py_plugin  # noqa: F401
    except ImportError:
        pass
    import h5py

    return h5py


def load_label_map(path: str, id_col: int = 0, label_col: int = 2,
                   prefix: str = "") -> dict[str, str]:
    """Read a `read_id -> barcode` table.

    The DeePlexiCon binned tables are read UUID, sample name, barcode number.
    A barcode number is only unique inside its run, so `prefix` namespaces it
    and stops barcode 11 of one run being confused with barcode 11 of another.
    """
    out: dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) <= max(id_col, label_col):
                continue
            value = p[label_col].strip()
            if value:
                out[p[id_col].strip()] = f"{prefix}{value}"
    return out


def scan_fast5(path: str, lab: str = "crg", chemistry: str | None = None,
               max_reads: int | None = None,
               label_map: dict[str, str] | None = None,
               run_id: str | None = None) -> dict:
    h5py = _import_h5py()

    rows = {"read_id": [], "locator": [], "barcode": [], "n_samples": []}
    seen_run, kit = None, ""
    with h5py.File(path, "r") as h:
        keys = list(h.keys())
        if max_reads:
            keys = keys[:max_reads]
        for i, k in enumerate(keys):
            g = h[k]
            if seen_run is None and "tracking_id" in g:
                seen_run = _attr(g["tracking_id"], "run_id")
                kit = _attr(g.get("context_tags"), "sequencing_kit") or ""
            n = 0
            if "Raw" in g and "Signal" in g["Raw"]:
                n = int(g["Raw"]["Signal"].shape[0])
            rid = k.replace("read_", "")
            rows["read_id"].append(rid)
            rows["locator"].append(i)
            # Unlabelled reads stay in the manifest with barcode None. The
            # splitter drops them unless asked for them, and open-set work in
            # Phase 6 wants them.
            rows["barcode"].append(label_map.get(rid) if label_map else None)
            rows["n_samples"].append(n)
    run_id = run_id or seen_run

    kit = (kit or "").lower()
    if chemistry is None:
        chemistry = ("RNA004" if "rna004" in kit else
                     "RNA002" if "rna002" in kit else "unknown")
    return {"rows": rows, "chemistry": chemistry,
            "run_id": run_id or os.path.basename(path), "lab": lab,
            "header": {"sequencing_kit": kit}, "truncated_at_byte": None,
            "format": "fast5"}


def _attr(group, name: str) -> str | None:
    if group is None or name not in group.attrs:
        return None
    v = group.attrs[name]
    return v.decode() if isinstance(v, bytes) else str(v)


def scan_pod5(path: str, lab: str = "kleist", chemistry: str | None = None,
              barcode: str | None = None, run_id: str | None = None,
              max_reads: int | None = None,
              label_map: dict | None = None) -> dict:
    """Scan a POD5 file.

    `label_map` gives a per-read barcode, which a fixed `barcode` cannot. A
    multiplexed POD5 holds every barcode mixed together, so the label has to
    come per read: ONT's own releases keep the signal in flat files and the
    barcode assignment in the basecall tree. Reads absent from the map are
    skipped rather than recorded unlabelled, because an unlabelled read in a
    manifest built for supervised work is a silent hole rather than a datum.
    """
    rows = {"read_id": [], "locator": [], "barcode": [], "n_samples": []}
    kit, seen_run = "", None
    n_unlabelled = 0
    with open_pod5(path) as rd:
        for i, r in enumerate(rd.reads()):
            if max_reads and len(rows["read_id"]) >= max_reads:
                break
            rid = str(r.read_id)
            if label_map is not None:
                bc = label_map.get(rid)
                if bc is None:
                    n_unlabelled += 1
                    continue
            else:
                bc = barcode
            rows["read_id"].append(rid)
            rows["locator"].append(i)
            rows["barcode"].append(bc)
            rows["n_samples"].append(int(r.num_samples))
            if seen_run is None:
                try:
                    seen_run = r.run_info.acquisition_id
                    kit = (r.run_info.sequencing_kit or "").lower()
                except Exception:
                    pass

    if chemistry is None:
        chemistry = ("RNA004" if "rna004" in kit else
                     "RNA002" if "rna002" in kit else "unknown")
    return {"rows": rows, "chemistry": chemistry,
            "run_id": run_id or seen_run or os.path.basename(path), "lab": lab,
            "header": {"sequencing_kit": kit}, "truncated_at_byte": None,
            "n_unlabelled_skipped": n_unlabelled,
            "format": "pod5"}


def scan_blow5(path: str, lab: str = "garvan", chemistry: str | None = None,
               run_id: str | None = None, max_reads: int | None = None,
               label_map: dict[str, str] | None = None) -> dict:
    """Scan a binary blow5 file with pyslow5.

    Unlike the ASCII path there are no byte offsets to record: pyslow5 fetches
    a read by id through its own index, so the locator is unused and the read
    id is the key.
    """
    import pyslow5

    rows = {"read_id": [], "locator": [], "barcode": [], "n_samples": []}
    kit, seen_run = "", None
    s5 = pyslow5.Open(path, "r")
    try:
        header = s5.get_all_headers() or {}
        if isinstance(header, dict):
            grp = header.get(0, header)
            kit = str(grp.get("sequencing_kit", "") or "").lower()
            seen_run = grp.get("run_id")
        # get_read_ids reads the index only. Walking seq_reads instead would
        # decompress every signal just to learn the ids, which on a 16 GB file
        # is minutes of work for something the index already knows.
        ids = None
        try:
            ids = s5.get_read_ids()
            if isinstance(ids, tuple):
                ids = ids[0]
        except Exception:
            ids = None

        if ids:
            if max_reads:
                ids = ids[:max_reads]
            for i, rid in enumerate(ids):
                rows["read_id"].append(rid)
                rows["locator"].append(i)
                rows["barcode"].append(label_map.get(rid) if label_map else None)
                # The read-id index carries no length, and nothing later fills
                # this in. Zero therefore means "unknown", not "empty read".
                # It stayed wrong for a whole run until a length filter tried
                # to use it, so anything filtering on n_samples must treat a
                # zero as missing rather than as a short read.
                rows["n_samples"].append(0)
        else:
            for i, rec in enumerate(s5.seq_reads()):
                if max_reads and i >= max_reads:
                    break
                rid = rec["read_id"]
                rows["read_id"].append(rid)
                rows["locator"].append(i)
                rows["barcode"].append(label_map.get(rid) if label_map else None)
                rows["n_samples"].append(int(rec["len_raw_signal"]))
    finally:
        s5.close()

    if chemistry is None:
        chemistry = ("RNA004" if "rna004" in kit else
                     "RNA002" if "rna002" in kit else "unknown")
    return {"rows": rows, "chemistry": chemistry,
            "run_id": run_id or seen_run or os.path.basename(path), "lab": lab,
            "header": {"sequencing_kit": kit}, "truncated_at_byte": None,
            "format": "blow5"}


SCANNERS = {".slow5": scan_slow5, ".fast5": scan_fast5, ".pod5": scan_pod5,
            ".blow5": scan_blow5}


def build_manifest(sources: list[dict], verbose: bool = True) -> tuple[Manifest, list[dict]]:
    """Scan a list of sources into one manifest.

    Each source is a dict with a `path` (file or glob) and optional overrides
    for `lab`, `chemistry`, `run_id`, `barcode` and `max_reads`.
    """
    man = Manifest()
    bc_vocab, run_vocab, lab_vocab = _Vocab(), _Vocab(), _Vocab()
    file_vocab = _Vocab()
    reports = []

    rid_all, fidx_all, loc_all = [], [], []
    bc_all, run_all, lab_all, chem_all, n_all = [], [], [], [], []

    for src in sources:
        for path in sorted(glob.glob(src["path"])):
            ext = os.path.splitext(path)[1].lower()
            scanner = SCANNERS.get(ext)
            if scanner is None:
                continue
            kwargs = {k: v for k, v in src.items()
                      if k in ("lab", "chemistry", "run_id", "barcode",
                               "max_reads", "label_map")
                      and k in scanner.__code__.co_varnames}
            rep = scanner(path, **kwargs)
            rows = rep.pop("rows")
            n = len(rows["read_id"])
            if verbose:
                print(f"  scanned {os.path.basename(path)}: {n} reads "
                      f"[{rep['format']} {rep['chemistry']} run={rep['run_id']}]",
                      flush=True)

            fidx = file_vocab.code(path)
            man_format = rep["format"]
            if len(man.formats) <= fidx:
                man.formats.append(man_format)
            rcode = run_vocab.code(rep["run_id"])
            lcode = lab_vocab.code(rep["lab"])
            ccode = CHEMISTRIES.index(rep["chemistry"])

            rid_all.extend(rows["read_id"])
            fidx_all.extend([fidx] * n)
            loc_all.extend(rows["locator"])
            bc_all.extend(bc_vocab.code(b) for b in rows["barcode"])
            run_all.extend([rcode] * n)
            lab_all.extend([lcode] * n)
            chem_all.extend([ccode] * n)
            n_all.extend(rows["n_samples"])

            rep["path"] = path
            rep["n_reads"] = n
            reports.append(rep)

    man.files = file_vocab.items
    man.barcodes = bc_vocab.items
    man.runs = run_vocab.items
    man.labs = lab_vocab.items
    man.read_id = np.array(rid_all, dtype="S48")
    man.file_idx = np.array(fidx_all, dtype=np.int32)
    man.locator = np.array(loc_all, dtype=np.int64)
    man.barcode_code = np.array(bc_all, dtype=np.int32)
    man.run_code = np.array(run_all, dtype=np.int16)
    man.lab_code = np.array(lab_all, dtype=np.int8)
    man.chem_code = np.array(chem_all, dtype=np.int8)
    man.n_samples = np.array(n_all, dtype=np.int32)
    return man, reports


# --------------------------------------------------------------------------
# Reading signal
# --------------------------------------------------------------------------

class SignalReader:
    """Pulls the prefix of one read at a time.

    File handles are opened lazily and kept per instance, so each dataloader
    worker holds its own. `n_samples` caps how much is decoded: only the window
    the model sees is parsed, which matters most for slow5 where the signal is
    stored as comma-separated text.
    """

    def __init__(self, manifest: Manifest):
        self.man = manifest
        self._handles: dict[int, object] = {}
        self._keys: dict[int, list] = {}

    def close(self):
        for h in self._handles.values():
            try:
                h.close()
            except Exception:
                pass
        self._handles.clear()
        self._keys.clear()

    def __del__(self):
        self.close()

    def read(self, i: int, n_samples: int) -> np.ndarray:
        fidx = int(self.man.file_idx[i])
        fmt = self.man.formats[fidx]
        if fidx not in self._handles:
            # Checked here, once per file per worker, because slow5lib
            # segfaults on a path that does not exist rather than returning an
            # error. The worker dies, torch reports "DataLoader worker exited
            # unexpectedly", and nothing in that message mentions the file. A
            # manifest outlives the mount point it was scanned under, so this
            # is a normal thing to hit, not an exotic one.
            path = self.man.files[fidx]
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"manifest references {path}, which does not exist. The "
                    f"volume it was scanned from may be mounted elsewhere. "
                    f"scripts/relocate_manifest.py rewrites path prefixes and "
                    f"verifies every file before saving.")
        if fmt == "slow5":
            return self._read_slow5(fidx, int(self.man.locator[i]), n_samples)
        if fmt == "fast5":
            return self._read_fast5(fidx, int(self.man.locator[i]), n_samples)
        if fmt == "pod5":
            return self._read_pod5(fidx, i, n_samples)
        if fmt == "blow5":
            return self._read_blow5(fidx, i, n_samples)
        raise ValueError(f"unknown format {fmt}")

    def _read_slow5(self, fidx: int, offset: int, n: int) -> np.ndarray:
        fh = self._handles.get(fidx)
        if fh is None:
            fh = open(self.man.files[fidx], "rb")
            self._handles[fidx] = fh
        fh.seek(offset)
        # A record with a 4000 sample window is well under 64 KB of text; read
        # a bounded chunk rather than an unbounded line.
        chunk = fh.read(48 + 6 * n + 4096)
        nl = chunk.find(b"\n")
        if nl != -1:
            chunk = chunk[:nl]
        f = chunk.split(b"\t", S5_RAW_SIGNAL + 1)
        if len(f) <= S5_RAW_SIGNAL:
            return np.zeros(0, dtype=np.float32)
        digit = float(f[S5_DIGITISATION])
        off = float(f[S5_OFFSET])
        rng = float(f[S5_RANGE])
        vals = f[S5_RAW_SIGNAL].split(b",", n)[:n]
        raw = np.fromiter((int(v) for v in vals if v), dtype=np.int32,
                          count=len(vals))
        return ((raw.astype(np.float32) + off) * (rng / digit)).astype(np.float32)

    def _read_fast5(self, fidx: int, pos: int, n: int) -> np.ndarray:
        h5py = _import_h5py()

        fh = self._handles.get(fidx)
        if fh is None:
            fh = h5py.File(self.man.files[fidx], "r")
            self._handles[fidx] = fh
            self._keys[fidx] = list(fh.keys())
        g = fh[self._keys[fidx][pos]]
        raw = g["Raw"]["Signal"][:n].astype(np.float32)
        ch = g["channel_id"]
        digit = float(ch.attrs["digitisation"])
        off = float(ch.attrs["offset"])
        rng = float(ch.attrs["range"])
        return ((raw + off) * (rng / digit)).astype(np.float32)

    def _read_pod5(self, fidx: int, i: int, n: int) -> np.ndarray:
        fh = self._handles.get(fidx)
        if fh is None:
            fh = open_pod5(self.man.files[fidx])
            self._handles[fidx] = fh
        rid = self.man.read_id[i].decode()
        rec = next(fh.reads(selection=[rid]))
        raw = rec.signal[:n].astype(np.float32)
        cal = rec.calibration
        return ((raw + cal.offset) * cal.scale).astype(np.float32)

    def _read_blow5(self, fidx: int, i: int, n: int) -> np.ndarray:
        import pyslow5

        fh = self._handles.get(fidx)
        if fh is None:
            # pyslow5 builds its index on first random access, so opening
            # lazily inside the worker keeps that cost off the parent.
            fh = pyslow5.Open(self.man.files[fidx], "r")
            self._handles[fidx] = fh
        rid = self.man.read_id[i].decode()
        rec = fh.get_read(rid, pA=True)
        if rec is None:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(rec["signal"][:n], dtype=np.float32)


# --------------------------------------------------------------------------
# Torch dataset
# --------------------------------------------------------------------------

def torch_worker_id() -> int:
    try:
        import torch.utils.data as tud
        info = tud.get_worker_info()
        return int(info.id) if info is not None else 0
    except Exception:
        return 0


class WindowDataset:
    """Yields `(signal, mask, barcode_label, run_id, chemistry)` per read.

    The reader is built lazily on first access so that each dataloader worker
    opens its own file handles after forking, rather than inheriting one set
    and fighting over it.
    """

    def __init__(self, manifest: "Manifest", rows: np.ndarray | None = None,
                 window: int = 4000, skip: int = 0, resample: bool = False,
                 norm_ref: tuple[int, int] | None = None,
                 augment_cfg: dict | None = None, seed: int = 0,
                 segment: str | None = None, segment_pad: int = 0):
        self.man = manifest
        self.rows = (np.arange(len(manifest), dtype=np.int64) if rows is None
                     else np.asarray(rows, dtype=np.int64))
        self.window = window
        self.skip = skip
        self.resample = resample
        # (start, stop) of a fixed region whose median and MAD normalise every
        # window, instead of the window normalising itself.
        self.norm_ref = norm_ref
        # Augmentation is training only. An evaluation set must never be
        # distorted, so this stays None unless a training loop sets it.
        self.augment_cfg = augment_cfg or {}
        self.seed = seed
        # Crop each read to its own detected adapter instead of a fixed window.
        #
        # The fixed window is a claim that the barcode sits in the same place in
        # every read. Where it does not, the window either misses part of the
        # barcode or takes in signal after it, and the second is the one that
        # matters: a model can learn the transcript instead of the barcode and
        # the accuracy still looks good. Cropping to the adapter removes that
        # possibility by construction.
        #
        # `segment` names the chemistry whose length bounds to use, or "auto" to
        # take it from the manifest. `segment_pad` keeps a margin either side,
        # since the detector's boundary is approximate.
        self.segment = segment
        self.segment_pad = segment_pad
        self.n_segment_failed = 0
        # The boundary for a given read does not change between epochs, so it is
        # computed once. Without this the cost is paid every epoch for nothing.
        self._seg_cache: dict[int, tuple[int, int] | None] = {}
        self._reader: SignalReader | None = None
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return int(self.rows.size)

    @property
    def reader(self) -> SignalReader:
        if self._reader is None:
            self._reader = SignalReader(self.man)
        return self._reader

    def __getitem__(self, i: int):
        from .preprocess import augment, prepare

        row = int(self.rows[i])
        if self.segment:
            from .segment import segment_adapter, BOUNDS
            # Read past the window so the detector sees the whole adapter even
            # when it runs long.
            probe = self.reader.read(row, max(20000, self.window + self.skip))
            chem = self.segment
            if chem == "auto":
                chem = CHEMISTRIES[int(self.man.chem_code[row])]
            if row in self._seg_cache:
                seg = self._seg_cache[row]
            else:
                seg = segment_adapter(probe, **BOUNDS.get(chem, BOUNDS["RNA002"]))
                self._seg_cache[row] = seg
            if seg is None:
                # Fall back to the fixed window rather than dropping the read,
                # and count it, because a silent fallback would hide how often
                # segmentation fails.
                self.n_segment_failed += 1
                raw = probe[self.skip:self.skip + self.window]
            else:
                a = max(0, seg[0] - self.segment_pad)
                b = min(len(probe), seg[1] + self.segment_pad)
                raw = probe[a:b]
        else:
            need = self.window + self.skip
            if self.norm_ref:
                need = max(need, int(self.norm_ref[1]))
            raw = self.reader.read(row, need)
        if self.augment_cfg:
            if self._rng is None:
                # Seeded per worker so runs stay reproducible without every
                # worker drawing the same distortions.
                info = torch_worker_id()
                self._rng = np.random.default_rng(self.seed * 10007 + info)
            raw = augment(raw, self._rng, **self.augment_cfg)
        # A segmented crop has already had its offset applied, so skip must not
        # be applied twice.
        ref = None
        if self.norm_ref:
            a, b = int(self.norm_ref[0]), int(self.norm_ref[1])
            ref = raw[a:b]
        sig, mask = prepare(raw, window=self.window,
                            skip=0 if self.segment else self.skip,
                            resample=self.resample, ref=ref)
        return {
            "signal": sig,
            "mask": mask,
            "barcode_label": int(self.man.barcode_code[row]),
            "run_id": int(self.man.run_code[row]),
            "chemistry": int(self.man.chem_code[row]),
            "row": row,
        }


def collate(batch: list[dict]):
    """Stack into torch tensors. Signal comes out as (B, 1, T) for a 1D conv."""
    import torch

    sig = torch.from_numpy(np.stack([b["signal"] for b in batch])).unsqueeze(1)
    mask = torch.from_numpy(np.stack([b["mask"] for b in batch]))
    return {
        "signal": sig,
        "mask": mask,
        "barcode_label": torch.tensor([b["barcode_label"] for b in batch],
                                      dtype=torch.long),
        "run_id": torch.tensor([b["run_id"] for b in batch], dtype=torch.long),
        "chemistry": torch.tensor([b["chemistry"] for b in batch], dtype=torch.long),
        "row": torch.tensor([b["row"] for b in batch], dtype=torch.long),
    }


def make_loader(dataset: WindowDataset, batch_size: int = 256,
                num_workers: int = 8, shuffle: bool = True, seed: int = 0,
                prefetch_factor: int = 4):
    import torch
    from torch.utils.data import DataLoader

    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, collate_fn=collate, generator=g,
        pin_memory=True, drop_last=False,
        persistent_workers=bool(num_workers),
        prefetch_factor=prefetch_factor if num_workers else None,
    )


class EpisodeSampler:
    """Batches of N barcodes with k support and q query reads each.

    Yields flat index lists; the training loop splits the first N*k off as
    support. Classes are redrawn every episode, which is the whole point: the
    encoder never gets a fixed class list to memorise.
    """

    def __init__(self, labels: np.ndarray, n_way: int, k_shot: int,
                 n_query: int, episodes: int, seed: int = 0):
        self.labels = np.asarray(labels)
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query
        self.episodes = episodes
        self.rng = np.random.default_rng(seed)
        need = k_shot + n_query
        self.by_class = {}
        for c in np.unique(self.labels):
            rows = np.flatnonzero(self.labels == c)
            if rows.size >= need:
                self.by_class[int(c)] = rows
        if len(self.by_class) < n_way:
            raise ValueError(
                f"only {len(self.by_class)} barcodes have {need} reads, "
                f"need {n_way} for an episode. Lower n_way or k_shot.")
        self.classes = np.array(sorted(self.by_class))

    def __len__(self) -> int:
        return self.episodes

    def __iter__(self):
        for _ in range(self.episodes):
            picked = self.rng.choice(self.classes, self.n_way, replace=False)
            support, query = [], []
            for c in picked:
                rows = self.rng.choice(self.by_class[int(c)],
                                       self.k_shot + self.n_query, replace=False)
                support.extend(rows[: self.k_shot])
                query.extend(rows[self.k_shot:])
            yield list(support) + list(query)
