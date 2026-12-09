"""The reference index and retrieval.

A barcode's reference is the L2 normalised mean of the embeddings of its
enrolled reads. Assignment is the highest scoring reference under cosine
similarity, subject to an abstention threshold on that score.

Nothing here is trained. Adding a barcode means adding rows to an array, which
is the whole argument: barcodes are reference data, not model parameters.

Exact search is used throughout. It is fine below roughly ten thousand
references, and above that HNSW gets added and checked against exact search at
an overlapping vocabulary size rather than assumed to be free.
"""

from __future__ import annotations

import numpy as np


def l2_normalise(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-12)


class ReferenceIndex:
    """Barcode name to reference embedding, with cosine search."""

    def __init__(self, embed_dim: int):
        self.embed_dim = embed_dim
        self.names: list[str] = []
        self._rows: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None
        self.n_enrolled: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.names)

    def enrol(self, name: str, embeddings: np.ndarray) -> None:
        """Add or replace one barcode's reference.

        Normalising the members before averaging keeps a single loud read from
        dominating the centroid, then the mean is normalised again so every
        reference sits on the unit sphere and cosine is a plain dot product.
        """
        e = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        ref = l2_normalise(l2_normalise(e).mean(axis=0))
        if name in self.names:
            self._rows[self.names.index(name)] = ref
        else:
            self.names.append(name)
            self._rows.append(ref)
        self.n_enrolled[name] = int(e.shape[0])
        self._matrix = None

    def save(self, path: str, meta: dict | None = None) -> None:
        """Write the index to disk.

        The paper's claim is that barcodes are reference data rather than model
        parameters. Data that cannot be saved, shared or added to is not
        reference data in any useful sense, so this is part of the claim rather
        than a convenience.

        `meta` records what produced the references: the checkpoint, the reads
        enrolled per barcode, the code version. An index without that is a
        matrix of numbers nobody can trace.
        """
        import json
        # Plain unicode arrays only, so the file loads without pickle. Indexes
        # are distributed alongside checkpoints, and an index that needed
        # pickle to open could run code on whoever opened it.
        names = list(self.names)
        np.savez_compressed(
            path,
            names=np.array(names, dtype=str) if names else np.zeros(0, dtype="<U1"),
            matrix=self.matrix.astype(np.float32),
            embed_dim=np.int32(self.embed_dim),
            n_enrolled=np.array([self.n_enrolled.get(n, 0) for n in names],
                                dtype=np.int64),
            meta=np.array(json.dumps(meta or {}), dtype=str),
            format=np.int32(2),
        )

    @classmethod
    def load(cls, path: str, trust: bool = False) -> "ReferenceIndex":
        """Read an index without unpickling anything.

        Indexes written before version 1.0.0 stored names as object arrays,
        which numpy can only restore through pickle, and opening one is then
        equivalent to running it. Those are refused unless `trust` is set,
        which `myriaplex index upgrade` does for a file you made yourself.
        """
        import json
        try:
            z = np.load(path, allow_pickle=False)
            names = [str(n) for n in z["names"]]
            meta = json.loads(str(z["meta"])) if "meta" in z else {}
        except ValueError as e:
            if "allow_pickle" not in str(e):
                raise
            if not trust:
                raise ValueError(
                    f"{path} is an index in the old format, which needs pickle "
                    f"to open and so could run code. If you built it yourself, "
                    f"convert it once with: myriaplex index upgrade --index "
                    f"{path} --out new.npz") from None
            z = np.load(path, allow_pickle=True)
            names = [str(n) for n in z["names"]]
            meta = json.loads(str(z["meta"])) if "meta" in z else {}
        idx = cls(int(z["embed_dim"]))
        idx.names = names
        m = np.asarray(z["matrix"], dtype=np.float32)
        idx._rows = [m[i] for i in range(m.shape[0])]
        counts = z["n_enrolled"] if "n_enrolled" in z else np.zeros(len(idx.names))
        idx.n_enrolled = {n: int(c) for n, c in zip(idx.names, counts)}
        idx.meta = meta
        if m.shape[0] != len(idx.names):
            raise ValueError(f"index at {path} has {m.shape[0]} rows for "
                             f"{len(idx.names)} names")
        return idx

    def drop(self, name: str) -> None:
        """Remove a barcode. The counterpart to enrol, and the reason a
        vocabulary held in an index can shrink as well as grow."""
        if name not in self.names:
            raise KeyError(name)
        i = self.names.index(name)
        self.names.pop(i)
        self._rows.pop(i)
        self.n_enrolled.pop(name, None)
        self._matrix = None

    @property
    def matrix(self) -> np.ndarray:
        if self._matrix is None:
            self._matrix = (np.stack(self._rows) if self._rows
                            else np.zeros((0, self.embed_dim), dtype=np.float32))
        return self._matrix

    def search(self, queries: np.ndarray, top_k: int = 1):
        """Cosine similarity against every reference. Returns scores and the
        reference indices that produced them, best first."""
        q = l2_normalise(np.asarray(queries, dtype=np.float32))
        sims = q @ self.matrix.T
        k = min(top_k, self.matrix.shape[0])
        idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(sims.shape[0])[:, None]
        order = np.argsort(-sims[rows, idx], axis=1)
        idx = idx[rows, order]
        return sims[rows, idx], idx

    def assign(self, queries: np.ndarray, threshold: float = -1.0):
        """Best reference per query, with anything below `threshold` abstained.

        Abstentions come back as an empty name rather than a wrong one, because
        an unclassified read and a misassigned read are different failures and
        the paper reports them separately.
        """
        scores, idx = self.search(queries, top_k=1)
        best_s, best_i = scores[:, 0], idx[:, 0]
        keep = best_s >= threshold
        names = np.array([self.names[i] for i in best_i], dtype=object)
        names[~keep] = ""
        return names, best_s, keep

    # ---------------------------------------------------------------------

    @classmethod
    def build(cls, embeddings: np.ndarray, labels: np.ndarray,
              names: list[str] | None = None, k: int | None = None,
              seed: int = 0, exclude: np.ndarray | None = None) -> "ReferenceIndex":
        """Build an index from labelled embeddings.

        `k` limits how many reads enrol per barcode, which is the k-shot sweep
        for the enrolment claim. `exclude` masks reads that must not be used as
        references, so a query read never enrols itself.
        """
        rng = np.random.default_rng(seed)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        idx = cls(embeddings.shape[1])
        pool = np.arange(len(labels))
        if exclude is not None:
            pool = pool[~np.asarray(exclude, dtype=bool)]

        for code in np.unique(labels[pool]):
            rows = pool[labels[pool] == code]
            if k is not None and rows.size > k:
                rows = rng.choice(rows, k, replace=False)
            name = names[int(code)] if names is not None else str(int(code))
            idx.enrol(name, embeddings[rows])
        return idx
