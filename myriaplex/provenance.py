"""Where a results record's code came from.

Kept free of torch so text-only scripts can stamp records without loading it.
"""
import os
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            # Only the code paths. Run temp files in the checkout (pod5's
            # v3 to v4 migration leaves tens of thousands of directories)
            # once pushed a full status past the timeout, and the fallback
            # below then stamped a stale clean hash on October's records.
            dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain",
                                    "--", "myriaplex", "benchmarks", "configs",
                                    "scripts"],
                                   capture_output=True, text=True, timeout=60)
            if dirty.returncode == 0:
                return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
            return out.stdout.strip() + "-tree-unknown"
    except Exception:
        pass
    # A stamp says which commit sync.sh last pushed, not what is on disk now:
    # files copied by hand since then leave it unchanged. Say so in the value.
    stamp = os.path.join(ROOT, "COMMIT")
    if os.path.exists(stamp):
        return open(stamp).read().strip() + "-from-stamp"
    return "unknown"
