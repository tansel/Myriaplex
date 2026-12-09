#!/usr/bin/env bash
# Finish the WarpDemuX install once python3.12-dev provides Python.h.
#
# WarpDemuX ships a C segmentation extension, so it cannot be installed from
# wheels alone. Everything that does not need root is already staged in
# ~/tools/wdx_venv: torch 2.6+cpu, numpy 1.26.4, cython, setuptools, wheel.
#
# It goes in its own venv on purpose. WarpDemuX pins torch 2.6 while this
# project runs 2.13+cu130, and CPU torch would be the wrong build for our GPU
# work.
set -u
V=~/tools/wdx_venv
W=~/tools/WarpDemuX
exec >>/tmp/wdx_install2.log 2>&1
say() { echo "[$(date -Is)] $*"; }

if [ ! -f /usr/include/python3.12/Python.h ]; then
  say "Python.h still missing. Run: sudo apt install -y python3.12-dev"
  exit 1
fi
say "Python.h present, building"

# --no-build-isolation so the build sees the numpy already in the venv; the
# adapted submodule's setup.py imports numpy at build time without declaring it.
"$V"/bin/pip install --no-build-isolation -e "$W" || { say "!!! warpdemux build failed"; exit 1; }
"$V"/bin/pip install --no-build-isolation -e "$W"/warpdemux/adapted || { say "!!! adapted build failed"; exit 1; }

say "=== verifying ==="
"$V"/bin/python -c "import warpdemux, adapted; print('imports OK')" || { say "!!! import failed"; exit 1; }
"$V"/bin/warpdemux --help > /dev/null 2>&1 && say "CLI OK" || say "!!! CLI missing"

say "=== confirming it is CPU only, which decides how it must be timed ==="
"$V"/bin/python - <<'PY'
import torch, warpdemux, os
print(f"  torch {torch.__version__}, cuda available to it: {torch.cuda.is_available()}")
print(f"  warpdemux at {os.path.dirname(warpdemux.__file__)}")
PY
say "=== available RNA002 models ==="
ls "$W"/DEPRECATED/model_files/*rna002* 2>/dev/null | sed 's|.*/|  |'
say "done"
