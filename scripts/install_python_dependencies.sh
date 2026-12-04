#!/usr/bin/env bash
set -euo pipefail
python -c 'import sys; assert sys.version_info[:2] == (3,7), sys.version'
python -m pip install 'pip==23.0.1' 'setuptools==59.5.0' 'wheel==0.37.1' 'cython==0.29.36'
python -m pip install -r configs/requirements-rsi.txt
lab_dir="${CONDA_PREFIX:?Activate rsi first}/src/habitat-lab-0.1.7"
if [ ! -d "$lab_dir" ]; then
  mkdir -p "$(dirname "$lab_dir")"
  curl -fL --retry 3 https://github.com/facebookresearch/habitat-lab/archive/refs/tags/v0.1.7.tar.gz -o /tmp/topocompass-habitat-lab.tar.gz
  tar -xzf /tmp/topocompass-habitat-lab.tar.gz -C "$(dirname "$lab_dir")"
fi
python -m pip install --no-deps -e "$lab_dir"
