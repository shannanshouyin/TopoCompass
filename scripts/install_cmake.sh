#!/usr/bin/env bash
set -euo pipefail
prefix="${CONDA_PREFIX:?Activate rsi first}"
archive=/tmp/topocompass-cmake-3.14.0.tar.gz
curl -fL --retry 3 https://github.com/Kitware/CMake/releases/download/v3.14.0/cmake-3.14.0-Linux-x86_64.tar.gz -o "$archive"
mkdir -p "$prefix/opt"
tar -xzf "$archive" -C "$prefix/opt"
for tool in cmake ctest cpack; do
  ln -sfn "$prefix/opt/cmake-3.14.0-Linux-x86_64/bin/$tool" "$prefix/bin/$tool"
done
cmake --version
