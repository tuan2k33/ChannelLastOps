#!/usr/bin/env bash
# PC side: rewrite the ONNX and pack it with the plugin libraries for the Jetson.   cross/pack.sh model.onnx [convert flags, e.g. --no-flat]
# Needs `make -C cross cross SYSROOT=...` first (LIBS=cache/cross/x86_64 packs the x86 build instead, e.g. for a dGPU box).
set -euo pipefail
src=$(realpath "$1"); shift
root=$(cd "$(dirname "$0")/.." && pwd)
libs=${LIBS:-$root/cache/cross/aarch64}
name=$(basename "$src" .onnx)
out=$root/cache/cross/pack/$name
ls "$libs"/libchannellast_plugins.so "$libs"/libchannellast_plugins_static.so >/dev/null
mkdir -p "$out"
(cd "$root" && .venv/bin/python -m channellast convert "$src" "$out/$name.nhwc.onnx" "$@")
cp "$src" "$out/$name.onnx"
cp "$libs"/libchannellast_plugins.so "$libs"/libchannellast_plugins_static.so "$out/"
tar -C "$root/cache/cross/pack" -czf "$root/cache/cross/pack/$name.tar.gz" "$name"
echo "$root/cache/cross/pack/$name.tar.gz -> on the Jetson: tar xzf, cd $name,"
echo "  trtexec --onnx=$name.nhwc.onnx --dynamicPlugins=./libchannellast_plugins.so --saveEngine=$name.nhwc.engine [--shapes=...]"
