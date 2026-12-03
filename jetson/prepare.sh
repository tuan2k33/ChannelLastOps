#!/usr/bin/env bash
# PC side: rewrite the ONNX and pack what the Jetson needs to build the engine.   jetson/prepare.sh model.onnx [convert.py flags...]
set -euo pipefail
src=$1; shift
root=$(cd "$(dirname "$0")/.." && pwd)
name=$(basename "$src" .onnx)
out=$root/cache/jetson/$name
mkdir -p "$out"
"$root/.venv/bin/python" "$root/convert.py" "$src" "$out/$name.nhwc.onnx" "$@"
cp "$src" "$out/$name.onnx"
cp -r "$root/channellast" "$root/jetson/build.py" "$out/"
rm -rf "$out/channellast/__pycache__"
tar -C "$root/cache/jetson" -czf "$root/cache/jetson/$name.tar.gz" "$name"
echo "$root/cache/jetson/$name.tar.gz -> copy to the Jetson, tar xzf, cd $name, python build.py $name.nhwc.onnx --shapes ..."
