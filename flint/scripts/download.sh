#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/models/flint-v1.1"
REV=9f9dcd02462e03e17d9a6c6ecee4885fde852697
BASE="https://huggingface.co/RecursiveSI/flint-v1.1-int4/resolve/$REV"
FILES="
7940f4ffa3275c36caa4a582f845aaad79da11018b3961e8fbcad6ae29733466 chat_template.jinja
9504e3fa6d028ff7b66b0d9d3a6d8a4d126b40e474e3b7fa860385b359ebf4e3 config.json
a499c71895e008abd572558a5ad5904feaed92cf2a3b6e2cb0e9cabf03b96ed3 generation_config.json
052da6ebbfe8ad8a3727fe08612ab327d20772ed03a178ce0079a32d048cfe76 flint-int4.json
be37b302338dda189bc70bfbe902d8faebeb5986d60c1342713439eefc4ca182 special_tokens_map.json
a263cce0b7e2b03f7ee07ce809783ef4b47f160c3f268a4ea1524f638da45b68 tokenizer.json
159ac88217e90ffd0a4a294726048bb302829e82e1958dc85bb203aa79138fbf tokenizer_config.json
143fd6bf4af3217d519476dd648a3c3cd47edcf1ace18ec70aa79ee287fca57b model-00000.safetensors
b41f93884c9ba8bfdb624f167f97836a6b82774c00362e57cca33dc2c378cb22 model-00001.safetensors
36921ed809935db2055c02bd27fe199bbe4b2cb5ad3d493f6a242ac3de433e0d model-00002.safetensors
373deb25308d0b9e57701984f9bebc4a53f82bd1aeabd7488a9caef25f31a9a8 model-00003.safetensors
1ea9ef29de0104e3be6be4af2fc6957fc6ff2acccad5dda80fd1e0287e9db24a model-00004.safetensors
"

usage() {
  cat <<EOF
usage: scripts/download.sh

Downloads RecursiveSI/flint-v1.1-int4 at revision $REV (25.1 GB) into
$DIR
Files already present with the right sha256 are skipped; partial files are
resumed (curl -C -).

  -h, --help  show this help
EOF
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  "") ;;
  *) usage >&2; exit 2 ;;
esac

good() { [ -f "$DIR/$2" ] && [ "$(shasum -a 256 "$DIR/$2" | cut -d' ' -f1)" = "$1" ]; }

mkdir -p "$DIR" || exit 1
fail=0
while read -r sum f; do
  [ -n "$f" ] || continue
  if good "$sum" "$f"; then
    printf 'ok       %s\n' "$f"
    continue
  fi
  curl -fL -C - --retry 3 --progress-bar -o "$DIR/$f" "$BASE/$f"
  if good "$sum" "$f"; then
    printf 'ok       %s\n' "$f"
  else
    printf 'MISSING  %s (sha256 mismatch or download failed; rerun to resume, delete the file to start over)\n' "$f"
    fail=1
  fi
done <<EOF
$FILES
EOF
exit "$fail"
