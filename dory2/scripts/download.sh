#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/models/dory2.0-4b"
GGUF="https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/a08b6fd522cfca5b2a5d63cb075073da944125c9"
BASE="https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/resolve/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
FILES="
9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17  $GGUF  NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7  $BASE  tokenizer.json
10f93eabcb9b1602fbb991d6308e787ce1df28ee9cd7a1c6d1e8c3f338b957bc  $BASE  tokenizer_config.json
7fb26c7c33532b8274c150c00b412e771c2d8cd051cf92dbd269efbda3ee8105  $BASE  config.json
a6bd505cb66d4a5a24150c04d73123c6782e2dcde32288a1f306acdab23ff196  $BASE  generation_config.json
82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc  $BASE  chat_template.jinja
"
NVFP4="https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/resolve/f022d0a377748caa0442ee6b008d2b7f1113a7d2"
NVFP4_FILES="
39875ec0cc6e97bec5ed1a2834010f3366e7f97a02b4a072be1de9a9e7450376  $NVFP4  model-00001-of-00002.safetensors
5a949eb7344ac73695a9db08d4d4e03df40419d15aed66b643b9ad689ae2d1e6  $NVFP4  model-00002-of-00002.safetensors
623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7  $NVFP4  tokenizer.json
10f93eabcb9b1602fbb991d6308e787ce1df28ee9cd7a1c6d1e8c3f338b957bc  $NVFP4  tokenizer_config.json
93cfcca67b13f3275e499d8892f1b913bf2d43e77187f2ea13a78cabd1aa185d  $NVFP4  config.json
8c7e8193733e4555ccb844f43af5aec832ecdd9fec5fb5ab754c1c711d416b48  $NVFP4  quantization_allocation.json
a6bd505cb66d4a5a24150c04d73123c6782e2dcde32288a1f306acdab23ff196  $NVFP4  generation_config.json
82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc  $NVFP4  chat_template.jinja
"
usage() {
  cat <<EOF2
usage: scripts/download.sh [--nvfp4]

Downloads NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf of
nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF (8.2 GB) and the tokenizer, config and
chat template files of nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, at pinned
revisions, into
$DIR
Files already present with the right sha256 are skipped; partial files are
resumed (curl -C -). Then run: make tok

  --nvfp4     download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 instead (two
              safetensors shards, 3.5 GB, with its tokenizer and config files)
              into $DIR-nvfp4
  -h, --help  show this help
EOF2
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --nvfp4) DIR="$DIR-nvfp4"; FILES="$NVFP4_FILES" ;;
  "") ;;
  *) usage >&2; exit 2 ;;
esac

good() { [ -f "$DIR/$2" ] && [ "$(shasum -a 256 "$DIR/$2" | cut -d' ' -f1)" = "$1" ]; }

mkdir -p "$DIR" || exit 1
fail=0
while read -r sum base f; do
  [ -n "$f" ] || continue
  if good "$sum" "$f"; then
    printf 'ok       %s\n' "$f"
    continue
  fi
  curl -fL -C - --retry 3 --progress-bar -o "$DIR/$f" "$base/$f"
  if good "$sum" "$f"; then
    printf 'ok       %s\n' "$f"
  else
    printf 'MISSING  %s (sha256 mismatch or download failed; rerun to resume, delete the file to start over)\n' "$f"
    fail=1
  fi
done <<EOF2
$FILES
EOF2
exit "$fail"
