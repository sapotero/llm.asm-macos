#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/models/hy-mt3-1.8b"
REV=a572655f84438b228263a278e4da57e79c3a3806
BASE="https://huggingface.co/netprojects/Hy-MT3-1.8B-MLX-4bit/resolve/$REV"
FILES="
b7491ec0e9c869dfce20f2176758099bf248d979dd05530ede99deb21698acee  chat_template.jinja
3f660a83f094be53064f62a9dadca6a32e65fc4259a74ab92a241c57522ce289  config.json
726f6353ca88628275c13ecab6e7f337c8573a9aa70776eae0bbd3eed6888035  generation_config.json
f97304e9768fff5052717965f787af81f3336beaabd01d731f20761f4cf6968b  model.safetensors
6026955be1656bf6cf7b9ffd56aac91c88287ba13fbab8b9f140655464b9de4b  model.safetensors.index.json
b475bbef1b0b2fd57dcb865332b546475bd1ede2deb3bb91bafd0c047a8a530a  tokenizer.json
9c8fad86305966b62964ad3f4b56d00fb3234141028a31710ca312ba3e417cd9  tokenizer_config.json
"
usage() {
  cat <<EOF2
usage: scripts/download.sh

Downloads netprojects/Hy-MT3-1.8B-MLX-4bit at revision $REV (1.0 GB) into
$DIR
Files already present with the right sha256 are skipped; partial files are
resumed (curl -C -).

  -h, --help  show this help
EOF2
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
done <<EOF2
$FILES
EOF2
exit "$fail"
