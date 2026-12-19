#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/models/muse-glimmer-1.5-30b"
GGUF="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa"
BASE="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/resolve/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
FILES="
ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91  $GGUF  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d  $BASE  tokenizer.json
31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e  $BASE  config.json
2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9  $BASE  generation_config.json
ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3  $BASE  chat_template.jinja
"
usage() {
  cat <<EOF2
usage: scripts/download.sh

Downloads Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf of
meta-models/Muse-Glimmer-1.5-30B-GGUF (15.7 GB) and the tokenizer, config and
chat template files of meta-models/Muse-Glimmer-1.5-30B, at pinned revisions,
into
$DIR
Files already present with the right sha256 are skipped; partial files are
resumed (curl -C -). Then run: make weights tok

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
