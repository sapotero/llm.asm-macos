#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/models/whisper-large-v3-turbo"
MLX="https://huggingface.co/mlx-community/whisper-large-v3-turbo/resolve/a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
OPENAI="https://huggingface.co/openai/whisper-large-v3-turbo/resolve/41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
FILES="
951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6  $MLX  weights.safetensors
b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379  $MLX  config.json
297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd  $OPENAI  tokenizer.json
e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387  $OPENAI  vocab.json
3c51f66c4c21f9e126970078f11ae77a78c74aee8df606ee9daba86e467108e0  $OPENAI  added_tokens.json
"
usage() {
  cat <<EOF2
usage: scripts/download.sh

Downloads the weights and config.json of mlx-community/whisper-large-v3-turbo
(1.6 GB) and the tokenizer files of openai/whisper-large-v3-turbo, at pinned
revisions, into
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
