#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/models/nanbeige-4.3-33b"
REV=604f4abb0d4ef97550aa76327dfc3953229b9d74
BASE="https://huggingface.co/Nurymanau/Nanbeige4.3-33B-MLX-4bit/resolve/$REV"
FILES="
9e3b127a27647df2c353cc1e5500826f7cdbe8bd15a458e368bba8422e9719cf  added_tokens.json
f5cae96aa0e65a9f2da0570dbd1263f63f5ec71a107dc0fb99c7a76f1d06d7c1  config.json
fa8b09c0d2ab1db7a2736a780586df21b1602f8e02e29fa9feee325bb57d18ee  generation_config.json
ff63ce5da60750d97c018e99dc1dc1212c0d26b1455ef727a3d14e136672b835  model-00001-of-00014.safetensors
279b0dfafad870f4241a40ecb06cd45aba3a3ddcfc35f2a1294c97a537c4ba6f  model-00002-of-00014.safetensors
4ada2a2aa0c7ef268287ed5f6d6e139d02f3533028680310d03e9efefe6b79f5  model-00003-of-00014.safetensors
8768b2da407fc6206b088af0323bd8b41654275bf2fe580eb85f32df19875c1d  model-00004-of-00014.safetensors
b606cd6f1b707b4b6ed49504d92941706fb4c071e9540ea4bd15da51f51ba4cf  model-00005-of-00014.safetensors
7e9d7723ca281184cc84a7d3965057b28f537952143508fc254f82aadfd91edb  model-00006-of-00014.safetensors
443b432a1e3e0d4f8703a4c6dadc4e52d92eda0bf512bbad035810ab25da9bd9  model-00007-of-00014.safetensors
573a3d6d80b251c8fece9a006510253ab7b6d7908a296170e1b3022984ef977f  model-00008-of-00014.safetensors
5438b101a7c6359b60ea800779247574a56889fdc3df5082a3478b1d0efa33d1  model-00009-of-00014.safetensors
d9b869117c80fcd37dc802e65621eca300036a19d22ba9199110a5c5bc0e2cf5  model-00010-of-00014.safetensors
5c94911ed7161fbfa724d97a9d4d6788af30c939f951a584546fd0d8e07aac0d  model-00011-of-00014.safetensors
93d5f2873913ad2469c07b8f1de707e36b951d28ced511e94519004d255bcd4c  model-00012-of-00014.safetensors
3be185de1b2f4360c17988757caf3bb66f37d4918b511138ef4d22b24db3ddb2  model-00013-of-00014.safetensors
833ed9b967b8ea402d07670fccafcf224cc093e88f762e007f8545451043ec86  model-00014-of-00014.safetensors
4d71a3bec82bf8c364082cd587e473695cfb62f2e94440235e298af67b64cb40  model.safetensors.index.json
b718fce2b7a8940ffeddc1e67f3b092cc0d13ac885c63a021528786f8c4cf6c0  special_tokens_map.json
1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f  tokenizer.json
91f4aec9f1fafb9924659bc3d843130bd3b092418327f31a998156aa07aa44b7  tokenizer_config.json
"
usage() {
  cat <<EOF
usage: scripts/download.sh

Downloads Nurymanau/Nanbeige4.3-33B-MLX-4bit at revision $REV (18.7 GB) into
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
