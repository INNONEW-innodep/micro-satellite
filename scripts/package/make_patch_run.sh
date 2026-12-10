#!/usr/bin/env bash
# 패치 묶음(tar.gz)을 파일 하나로 실행되는 .run 으로 감싼다: 머리(patch_run_header.sh) + 묶음.
#   scripts/package/make_patch_run.sh dist/watercast-patch-<버전>-<빌드>.tar.gz [만들 파일]
# 받는 쪽은 `bash <파일>.run` 한 줄이면 된다. 머리가 뒤에 붙은 묶음의 sha256 을 스스로 확인하고 풀어 watercast_patch.sh 를 돌린다.
set -euo pipefail
kit_tar="${1:?패치 묶음 tar.gz 경로}"; out="${2:-${kit_tar%.tar.gz}.run}"
hdr="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patch_run_header.sh"
kit="$(basename "$kit_tar" .tar.gz)"
skip=$(( $(wc -l < "$hdr") + 1 ))
sum=$(sha256sum "$kit_tar" | cut -d' ' -f1)
size=$(stat -c %s "$kit_tar")
sed "s|@KIT@|$kit|g; s|@SUM@|$sum|g; s|@SKIP@|$skip|g; s|@SIZE@|$size|g" "$hdr" > "$out"
cat "$kit_tar" >> "$out"
chmod +x "$out"
