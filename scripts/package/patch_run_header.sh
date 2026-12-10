#!/usr/bin/env bash
# WATERCAST 패치 — 파일 하나로 실행한다:  bash @KIT@.run [옵션]
#   옵션 없이    이 서버의 설치본을 찾아 패치를 올린다(실패하면 스스로 되돌린다)
#   --check      무엇이 설치돼 있고 무엇을 할지 보기만 한다
#   그 밖의 옵션은 watercast_patch.sh 와 같다(--dir · --all · --install …, --help)
# 이 파일 뒤에 패치 묶음(tar.gz)이 붙어 있다. 실행하면 파일이 깨지지 않았는지 스스로 확인하고, 풀고, watercast_patch.sh 를 돌린다.
# 체크섬을 손으로 확인할 필요가 없다. 풀린 폴더(@KIT@/)에 실행 기록이 남는다.
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
set -u
KIT="@KIT@"; SUM="@SUM@"; SKIP=@SKIP@
ME="${BASH_SOURCE[0]}"
fail() { printf '\033[1;31m  ✘ %s\033[0m\n' "$*" >&2; exit 3; }
[ -r "$ME" ] || fail "이 파일을 읽을 수 없습니다: $ME"
for c in tar tail sha256sum; do command -v "$c" >/dev/null 2>&1 || fail "$c 이(가) 필요합니다"; done
got=$(tail -n +"$SKIP" "$ME" | sha256sum | cut -d' ' -f1)
[ "$got" = "$SUM" ] || fail "패치 파일이 깨졌습니다(옮기는 중에 손상됐거나 끝까지 받지 못함). 다시 받아 주세요: $ME"
here="$(cd "$(dirname "$ME")" && pwd)"
dest=""
for d in "$here" "${HOME:-}" "${TMPDIR:-/tmp}"; do
  [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] || continue
  if tail -n +"$SKIP" "$ME" | tar -xzf - -C "$d" 2>/dev/null; then dest="$d"; break; fi
done
[ -n "$dest" ] || fail "패치를 풀 곳이 없습니다(이 파일이 있는 폴더·홈·임시 폴더에 쓸 수 없거나 디스크가 찼습니다)"
printf '\033[1;34m[patch]\033[0m %s\n' "파일 확인 완료 · 풀린 곳 $dest/$KIT"
export WATERCAST_PATCH_CMD="bash $here/$(basename "$ME")"
exec bash "$dest/$KIT/watercast_patch.sh" "$@"
exit 3
