#!/usr/bin/env python3
"""WBMS v2(2026-12-14 전달판) **기준 폴더**와 ④ 게이트 **이력**을 전달 묶음에서 만든다.

v2 엔진(`BACKEND_WBMS_IMAGE=wbms:v2`)은 가중치·지형을 컨테이너의 고정 자리(`/model`, `/bundle/03_dem`)에서 읽는다.
백엔드는 기준 폴더 하나(`data/wbms_v2/`, `BACKEND_WBMS_V2_REF_DIR`)를 그 자리에 붙이므로, 전달 묶음 두 개
(`BUSAN_bundle_*`, `DCD_bundle_*`)에 흩어진 파일을 아래 꼴로 모아 둔다.

    data/wbms_v2/model/      가중치 3개(.h5) + 모델 정의 3개(.py)
    data/wbms_v2/03_dem/     지형 3장(부산 3 m · 대청 3 m · 대청 Umbra 0.5 m)
    data/wbms_v2/03_mask/    부산 SAR 3-class 마스크(날짜별)

그리고 묶음에 든 수체 지도(② 산출)를 v2 수체 지도 폴더(`data/wbms_runs/wb_v2/`, `BACKEND_WBMS_V2_WB_DIR`)에
복사한다. ④ 게이트 보정은 그 지구의 지난 장면을 이력으로 읽으므로, 이력이 없으면 새 장면 하나만으로는 보정이 나오지 않는다.

    .venv/bin/python scripts/wbms_v2_setup.py --bundles data/incoming/wbms_v2_20261214/bundles
    .venv/bin/python scripts/wbms_v2_setup.py --bundles … --check        # 쓰지 않고 무엇을 할지만 본다
    .venv/bin/python scripts/wbms_v2_setup.py --bundles … --no-history   # 기준 폴더만

- 묶음의 `checksums.md5` · `MODEL_SHA256.txt` 에 적힌 값과 맞는지 확인하고 옮긴다(틀리면 멈춘다).
- 큰 파일은 같은 디스크면 하드링크, 아니면 복사. 수체 지도는 항상 복사(엔진이 `--force` 로 다시 쓸 수 있다).
- 멱등: 이미 같은 크기로 놓인 파일은 건드리지 않는다. 수체 지도는 이미 있으면 덮지 않는다(`--force` 로만).
- 대청 Umbra 마스크는 옮기지 않는다 — 전달 마스크가 사진의 유효 범위 마스크와 화소 단위로 같아, 파이프라인이
  장면마다 만들어 쓴다(Umbra 는 장면마다 격자가 달라 다른 날짜 것을 대신 쓸 수 없다).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REF_DIR = ROOT / "data" / "wbms_v2"
DEFAULT_WB_DIR = ROOT / "data" / "wbms_runs" / "wb_v2"

MODEL_SUFFIXES = (".h5", ".py")
# 묶음 안에서 수체 지도가 놓인 자리(연/날짜 폴더의 윗자리)
WB_DIRS = {
    "BUSAN": ("10_wb",),
    "DCD": ("10_wb/PlanetScope", "10_wb_umbra05", "10_wb_umbra05_0925"),
}
_WB_RE = re.compile(r"^WB_[^_]+_[^_]+_(?P<date>\d{8})T\d{6}$")
_SUM_RE = re.compile(r"^(?P<digest>[0-9a-fA-F]{32}|[0-9a-fA-F]{64})\s+\*?(?P<rel>\S.*)$")


class SetupError(RuntimeError):
    pass


def find_bundle(root: Path, prefix: str) -> Path | None:
    found = sorted(p for p in root.glob(f"{prefix}_bundle_*") if p.is_dir())
    return found[-1] if found else None


def read_sums(bundle: Path) -> dict[str, tuple[str, str]]:
    """묶음의 체크섬 목록 — {상대 경로: (알고리즘, 값)}. sha256 이 있으면 md5 보다 먼저 쓴다."""

    sums: dict[str, tuple[str, str]] = {}
    for name in ("checksums.md5", "MODEL_SHA256.txt"):
        path = bundle / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            found = _SUM_RE.match(line.strip())
            if not found:
                continue
            digest = found.group("digest").lower()
            rel = found.group("rel").strip().lstrip("./")
            sums[rel] = ("sha256" if len(digest) == 64 else "md5", digest)
    return sums


def file_digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan_reference(bundles: dict[str, Path]) -> list[tuple[Path, str, Path]]:
    """기준 폴더에 놓을 것 — (원본, 기준 폴더 안 상대 경로, 원본이 든 묶음)."""

    plan: dict[str, tuple[Path, str, Path]] = {}

    def add(src: Path, rel: str, bundle: Path) -> None:
        old = plan.get(rel)
        if old is not None and old[0].stat().st_size != src.stat().st_size:
            raise SetupError(f"두 묶음의 같은 이름 파일이 서로 다름: {rel} ({old[0]} / {src})")
        plan.setdefault(rel, (src, rel, bundle))

    for bundle in bundles.values():
        for sub in ("02_model", "02_model_umbra"):
            for src in sorted((bundle / sub).glob("*")):
                if src.is_file() and src.suffix in MODEL_SUFFIXES:
                    add(src, f"model/{src.name}", bundle)
        for src in sorted((bundle / "03_dem").glob("*.tif")):
            add(src, f"03_dem/{src.name}", bundle)
        for src in sorted((bundle / "03_mask").glob("*_mask3_utm.tif")):
            add(src, f"03_mask/{src.name}", bundle)
    return list(plan.values())


def plan_history(bundles: dict[str, Path]) -> list[tuple[Path, str]]:
    """수체 지도 폴더에 놓을 것 — (원본, `<연>/<날짜>/<이름>`). 완료 표지가 COMPLETE 인 장면만."""

    plan: list[tuple[Path, str]] = []
    for key, bundle in bundles.items():
        for sub in WB_DIRS.get(key, ()):
            for tif in sorted((bundle / sub).rglob("WB_*.tif")):
                found = _WB_RE.match(tif.stem)
                if not found:
                    continue
                qc = tif.with_name(f"{tif.stem}_qc.json")
                try:
                    status = json.loads(qc.read_text(encoding="utf-8")).get("status")
                except (OSError, ValueError):
                    status = None
                if status != "COMPLETE":
                    continue
                date = found.group("date")
                for src in (tif, tif.with_name(f"{tif.stem}_meta.json"), qc):
                    if src.is_file():
                        plan.append((src, f"{date[:4]}/{date}/{src.name}"))
    return plan


def place(src: Path, dst: Path, *, link: bool, force: bool = False) -> str:
    """원본을 놓는다 — 돌려주는 말: 있음 | 링크 | 복사."""

    if dst.exists():
        if not force and dst.stat().st_size == src.stat().st_size:
            return "있음"
        if not force and not link:
            return "있음"
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(src, dst)
            return "링크"
        except OSError:
            pass
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    return "복사"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WBMS v2 기준 폴더와 ④ 게이트 이력을 전달 묶음에서 만든다")
    parser.add_argument("--bundles", required=True, type=Path, help="BUSAN_bundle_* · DCD_bundle_* 가 풀려 있는 폴더")
    parser.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR, help=f"기준 폴더(기본 {DEFAULT_REF_DIR})")
    parser.add_argument("--wb-dir", type=Path, default=DEFAULT_WB_DIR, help=f"v2 수체 지도 폴더(기본 {DEFAULT_WB_DIR})")
    parser.add_argument("--no-history", action="store_true", help="수체 지도(게이트 이력)는 옮기지 않는다")
    parser.add_argument("--no-verify", action="store_true", help="체크섬 확인을 건너뛴다")
    parser.add_argument("--copy", action="store_true", help="하드링크 대신 항상 복사")
    parser.add_argument("--force", action="store_true", help="이미 있는 수체 지도도 묶음 것으로 덮는다")
    parser.add_argument("--check", action="store_true", help="쓰지 않고 무엇을 할지만 출력")
    args = parser.parse_args(argv)

    root = args.bundles.expanduser().resolve()
    bundles = {key: found for key in ("BUSAN", "DCD") if (found := find_bundle(root, key)) is not None}
    if not bundles:
        print(f"묶음이 없음: {root} 아래에 BUSAN_bundle_* 또는 DCD_bundle_* 폴더가 있어야 한다", file=sys.stderr)
        return 2
    for key in ("BUSAN", "DCD"):
        print(f"묶음 {key}: {bundles[key].name if key in bundles else '없음(건너뜀)'}")

    try:
        ref_plan = plan_reference(bundles)
        wb_plan = [] if args.no_history else plan_history(bundles)
        if not ref_plan:
            raise SetupError("묶음에 모델·지형 파일이 없다(02_model · 03_dem)")

        if not args.no_verify:
            checked = unlisted = 0
            sums = {bundle: read_sums(bundle) for bundle in bundles.values()}
            for src, _rel, bundle in ref_plan:
                listed = sums[bundle].get(src.relative_to(bundle).as_posix())
                if listed is None:
                    unlisted += 1
                    continue
                algo, want = listed
                if file_digest(src, algo) != want:
                    raise SetupError(f"체크섬 불일치({algo}): {src}")
                checked += 1
            print(f"체크섬: 확인 {checked}개 · 목록에 없음 {unlisted}개")

        counts: dict[str, int] = {}
        for src, rel, _bundle in ref_plan:
            word = "예정" if args.check else place(src, args.ref_dir / rel, link=not args.copy)
            counts[word] = counts.get(word, 0) + 1
        print(f"기준 폴더 {args.ref_dir}: " + " · ".join(f"{k} {v}" for k, v in sorted(counts.items())))
        for sub in ("model", "03_dem", "03_mask"):
            names = sorted(rel.split("/", 1)[1] for _s, rel, _b in ref_plan if rel.startswith(sub + "/"))
            print(f"  {sub}/ {len(names)}개: {', '.join(names)}")

        if not args.no_history:
            counts = {}
            for src, rel in wb_plan:
                word = "예정" if args.check else place(src, args.wb_dir / rel, link=False, force=args.force)
                counts[word] = counts.get(word, 0) + 1
            scenes = sorted({Path(rel).name[:-4] for _s, rel in wb_plan if rel.endswith(".tif")})
            print(f"수체 지도 폴더 {args.wb_dir}: 장면 {len(scenes)}장 — " + " · ".join(f"{k} {v}" for k, v in sorted(counts.items())))
            for name in scenes:
                print(f"  {name}")
    except SetupError as exc:
        print(f"멈춤: {exc}", file=sys.stderr)
        return 1

    if not args.check:
        print("끝. 백엔드를 v2 로 켜려면 환경 변수 BACKEND_WBMS_IMAGE=wbms:v2 로 띄운다(기본값은 옛 판 그대로).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
