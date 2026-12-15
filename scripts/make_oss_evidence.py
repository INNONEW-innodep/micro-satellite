#!/usr/bin/env python3
"""공개SW 커밋 증빙 자료를 git 기록에서 만든다.

    .venv/bin/python scripts/make_oss_evidence.py                 # HEAD 기준
    .venv/bin/python scripts/make_oss_evidence.py --ref 37a1d4f   # 특정 커밋 기준
    .venv/bin/python scripts/make_oss_evidence.py --offline       # GitHub 공개 여부 확인을 건너뜀

만드는 파일(`docs/oss_evidence/`):

    공개SW_커밋_증빙.md   저장소 주소 · 공개 여부 · 커밋 수(연도 · 월 · 작성자별) · 확인 방법
    commits.csv           커밋 목록(번호, 해시, 날짜, 작성자 이름, 제목)

- 수는 모두 `git log <기준 커밋>` 에서 센다. 손으로 고친 값은 없다. 커밋이 늘면 다시 돌리면 된다.
- 전자우편 주소는 어디에도 적지 않는다.
- 화면 사진은 이 도구가 찍지 않는다. `docs/oss_evidence/screens/` 에 놓인 PNG 를 붙임 목록에 올리기만 한다.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs" / "oss_evidence"
DOC_NAME = "공개SW_커밋_증빙.md"
CSV_NAME = "commits.csv"
LICENSE_NAMES = ("LICENSE", "LICENCE", "COPYING", "NOTICE")
SEP = "\x1f"


class EvidenceError(Exception):
    pass


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise EvidenceError(f"git {' '.join(args)} 실패: {proc.stderr.strip()}")
    return proc.stdout


def read_commits(repo: Path, ref: str) -> list[dict]:
    """오래된 것부터. 날짜는 작성 시각(작성자 시간대 그대로)."""
    out = git(repo, "log", "--reverse", f"--format=%H{SEP}%aI{SEP}%an{SEP}%s", ref)
    commits = []
    for line in out.splitlines():
        if not line.strip():
            continue
        full, when, author, subject = line.split(SEP, 3)
        commits.append({"hash": full, "date": when, "author": author, "subject": subject})
    if not commits:
        raise EvidenceError(f"{ref} 에 커밋이 없다")
    return commits


def summarize(commits: list[dict]) -> dict:
    return {
        "total": len(commits),
        "first": commits[0]["date"][:10],
        "last": commits[-1]["date"][:10],
        "by_year": sorted(Counter(c["date"][:4] for c in commits).items()),
        "by_month": sorted(Counter(c["date"][:7] for c in commits).items()),
        "by_author": sorted(Counter(c["author"] for c in commits).items(), key=lambda kv: (-kv[1], kv[0])),
    }


def web_url(remote: str) -> str | None:
    """git@github.com:OWNER/REPO.git · https://github.com/OWNER/REPO(.git) → https://github.com/OWNER/REPO"""
    m = re.match(r"^(?:git@github\.com:|ssh://git@github\.com/|https://github\.com/)([^/\s]+)/([^/\s]+?)(?:\.git)?/?$",
                 remote.strip())
    return f"https://github.com/{m.group(1)}/{m.group(2)}" if m else None


def github_facts(url: str, timeout_s: float = 15.0) -> dict | None:
    """로그인 없이 GitHub API 에 물어본다. 답이 오면 그 저장소는 누구에게나 보인다."""
    api = url.replace("https://github.com/", "https://api.github.com/repos/", 1)
    req = urllib.request.Request(api, headers={"Accept": "application/vnd.github+json", "User-Agent": "oss-evidence"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return {
        "public": data.get("private") is False,
        "default_branch": data.get("default_branch"),
        "created": (data.get("created_at") or "")[:10],
        "license": (data.get("license") or {}).get("spdx_id"),
    }


def license_files(repo: Path, ref: str) -> list[str]:
    names = git(repo, "ls-tree", "--name-only", ref).splitlines()
    return [n for n in names if n.upper().split(".")[0] in LICENSE_NAMES]


def pushed(repo: Path, ref: str, branch: str) -> bool | None:
    """기준 커밋이 올린 가지(origin/<branch>)에 들어 있는가. 원격 가지를 모르면 None."""
    known = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", f"refs/remotes/origin/{branch}"],
                           capture_output=True, text=True)
    if known.returncode != 0:
        return None
    inside = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", ref, f"origin/{branch}"],
                            capture_output=True, text=True)
    return inside.returncode == 0


def table(head: tuple[str, str], rows: list[tuple[str, object]]) -> list[str]:
    lines = [f"| {head[0]} | {head[1]} |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return lines


def render(*, title: str, url: str | None, facts: dict | None, summary: dict, base: dict, today: str,
           licenses: list[str], branch: str, is_pushed: bool | None, screens: list[str]) -> str:
    short = base["hash"][:7]
    if facts is None:
        public = "확인하지 않음(이 문서를 만들 때 GitHub 에 묻지 않았거나 답이 없었다)"
        created = summary["first"]
    else:
        public = (f"공개(public). 로그인 없이 열린다 — {today} GitHub API 로 확인" if facts["public"]
                  else "비공개로 답이 왔다")
        created = facts["created"] or summary["first"]
        branch = facts["default_branch"] or branch
    if licenses:
        license_text = "저장소 맨 위에 " + ", ".join(f"`{n}`" for n in licenses)
    else:
        license_text = "없음(저장소 맨 위에 LICENSE 파일이 없다)"
    if facts and facts.get("license"):
        license_text += f" · GitHub 표시 {facts['license']}"
    up = {True: f"올라가 있음(`origin/{branch}` 에 들어 있다)", False: "아직 올리지 않은 커밋이 들어 있다",
          None: "확인하지 않음"}[is_pushed]

    lines = [f"# {title}", "",
             f"기준 커밋 `{short}` ({base['date'][:10]}) · 만든 날 {today}", "",
             "수는 모두 저장소의 git 기록에서 센 값이다. 이 문서를 올린 커밋은 세지 않았다.", "",
             "## 1. 저장소", "", "| 항목 | 값 |", "|---|---|",
             f"| 주소 | {url or '원격 주소를 읽지 못함'} |",
             f"| 공개 여부 | {public} |",
             f"| 기본 가지 | {branch} |",
             f"| 만든 날 | {created} |",
             f"| 기준 커밋이 GitHub 에 | {up} |",
             f"| 라이선스 표시 | {license_text} |", "",
             "## 2. 커밋 수", "", "| 항목 | 값 |", "|---|---|",
             f"| 전체 커밋 | {summary['total']}건 |",
             f"| 기간 | {summary['first']} ~ {summary['last']} |",
             f"| 작성자 | {len(summary['by_author'])}명 |", "",
             "### 연도별", ""]
    lines += table(("연도", "커밋"), summary["by_year"])
    lines += ["", "### 월별", "", "커밋이 없는 달은 적지 않았다. 과제 연차와 맞출 때는 해당하는 달을 더한다.", ""]
    lines += table(("달", "커밋"), summary["by_month"])
    lines += ["", "### 작성자별", "",
              "이름은 git 기록에 적힌 그대로다. GitHub 화면의 Contributors 칸은 GitHub 계정에 이어진 전자우편으로 올린 "
              "커밋만 계정 이름으로 보여 주므로 이 표와 다르게 보일 수 있다.", ""]
    lines += table(("작성자", "커밋"), summary["by_author"])
    lines += ["", "## 3. 확인하는 방법", ""]
    if url:
        lines += [f"- 커밋 목록: {url}/commits/{branch}",
                  f"- 기준 커밋: {url}/commit/{base['hash']}",
                  f"- 기여자 그래프: {url}/graphs/contributors",
                  "- 같은 수를 직접 세기:", "",
                  "  ```bash",
                  f"  git clone {url}.git",
                  f"  git -C {url.rsplit('/', 1)[-1]} rev-list --count {short}",
                  "  ```"]
    else:
        lines += [f"- 저장소에서 `git rev-list --count {short}`"]
    lines += ["", "## 4. 붙임", "",
              f"- [{CSV_NAME}]({CSV_NAME}): 커밋 {summary['total']}건 목록(번호, 해시, 날짜, 작성자 이름, 제목)"]
    lines += [f"- [screens/{name}](screens/{name})" for name in screens]
    if screens:
        lines += ["", "사진은 로그인하지 않은 브라우저로 찍은 공개 화면이다. 사진 속 커밋 수는 찍은 때의 값이다."]
    lines += ["", "## 5. 다시 만들기", "", "```bash", ".venv/bin/python scripts/make_oss_evidence.py", "```", ""]
    return "\n".join(lines)


def write_csv(path: Path, commits: list[dict]) -> None:
    # 엑셀에서 한글이 깨지지 않게 BOM 을 붙인다.
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["no", "hash", "date", "author", "subject"])
        for i, c in enumerate(commits, 1):
            writer.writerow([i, c["hash"], c["date"], c["author"], c["subject"]])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="공개SW 커밋 증빙 자료를 git 기록에서 만든다")
    ap.add_argument("--repo", type=Path, default=ROOT, help="저장소 자리(기본: 이 저장소)")
    ap.add_argument("--ref", default="HEAD", help="기준 커밋(기본: HEAD)")
    ap.add_argument("--out", type=Path, default=None, help="쓸 폴더(기본: <저장소>/docs/oss_evidence)")
    ap.add_argument("--title", default="공개SW 커밋 증빙 (초소형위성 2세부 · 이노뎁)")
    ap.add_argument("--branch", default="master", help="GitHub 에 묻지 못했을 때 쓸 가지 이름")
    ap.add_argument("--offline", action="store_true", help="GitHub 공개 여부 확인을 건너뛴다")
    ap.add_argument("--today", default=None, help="만든 날(기본: 오늘)")
    args = ap.parse_args(argv)

    repo = args.repo.resolve()
    out = (args.out or repo / "docs" / "oss_evidence").resolve()
    try:
        commits = read_commits(repo, args.ref)
        remote = subprocess.run(["git", "-C", str(repo), "remote", "get-url", "origin"],
                                capture_output=True, text=True).stdout
        url = web_url(remote)
        facts = None if (args.offline or not url) else github_facts(url)
        branch = (facts or {}).get("default_branch") or args.branch
        out.mkdir(parents=True, exist_ok=True)
        screens = sorted(p.name for p in (out / "screens").glob("*.png")) if (out / "screens").is_dir() else []
        doc = render(title=args.title, url=url, facts=facts, summary=summarize(commits), base=commits[-1],
                     today=args.today or dt.date.today().isoformat(), licenses=license_files(repo, args.ref),
                     branch=branch, is_pushed=pushed(repo, args.ref, branch), screens=screens)
    except EvidenceError as exc:
        print(f"[오류] {exc}", file=sys.stderr)
        return 1
    write_csv(out / CSV_NAME, commits)
    (out / DOC_NAME).write_text(doc, encoding="utf-8")
    print(f"커밋 {len(commits)}건 · 기준 {commits[-1]['hash'][:7]} · {out / DOC_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
