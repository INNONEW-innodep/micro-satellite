"""공개SW 커밋 증빙 도구(scripts/make_oss_evidence.py): 장난감 저장소로 수·파일·주소 처리를 확인한다."""

from __future__ import annotations

import csv
import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "make_oss_evidence.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("make_oss_evidence", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _commit(repo: Path, name: str, when: str, subject: str) -> None:
    env = dict(os.environ, GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=f"{name}@example.invalid", GIT_AUTHOR_DATE=when,
               GIT_COMMITTER_NAME=name, GIT_COMMITTER_EMAIL=f"{name}@example.invalid", GIT_COMMITTER_DATE=when)
    (repo / "note.txt").write_text(subject, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "note.txt"], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(repo), "-c", "commit.gpgsign=false", "commit", "-q", "-m", subject],
                   check=True, capture_output=True, env=env)


@pytest.fixture()
def toy_repo(tmp_path):
    repo = tmp_path / "toy"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", "git@github.com:ORG/toy.git"],
                   check=True, capture_output=True)
    _commit(repo, "kim", "2025-12-30T10:00:00+09:00", "첫 커밋")
    _commit(repo, "lee", "2026-01-02T09:00:00+09:00", "둘째, 쉼표가 든 제목")
    _commit(repo, "kim", "2026-01-05T09:00:00+09:00", "셋째")
    return repo


@pytest.mark.parametrize("remote", [
    "git@github.com:ORG/toy.git", "https://github.com/ORG/toy.git", "https://github.com/ORG/toy",
    "ssh://git@github.com/ORG/toy.git\n",
])
def test_web_url_reads_ssh_and_https_remotes(tool, remote):
    assert tool.web_url(remote) == "https://github.com/ORG/toy"


def test_web_url_gives_none_for_other_hosts(tool):
    assert tool.web_url("git@example.invalid:ORG/toy.git") is None


def test_summary_counts_by_year_month_author(tool, toy_repo):
    summary = tool.summarize(tool.read_commits(toy_repo, "HEAD"))

    assert summary["total"] == 3
    assert (summary["first"], summary["last"]) == ("2025-12-30", "2026-01-05")
    assert summary["by_year"] == [("2025", 1), ("2026", 2)]
    assert summary["by_month"] == [("2025-12", 1), ("2026-01", 2)]
    assert summary["by_author"] == [("kim", 2), ("lee", 1)]


def test_main_writes_doc_and_list_without_mail_addresses(tool, toy_repo, capsys):
    out = toy_repo / "docs" / "oss_evidence"
    (out / "screens").mkdir(parents=True)
    (out / "screens" / "01_첫화면.png").write_bytes(b"png")

    assert tool.main(["--repo", str(toy_repo), "--offline", "--today", "2026-01-06"]) == 0

    doc = (out / tool.DOC_NAME).read_text(encoding="utf-8")
    assert "| 전체 커밋 | 3건 |" in doc
    assert "| 2026-01 | 2 |" in doc and "| kim | 2 |" in doc
    assert "https://github.com/ORG/toy/commits/master" in doc
    assert "확인하지 않음" in doc                       # --offline: 공개 여부를 묻지 않았다
    assert "LICENSE 파일이 없다" in doc
    assert "[screens/01_첫화면.png](screens/01_첫화면.png)" in doc
    with (out / tool.CSV_NAME).open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["no", "hash", "date", "author", "subject"]
    assert [r[3] for r in rows[1:]] == ["kim", "lee", "kim"]
    assert rows[2][4] == "둘째, 쉼표가 든 제목"
    assert "@" not in doc and all("@" not in cell for row in rows for cell in row)
    assert "커밋 3건" in capsys.readouterr().out


def test_main_counts_up_to_the_given_ref_and_reports_license_file(tool, toy_repo):
    (toy_repo / "LICENSE").write_text("text", encoding="utf-8")
    subprocess.run(["git", "-C", str(toy_repo), "add", "LICENSE"], check=True, capture_output=True)
    _commit(toy_repo, "lee", "2026-02-01T09:00:00+09:00", "라이선스")

    assert tool.main(["--repo", str(toy_repo), "--offline", "--ref", "HEAD~1"]) == 0
    older = (toy_repo / "docs" / "oss_evidence" / tool.DOC_NAME).read_text(encoding="utf-8")
    assert "| 전체 커밋 | 3건 |" in older and "LICENSE 파일이 없다" in older

    assert tool.main(["--repo", str(toy_repo), "--offline"]) == 0
    newer = (toy_repo / "docs" / "oss_evidence" / tool.DOC_NAME).read_text(encoding="utf-8")
    assert "| 전체 커밋 | 4건 |" in newer and "저장소 맨 위에 `LICENSE`" in newer


def test_main_stops_on_unknown_ref(tool, toy_repo, capsys):
    assert tool.main(["--repo", str(toy_repo), "--offline", "--ref", "no-such-ref"]) == 1
    assert "[오류]" in capsys.readouterr().err
    assert not (toy_repo / "docs" / "oss_evidence").exists()
