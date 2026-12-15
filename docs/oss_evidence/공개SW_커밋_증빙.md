# 공개SW 커밋 증빙 (초소형위성 2세부 · 이노뎁)

기준 커밋 `37a1d4f` (2026-12-15) · 만든 날 2026-12-15

수는 모두 저장소의 git 기록에서 센 값이다. 이 문서를 올린 커밋은 세지 않았다.

## 1. 저장소

| 항목 | 값 |
|---|---|
| 주소 | https://github.com/INNONEW-innodep/micro-satellite |
| 공개 여부 | 공개(public). 로그인 없이 열린다 — 2026-12-15 GitHub API 로 확인 |
| 기본 가지 | master |
| 만든 날 | 2024-08-12 |
| 기준 커밋이 GitHub 에 | 올라가 있음(`origin/master` 에 들어 있다) |
| 라이선스 표시 | 없음(저장소 맨 위에 LICENSE 파일이 없다) |

## 2. 커밋 수

| 항목 | 값 |
|---|---|
| 전체 커밋 | 162건 |
| 기간 | 2024-08-12 ~ 2026-12-15 |
| 작성자 | 5명 |

### 연도별

| 연도 | 커밋 |
|---|---:|
| 2024 | 4 |
| 2025 | 33 |
| 2026 | 125 |

### 월별

커밋이 없는 달은 적지 않았다. 과제 연차와 맞출 때는 해당하는 달을 더한다.

| 달 | 커밋 |
|---|---:|
| 2024-08 | 4 |
| 2025-01 | 7 |
| 2025-07 | 1 |
| 2025-08 | 5 |
| 2025-09 | 2 |
| 2025-12 | 18 |
| 2026-08 | 16 |
| 2026-09 | 1 |
| 2026-10 | 22 |
| 2026-11 | 16 |
| 2026-12 | 70 |

### 작성자별

이름은 git 기록에 적힌 그대로다. GitHub 화면의 Contributors 칸은 GitHub 계정에 이어진 전자우편으로 올린 커밋만 계정 이름으로 보여 주므로 이 표와 다르게 보일 수 있다.

| 작성자 | 커밋 |
|---|---:|
| minkyu_choi | 125 |
| 김기창 | 18 |
| jaeyu0447 | 9 |
| junhyeok3038 | 7 |
| 유성재 | 3 |

## 3. 확인하는 방법

- 커밋 목록: https://github.com/INNONEW-innodep/micro-satellite/commits/master
- 기준 커밋: https://github.com/INNONEW-innodep/micro-satellite/commit/37a1d4f488d4d7add2fe82d5416a36835fcc5794
- 기여자 그래프: https://github.com/INNONEW-innodep/micro-satellite/graphs/contributors
- 같은 수를 직접 세기:

  ```bash
  git clone https://github.com/INNONEW-innodep/micro-satellite.git
  git -C micro-satellite rev-list --count 37a1d4f
  ```

## 4. 붙임

- [commits.csv](commits.csv): 커밋 162건 목록(번호, 해시, 날짜, 작성자 이름, 제목)
- [screens/01_저장소_첫화면.png](screens/01_저장소_첫화면.png)
- [screens/02_커밋_목록.png](screens/02_커밋_목록.png)

사진은 로그인하지 않은 브라우저로 찍은 공개 화면이다. 사진 속 커밋 수는 찍은 때의 값이다.

## 5. 다시 만들기

```bash
.venv/bin/python scripts/make_oss_evidence.py
```
