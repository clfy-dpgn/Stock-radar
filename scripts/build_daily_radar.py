import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUR_PATH = ROOT / "data/radar_tab1.json"
PREV_PATH = ROOT / "data/radar_prev_week.json"
OUT_MD = ROOT / "data/weekly_report.md"

if not CUR_PATH.exists():
    raise FileNotFoundError("data/radar_tab1.json이 없습니다. Daily Radar를 먼저 1회 실행하세요.")

cur = json.loads(CUR_PATH.read_text(encoding="utf-8"))
is_first = not PREV_PATH.exists()
prev = cur if is_first else json.loads(PREV_PATH.read_text(encoding="utf-8"))

s1_c = cur.get("stage1_context", {})
s1_p = prev.get("stage1_context", {})
rb_pct = int(round((s1_c.get("risk_budget") or 0) * 100))

cur_top = {c["ticker"]: c for c in cur.get("top_candidates", [])}
prev_top = {c["ticker"]: c for c in prev.get("top_candidates", [])}
added = sorted(set(cur_top) - set(prev_top))
dropped = sorted(set(prev_top) - set(cur_top))

prev_s2 = {r["ticker"]: r for r in prev.get("stage2_context", {}).get("leaderboard", [])}
s2_moves = [
    f"- **{r['ticker']}({r['sector_kr']})**: {prev_s2[r['ticker']]['status']} → **{r['status']}** (확인 {r['confirm_score']} / 선행 {r['lead_score']})"
    for r in cur.get("stage2_context", {}).get("leaderboard", [])
    if r["ticker"] in prev_s2 and prev_s2[r["ticker"]]["status"] != r["status"]
]

sa_breakout = [c["ticker"] for c in cur.get("top_candidates", []) if c.get("fundamental_tier") in ("S", "A") and c.get("setup_type") == "돌파"]
sa_pullback = [c["ticker"] for c in cur.get("top_candidates", []) if c.get("fundamental_tier") in ("S", "A") and c.get("setup_type") == "눌림"]

note = " *(최초 기준 스냅샷 생성)*" if is_first else ""
md = f"""# 주간 미국 주식 4단계 리포트 ({cur.get('market_breadth', {}).get('as_of_date', '-')}){note}

## 1. Stage 1 거시 레짐
- **{s1_p.get('regime', '-')} ({s1_p.get('score', '-')}점)** → **{s1_c.get('regime', '-')} ({s1_c.get('score', '-')}점)** | 권장 비중: **{rb_pct}%**

## 2. Stage 2 섹터 상태 이동
{chr(10).join(s2_moves) if s2_moves else "- 변동 없음"}

## 3. Top 20 종목 변동 & S/A 셋업 요약
- **신규 진입 ({len(added)}개):** {', '.join(added) if added else '없음'}
- **이탈 ({len(dropped)}개):** {', '.join(dropped) if dropped else '없음'}
- **S/A 돌파 셋업 ({len(sa_breakout)}개):** {', '.join(sa_breakout) if sa_breakout else '없음'}
- **S/A 눌림 셋업 ({len(sa_pullback)}개):** {', '.join(sa_pullback) if sa_pullback else '없음'}
"""

OUT_MD.write_text(md, encoding="utf-8")
PREV_PATH.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")

summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
if summary_file:
    Path(summary_file).write_text(md, encoding="utf-8")
print("[완료] 주간 리포트 생성 완료")
