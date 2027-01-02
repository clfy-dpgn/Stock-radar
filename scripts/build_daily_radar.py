import json
import time
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
S3_PATH = ROOT / "data/stage3_latest.parquet"
RADAR_JSON = ROOT / "data/radar_tab1.json"
VIEWER_HTML = ROOT / "templates/radar_viewer.html"
OUT_HTML = ROOT / "index.html"
SECTOR_CACHE = ROOT / "data/sector_cache.json"

SECTORS = {
    "XLK": "정보기술", "XLF": "금융", "XLI": "산업재", "XLY": "경기소비재",
    "XLC": "커뮤니케이션", "XLV": "헬스케어", "XLE": "에너지", "XLB": "소재",
    "XLP": "필수소비재", "XLU": "유틸리티", "XLRE": "부동산",
}
MACRO_TICKERS = ["SPY", "^VIX", "HYG", "IEF"]

# 영문 GICS / yfinance 섹터명 / ETF 티커 -> 한글 섹터명 자동 정규화 맵
SECTOR_ALIAS_TO_KR = {
    **{k.upper(): v for k, v in SECTORS.items()},
    **{v: v for v in SECTORS.values()},
    "INFORMATION TECHNOLOGY": "정보기술",
    "TECHNOLOGY": "정보기술",
    "FINANCIALS": "금융",
    "FINANCIAL SERVICES": "금융",
    "INDUSTRIALS": "산업재",
    "CONSUMER DISCRETIONARY": "경기소비재",
    "CONSUMER CYCLICAL": "경기소비재",
    "COMMUNICATION SERVICES": "커뮤니케이션",
    "TELECOMMUNICATION SERVICES": "커뮤니케이션",
    "HEALTH CARE": "헬스케어",
    "HEALTHCARE": "헬스케어",
    "ENERGY": "에너지",
    "MATERIALS": "소재",
    "BASIC MATERIALS": "소재",
    "CONSUMER STAPLES": "필수소비재",
    "CONSUMER DEFENSIVE": "필수소비재",
    "UTILITIES": "유틸리티",
    "REAL ESTATE": "부동산",
}

# 중립(0.0) 기준, '강한 주도'(1.0) 대비 구간별 상대 비율
STAGE2_RATIO = {
    "강한 주도": 1.0,
    "주도": 0.7,
    "부상": 0.5,
    "선행후보": 0.2,
    "중립": 0.0,
    "둔화": -0.4,
    "약세": -0.8,
}


def safe_round(v, nd=2):
    return round(float(v), nd) if pd.notna(v) and np.isfinite(v) else None


def assign_s3_tier(score):
    if score is None or pd.isna(score):
        return "UNRATED"
    s = float(score)
    if s >= 95.0:
        return "S"
    if s >= 80.0:
        return "A"
    if s >= 60.0:
        return "B"
    if s >= 40.0:
        return "C"
    if s >= 20.0:
        return "D"
    return "F"


def _resolve_sector_kr(info: dict) -> str:
    """stage3_latest.parquet의 섹터 컬럼(한글/영문/ETF)을 한글 섹터명으로 통일."""
    for key in ("sector_kr", "sector", "gics_sector", "sector_etf"):
        val = info.get(key)
        if val is not None and pd.notna(val):
            raw = str(val).strip()
            if not raw:
                continue
            mapped = SECTOR_ALIAS_TO_KR.get(raw) or SECTOR_ALIAS_TO_KR.get(raw.upper())
            if mapped:
                return mapped
            return raw
    return "기타"


def load_sector_map(tickers: list[str]) -> dict:
    """data/sector_cache.json에서 섹터를 읽고, 없는 티커만 자동 보충 후 저장."""
    cache = {}
    if SECTOR_CACHE.exists():
        try:
            cache = json.loads(SECTOR_CACHE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    missing = [t for t in tickers if t not in cache or cache[t] == "기타"]
    if not missing:
        return cache

    # 1) 위키피디아 S&P 500 테이블에서 일괄 매핑
    try:
        from bs4 import BeautifulSoup

        req = urllib.request.Request(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")
        table = soup.find("table", {"id": "constituents"})
        if table:
            for tr in table.find_all("tr")[1:]:
                tds = tr.find_all("td")
                if len(tds) >= 3:
                    sym = tds[0].get_text(strip=True).replace(".", "-")
                    sec_en = tds[2].get_text(strip=True)
                    sec_kr = SECTOR_ALIAS_TO_KR.get(sec_en.upper())
                    if sec_kr:
                        cache[sym] = sec_kr
    except Exception:
        pass

    # 2) 여전히 남은 티커만 yfinance로 보충
    still_missing = [t for t in tickers if t not in cache or cache[t] == "기타"]
    for t in still_missing:
        try:
            sec_en = (yf.Ticker(t).info or {}).get("sector", "")
            sec_kr = SECTOR_ALIAS_TO_KR.get(str(sec_en).strip().upper())
            if sec_kr:
                cache[t] = sec_kr
        except Exception:
            continue

    SECTOR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    SECTOR_CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return cache


# ---------------------------------------------------------
# 0. 거시 + 11개 섹터 통합 1회 다운로드
# ---------------------------------------------------------
def fetch_macro_and_sectors():
    all_tickers = MACRO_TICKERS + list(SECTORS.keys())
    last_missing = []

    for attempt in range(3):
        raw = yf.download(
            all_tickers,
            period="2y",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,  # SQLite 'database is locked' 방지
        )
        closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        closes = closes.ffill().dropna(how="all")
        closes.index = pd.to_datetime(closes.index).tz_localize(None)
        last_missing = [
            t for t in all_tickers
            if t not in closes.columns or closes[t].dropna().empty
        ]
        if not last_missing:
            return closes
        time.sleep(2 * (attempt + 1))

    raise RuntimeError(f"거시/섹터 필수 티커 수집 실패: {last_missing}")


# ---------------------------------------------------------
# 1. Stage 1 (거시 레짐 + 8단계)
# ---------------------------------------------------------
def run_stage1(closes: pd.DataFrame):
    sub = closes[MACRO_TICKERS].dropna()
    if len(sub) < 210:
        raise RuntimeError(f"Stage 1 데이터 부족: {len(sub)}일")
    spy, vix, hyg, ief = sub["SPY"], sub["^VIX"], sub["HYG"], sub["IEF"]
    as_of = str(sub.index[-1].date())

    ma50, ma200 = float(spy.rolling(50).mean().iloc[-1]), float(spy.rolling(200).mean().iloc[-1])
    c_spy, c_vix = float(spy.iloc[-1]), float(vix.iloc[-1])
    ret_63 = float(spy.iloc[-1] / spy.iloc[-64] - 1.0)
    credit = hyg / ief
    credit_ok = float(credit.iloc[-1]) > float(credit.rolling(50).mean().iloc[-1])

    score = 0.0
    score += 25.0 if c_spy > ma200 else 0.0
    score += 20.0 if c_spy > ma50 else 0.0
    score += 15.0 if ma50 > ma200 else 0.0
    score += 15.0 if credit_ok else 0.0
    score += float(np.clip((25.0 - c_vix) / 13.0 * 15.0, 0.0, 15.0))
    score += float(np.clip((ret_63 + 0.05) / 0.15 * 10.0, 0.0, 10.0))
    score = round(float(np.clip(score, 0.0, 100.0)), 2)

    hard_cap = "NONE"
    if c_vix >= 35.0:
        hard_cap = "VIX_EXTREME"
        score = min(score, 20.0)
    elif c_vix >= 28.0:
        hard_cap = "VIX_STRESS"
        score = min(score, 40.0)

    if score >= 80:
        regime, sub_r, rb = "EXPANSION", "EXP_SURGE", 1.0
    elif score >= 60:
        regime, sub_r, rb = "EXPANSION", "EXP_HEALTHY", 1.0
    elif score >= 50:
        regime, sub_r, rb = "SLOWDOWN", ("SLOW_CAP" if hard_cap != "NONE" else "SLOW_DRIFT"), 0.75
    elif score >= 40:
        regime, sub_r, rb = "SLOWDOWN", "SLOW_DRIFT", 0.65
    elif score >= 25:
        regime, sub_r, rb = "STRESS", ("STR_CAP" if hard_cap != "NONE" else "STR_HEAVY"), 0.40
    elif score >= 15:
        regime, sub_r, rb = "CRISIS", "CRI_SHOCK", 0.20
    else:
        regime, sub_r, rb = "CRISIS", "CRI_EXTREME", 0.0

    return {
        "as_of_date": as_of,
        "regime": regime,
        "sub_regime": sub_r,
        "score": score,
        "hard_cap": hard_cap,
        "risk_budget": rb,
    }, spy


# ---------------------------------------------------------
# 2. Stage 2 V2 (11개 섹터 확인/선행 100점 + 6단계)
# ---------------------------------------------------------
def run_stage2(closes: pd.DataFrame):
    cols = ["SPY"] + list(SECTORS.keys())
    sec_df = closes[cols].dropna()
    if len(sec_df) < 220:
        raise RuntimeError(f"Stage 2 데이터 부족: {len(sec_df)}일")

    def calc(df_c, idx):
        sub = df_c.iloc[: idx + 1]
        spy = sub["SPY"]
        pct = lambda s, n: float(s.iloc[-1] / s.iloc[-1 - n] - 1.0)
        rows = []
        for t, name in SECTORS.items():
            s = sub[t]
            rel = s / spy
            rows.append({
                "ticker": t,
                "sector_kr": name,
                "rs_1w": pct(s, 5) - pct(spy, 5),
                "rs_1m": pct(s, 21) - pct(spy, 21),
                "rs_3m": pct(s, 63) - pct(spy, 63),
                "rs_6m": pct(s, 126) - pct(spy, 126),
                "rel_ma50": float(rel.iloc[-1] / rel.rolling(50).mean().iloc[-1] - 1.0),
                "rel_ma200": float(rel.iloc[-1] / rel.rolling(200).mean().iloc[-1] - 1.0),
                "rs_accel": float(
                    ((s.iloc[-1] / s.iloc[-21] - 1) - (spy.iloc[-1] / spy.iloc[-21] - 1))
                    - ((s.iloc[-21] / s.iloc[-41] - 1) - (spy.iloc[-21] / spy.iloc[-41] - 1))
                ),
            })
        df = pd.DataFrame(rows)
        n = len(df)
        rp = lambda col, w: np.where(df[col] > 0, w * (n - df[col].rank(ascending=False, method="min")) / (n - 1), 0.0)
        mp = lambda col, cap, w: np.clip(df[col] / cap * w, 0.0, w)
        df["confirm_score"] = np.round(
            mp("rs_1m", 0.05, 10) + rp("rs_1m", 10) + mp("rs_3m", 0.10, 15) + rp("rs_3m", 10)
            + mp("rs_6m", 0.15, 15) + rp("rs_6m", 5) + mp("rel_ma50", 0.05, 10) + rp("rel_ma50", 5)
            + mp("rel_ma200", 0.10, 15) + rp("rel_ma200", 5)
        ).astype(int)
        df["lead_score"] = np.round(
            mp("rs_1w", 0.03, 15) + rp("rs_1w", 15) + mp("rs_1m", 0.05, 15) + rp("rs_1m", 10)
            + mp("rel_ma50", 0.03, 10) + rp("rel_ma50", 10) + mp("rs_accel", 0.04, 15) + rp("rs_accel", 10)
        ).astype(int)
        df["rs_1w_rank"] = df["rs_1w"].rank(ascending=False, method="min").astype(int)
        return df

    as_of = str(sec_df.index[-1].date())
    cur = calc(sec_df, len(sec_df) - 1)
    prev2w = calc(sec_df, len(sec_df) - 11)[["ticker", "lead_score"]].rename(columns={"lead_score": "lead_2w"})
    cur = cur.merge(prev2w, on="ticker", how="left")

    def _num(row, key, default=0.0):
        val = row[key] if key in row.index else default
        if val is None or pd.isna(val):
            return float(default)
        return float(val)

    def judge(r):
        rs_1m = _num(r, "rs_1m")
        rs_3m = _num(r, "rs_3m")
        rs_6m = _num(r, "rs_6m")
        rel_50 = _num(r, "rel_ma50")
        rel_200 = _num(r, "rel_ma200")
        rs_accel = _num(r, "rs_accel")
        rs_1w_rank = _num(r, "rs_1w_rank", default=999.0)
        confirm = _num(r, "confirm_score")
        lead = _num(r, "lead_score")

        l_all = (rs_1m > 0) and (rs_3m > 0) and (rs_6m > 0) and (rel_50 > 0) and (rel_200 > 0)
        l_any = (rs_6m > 0) or (rel_200 > 0)
        trend_core = (rs_3m > 0) and (rel_50 > 0) and l_any

        # 1) 선행 포착
        if lead >= 55 and rs_1m > 0 and (rs_1w_rank <= 3 or rs_accel > 0.005):
            return "부상"
        if lead >= 45 and rs_1m > 0 and (rel_50 > 0 or rs_1w_rank <= 4):
            return "선행후보"

        # 2) 주도 확정
        if confirm >= 75 and l_all:
            return "강한 주도"
        if confirm >= 65 and trend_core and rs_1m > -0.01:
            return "주도"

        # 3) 진짜 둔화
        if confirm >= 60 and rs_1m <= 0 and rs_accel < -0.025:
            return "둔화"

        # 4) 약세 / 중립
        if confirm < 30 and rs_1m < 0 and rs_3m < 0:
            return "약세"
        return "중립"

    cur["status"] = cur.apply(judge, axis=1)
    cur = cur.sort_values(["confirm_score", "lead_score"], ascending=[False, False]).reset_index(drop=True)
    return {
        "as_of_date": as_of,
        "leaderboard": [
            {
                "ticker": r["ticker"],
                "sector_kr": r["sector_kr"],
                "status": r["status"],
                "confirm_score": int(_num(r, "confirm_score")),
                "lead_score": int(_num(r, "lead_score")),
            }
            for _, r in cur.iterrows()
        ],
    }


# ---------------------------------------------------------
# 2.5. Stage 2 + 3 + 4 통합 스코어링 (동적 절반 가중치)
# ---------------------------------------------------------
def evaluate_stage2_3_4(
    df: pd.DataFrame,
    sector_status_map: dict,
    s3_col: str = "fundamental_score",
    s4_col: str = "stage4_score",
    sector_col: str = "sector_kr",
    grade_col: str = "fundamental_tier",
    w_s3: float = 0.55,
    w_s4: float = 0.45,
    candidate_top_n: int = 30,
    spread_ratio: float = 0.5,
    bonus_bounds: tuple = (6.0, 15.0),
    same_sector_penalty: float = 1.5,
) -> pd.DataFrame:
    """
    Stage 2(섹터) + Stage 3(재무) + Stage 4(타이밍) 통합 평가 함수.
    - 매수 후보군(S/A 등급 또는 상위 N개)의 base_score 분포 폭(P90 - P10) 측정
    - 분포 폭의 절반(spread_ratio=0.5)을 '강한 주도 ~ 중립' 점수 차로 동적 적용
    """
    out = df.copy()
    if out.empty:
        return out

    # 1) Stage 3 + Stage 4 기본 점수
    s3 = pd.to_numeric(out[s3_col], errors="coerce").fillna(0.0)
    s4 = pd.to_numeric(out[s4_col], errors="coerce").fillna(0.0)
    out["base_score"] = (w_s3 * s3 + w_s4 * s4).round(2)

    # 2) 매수 후보군 추출 및 분포 폭(P90 - P10) 계산
    if grade_col in out.columns:
        cand = out[out[grade_col].isin(["S", "A"])]
    else:
        cand = out.nlargest(candidate_top_n, "base_score")

    if len(cand) < 5:
        cand = out.nlargest(min(candidate_top_n, len(out)), "base_score")

    if len(cand) >= 2:
        p90 = float(np.percentile(cand["base_score"], 90))
        p10 = float(np.percentile(cand["base_score"], 10))
        raw_spread = max(p90 - p10, 0.0)
    else:
        raw_spread = 20.0

    min_b, max_b = bonus_bounds
    strong_lead_bonus = float(np.clip(raw_spread * spread_ratio, min_b, max_b))

    # 3) Stage 2 섹터 상태 매핑 및 가산/감점
    out["sector_status"] = out[sector_col].map(sector_status_map).fillna("중립")
    out["s2_bonus"] = (
        out["sector_status"]
        .map(STAGE2_RATIO)
        .fillna(0.0)
        .mul(strong_lead_bonus)
        .round(2)
    )

    # 4) 1차 통합 점수 산출 및 정렬 (추세 통과 종목 우선)
    out["pre_final_score"] = (out["base_score"] + out["s2_bonus"]).round(2)
    sort_cols = ["trend_ok", "pre_final_score", "base_score"] if "trend_ok" in out.columns else ["pre_final_score", "base_score"]
    out = out.sort_values(sort_cols, ascending=[False] * len(sort_cols)).reset_index(drop=True)

    # 5) 동일 섹터 쏠림 완화 (같은 섹터 2번째 종목부터 순차 감점, '기타' 제외)
    if same_sector_penalty > 0:
        out["sector_rank"] = out.groupby(sector_col).cumcount()
        out["diversity_penalty"] = np.where(
            out[sector_col] == "기타",
            0.0,
            (out["sector_rank"] * same_sector_penalty).round(2),
        )
        out["final_score"] = (out["pre_final_score"] - out["diversity_penalty"]).round(2)
        final_sort = ["trend_ok", "final_score", "base_score"] if "trend_ok" in out.columns else ["final_score", "base_score"]
        out = out.sort_values(final_sort, ascending=[False] * len(final_sort)).reset_index(drop=True)
    else:
        out["diversity_penalty"] = 0.0
        out["final_score"] = out["pre_final_score"]

    out.attrs["candidate_spread"] = round(raw_spread, 2)
    out.attrs["strong_lead_bonus"] = round(strong_lead_bonus, 2)
    return out


# ---------------------------------------------------------
# 3. Stage 3 + Stage 4 (498종목 100점 + 2거부권 + 공시지연 경고)
# ---------------------------------------------------------
def run_stage3_4(spy_series: pd.Series, sector_status_map: dict):
    s3 = pd.read_parquet(S3_PATH)
    s3["date"] = pd.to_datetime(s3["date"])
    s3 = s3.dropna(subset=["ticker"]).drop_duplicates(subset=["ticker"], keep="last")
    tickers = s3["ticker"].astype(str).unique().tolist()
    s3_map = s3.set_index("ticker").to_dict("index")
    sector_cache = load_sector_map(tickers)

    frames = []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i : i + 100]
        raw = yf.download(
            chunk, period="18mo", interval="1d", auto_adjust=True,
            group_by="ticker", progress=False, threads=True,
        )
        if raw.empty:
            continue
        is_multi = isinstance(raw.columns, pd.MultiIndex)
        for t in chunk:
            try:
                sub = raw[t] if (is_multi and t in raw.columns.get_level_values(0)) else (raw if not is_multi else None)
                if sub is None or "Close" not in sub.columns:
                    continue
                sub = sub.dropna(subset=["Close"]).copy()
                if len(sub) >= 60:
                    sub["ticker"] = t
                    frames.append(sub)
            except Exception:
                continue
        if i + 100 < len(tickers):
            time.sleep(1.5)

    if len(frames) < 300:
        raise RuntimeError(f"종목 수집 부족 ({len(frames)}개) — 배포 중단")

    as_of_dt = max(pd.to_datetime(f.index[-1]).tz_localize(None) for f in frames)
    rows = []

    for g in frames:
        g.index = pd.to_datetime(g.index).tz_localize(None)
        t = g["ticker"].iloc[-1]
        close = g["Close"].astype(float)
        high = g["High"].astype(float) if "High" in g.columns else close
        low = g["Low"].astype(float) if "Low" in g.columns else close
        vol = g["Volume"].astype(float) if "Volume" in g.columns else pd.Series(0.0, index=g.index)

        n, c = len(close), float(close.iloc[-1])
        ret_1d = float(close.pct_change(1).iloc[-1]) if n >= 2 else np.nan
        ret_20d = float(close.pct_change(20).iloc[-1]) if n >= 21 else np.nan

        ma20, ma50, ma200 = close.rolling(20).mean(), close.rolling(50).mean(), close.rolling(200).mean()
        m20, m50, m200 = float(ma20.iloc[-1]), float(ma50.iloc[-1]), float(ma200.iloc[-1])
        m20_5 = float(ma20.iloc[-6]) if n >= 26 else np.nan
        trend_ok = bool(pd.notna(m50) and pd.notna(m200) and c > m50 > m200)

        tr = pd.concat([(high - low).abs(), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        atr = float(tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().iloc[-1])
        atr = atr if (pd.notna(atr) and atr > 0) else c * 0.02

        aligned_spy = spy_series.reindex(g.index).ffill().values
        rs = pd.Series(close.values / np.where(aligned_spy > 0, aligned_spy, np.nan))
        rs_ma20 = rs.rolling(20).mean()

        # 축1: 추세 & 상대강도 (30)
        ax1 = (8.0 if pd.notna(m50) and c > m50 else 0.0) + (7.0 if pd.notna(m50) and pd.notna(m200) and m50 > m200 else 0.0)
        ax1 += 7.0 if (pd.notna(m20) and pd.notna(m20_5) and c > m20 and m20 > m20_5) else (3.0 if pd.notna(m20) and c > m20 else 0.0)
        ax1 += 8.0 if (pd.notna(rs.iloc[-1]) and pd.notna(rs_ma20.iloc[-1]) and rs.iloc[-1] > rs_ma20.iloc[-1]) else 0.0

        # 축2: 변동성 압축 & 위치 (25)
        bbw = (4 * close.rolling(20).std()) / ma20
        ax2 = 10.0 if (pd.notna(bbw.iloc[-1]) and pd.notna(bbw.rolling(50).mean().iloc[-1]) and bbw.iloc[-1] < bbw.rolling(50).mean().iloc[-1]) else 4.0
        high_52w = float(high.tail(252).max())
        dd_52w = (c / high_52w - 1.0) * 100.0 if high_52w > 0 else -50.0
        ax2 += 8.0 if dd_52w >= -10 else (5.0 if dd_52w >= -20 else (2.0 if dd_52w >= -30 else 0.0))
        vol_60_sum = float(vol.tail(60).sum())
        if vol_60_sum > 0:
            avwap60 = float((((high.tail(60) + low.tail(60) + close.tail(60)) / 3.0) * vol.tail(60)).sum() / vol_60_sum)
        else:
            avwap60 = float(close.tail(60).mean())
        av_dist = (c - avwap60) / atr
        ax2 += 7.0 if (-0.3 <= av_dist <= 1.5) else (4.0 if (1.5 < av_dist <= 2.5) else 1.0)

        # 축3: 5일 수급 연속성 (25)
        has_vol = float(vol.tail(20).sum()) > 0
        if has_vol:
            obv = (np.sign(close.diff()).fillna(0) * vol).cumsum()
            ax3 = 10.0 if (pd.notna(obv.rolling(20).mean().iloc[-1]) and obv.iloc[-1] > obv.rolling(20).mean().iloc[-1]) else 0.0
            v5 = vol.tail(5)
            up_r = float(v5[close.diff().tail(5) >= 0].sum() / v5.sum()) if v5.sum() > 0 else 0.5
            ax3 += 15.0 if up_r >= 0.60 else (8.0 if up_r >= 0.45 else 2.0)
        else:
            ax3 = 0.0

        # 축4: 모멘텀 & ATR 리스크 (20)
        delta = close.diff()
        ag = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        al = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        ag_last, al_last = float(ag.iloc[-1]), float(al.iloc[-1])
        rsi_now = (
            100.0 if (pd.notna(al_last) and al_last == 0 and ag_last > 0)
            else (float(100 - 100 / (1 + ag_last / al_last)) if (pd.notna(al_last) and al_last > 0) else 50.0)
        )
        hist = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        hist = hist - hist.ewm(span=9, adjust=False).mean()
        atr_pct = (atr / c) * 100.0 if c > 0 else 5.0
        ax4 = 8.0 if 45 <= rsi_now <= 65 else (4.0 if 65 < rsi_now < 75 else (5.0 if rsi_now < 35 else 0.0))
        ax4 += 6.0 if (n >= 2 and hist.iloc[-1] > hist.iloc[-2]) else 0.0
        ax4 += 6.0 if 1.0 <= atr_pct <= 4.5 else (3.0 if 4.5 < atr_pct <= 7.0 else 1.0)

        s4 = (ax1 + ax2 + ax3 + ax4) if has_vol else (ax1 + ax2 + ax4) * (100.0 / 75.0)
        vetos = []
        if pd.notna(m20) and (c - m20) > 3.0 * atr:
            s4 = max(0.0, s4 - 10.0)
            vetos.append("과열(-10)")
        if pd.notna(m50) and c < m50 and s4 > 50.0:
            s4 = 50.0
            vetos.append("추세이탈(상한50)")

        setup = "돌파" if (c >= float(high.tail(20).max()) * 0.95 and pd.notna(m20) and pd.notna(m50) and c > m20 > m50) else "눌림"
        info = s3_map.get(t, {})
        f_score = info.get("fundamental_score")
        s3_dt = pd.to_datetime(info.get("date")) if pd.notna(info.get("date")) else pd.NaT
        pit_stale = int((g.index[-1] - s3_dt).days) if pd.notna(s3_dt) else None
        if pit_stale is not None and pit_stale > 90:
            vetos.append(f"공시지연 {pit_stale}일")

        rows.append({
            "ticker": t,
            "company_name": info.get("company_name", t),
            "sector_kr": sector_cache.get(t) or _resolve_sector_kr(info),
            "close": c,
            "ret_1d": ret_1d,
            "ret_20d": ret_20d,
            "stale_days": int((as_of_dt - g.index[-1]).days),
            "above_ma20": bool(pd.notna(m20) and c > m20),
            "above_ma50": bool(pd.notna(m50) and c > m50),
            "above_ma200": bool(pd.notna(m200) and c > m200),
            "trend_ok": trend_ok,
            "fundamental_score": f_score,
            "fundamental_tier": assign_s3_tier(f_score),
            "stage4_score": round(min(100.0, max(0.0, s4)), 1),
            "setup_type": setup,
            "dd_52w_pct": round(dd_52w, 1),
            "warnings": vetos,
        })

    df = pd.DataFrame(rows)
    active = df[df["stale_days"] <= 7].copy()
    rated = active[active["fundamental_score"].notna()].copy()

    # 전체 유효 종목에 Stage 2 + 3 + 4 통합 스코어링 적용 후 Top 20 추출
    ranked = evaluate_stage2_3_4(
        df=rated,
        sector_status_map=sector_status_map,
        s3_col="fundamental_score",
        s4_col="stage4_score",
        sector_col="sector_kr",
        grade_col="fundamental_tier",
    )
    top = ranked.head(20)

    top_cands = [
        {
            "ticker": str(r["ticker"]),
            "company_name": str(r["company_name"]),
            "sector_kr": str(r["sector_kr"]),
            "sector_status": str(r["sector_status"]),
            "close": safe_round(r["close"], 2),
            "ret_1d_pct": safe_round(r["ret_1d"] * 100, 2) if pd.notna(r["ret_1d"]) else None,
            "ret_20d_pct": safe_round(r["ret_20d"] * 100, 2) if pd.notna(r["ret_20d"]) else None,
            "trend_ok": bool(r["trend_ok"]),
            "stage4_score": safe_round(r["stage4_score"], 1),
            "setup_type": str(r["setup_type"]),
            "dd_52w_pct": safe_round(r["dd_52w_pct"], 1),
            "fundamental_tier": str(r["fundamental_tier"]),
            "fundamental_score": safe_round(r["fundamental_score"], 2),
            "base_score": safe_round(r["base_score"], 2),
            "s2_bonus": safe_round(r["s2_bonus"], 2),
            "diversity_penalty": safe_round(r["diversity_penalty"], 2),
            "final_score": safe_round(r["final_score"], 2),
            "warnings": list(r["warnings"]) if isinstance(r["warnings"], (list, tuple)) else [],
        }
        for _, r in top.iterrows()
    ]

    breadth = {
        "as_of_date": str(as_of_dt.date()),
        "active_universe_count": int(len(active)),
        "stale_price_excluded_count": int(len(df) - len(active)),
        "unrated_count": int(active["fundamental_score"].isna().sum()),
        "advancing_ratio_1d": safe_round((active["ret_1d"] > 0).mean(), 4),
        "above_ma20_ratio": safe_round(active["above_ma20"].mean(), 4),
        "above_ma50_ratio": safe_round(active["above_ma50"].mean(), 4),
        "above_ma200_ratio": safe_round(active["above_ma200"].mean(), 4),
        "s2_candidate_spread": ranked.attrs.get("candidate_spread"),
        "s2_strong_lead_bonus": ranked.attrs.get("strong_lead_bonus"),
    }
    return breadth, top_cands


if __name__ == "__main__":
    closes = fetch_macro_and_sectors()
    s1, spy_s = run_stage1(closes)
    s2 = run_stage2(closes)
    s2_map = {r["sector_kr"]: r["status"] for r in s2.get("leaderboard", [])}

    breadth, top_cands = run_stage3_4(spy_s, s2_map)

    radar = {
        "schema_version": "2.5-auto",
        "stage1_context": s1,
        "stage2_context": s2,
        "market_breadth": breadth,
        "top_candidates": top_cands,
    }
    RADAR_JSON.parent.mkdir(parents=True, exist_ok=True)
    RADAR_JSON.write_text(json.dumps(radar, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    tpl = VIEWER_HTML.read_text(encoding="utf-8")
    assert tpl.count("__RADAR_DATA__") == 1, "템플릿 플레이스홀더 오류"
    safe_json = json.dumps(radar, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    OUT_HTML.write_text(tpl.replace("__RADAR_DATA__", safe_json, 1), encoding="utf-8")

    top1 = top_cands[0]["ticker"] if top_cands else "NONE"
    print(
        f"[완료] Daily Radar 갱신: S1={s1['regime']}({s1['score']}) | "
        f"유효={breadth['active_universe_count']} | "
        f"분포폭={breadth['s2_candidate_spread']} (강한주도 +{breadth['s2_strong_lead_bonus']}) | "
        f"Top1={top1}"
    )
