#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import streamlit as st
import math
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# 1. 설정값 및 글로벌 변수
# ==========================================
KST = ZoneInfo("Asia/Seoul")
US_EASTERN = ZoneInfo("America/New_York")

CONFIG = {
    "capital_krw": 20000000,
    "risk_per_trade": 0.0075,
    "cash_buffer": 0.05,
    "max_positions": 12,
    "min_score": 60,
    "min_dollar_volume": 15000000,
    "atr_stop_mult": 1.8,
    "target_rr": 1.8,
    "csv_prefix": "us_daily_scan",
}

US_SYMBOLS = [
    "AAPL","MSFT","NVDA","AMZN","META","GOOGL","TSLA","AMD","AVGO","NFLX",
    "CRM","ADBE","INTU","ORCL","CSCO","QCOM","TXN","MU","PLTR","SHOP",
    "SPY","QQQ","IWM","DIA","SMH","XLK","XLF","XLE","XLV","XLI",
    "JPM","V","MA","BAC","WMT","COST","LLY","JNJ","UNH","HD",
    "LOW","NKE","MCD","KO","PEP","XOM","CVX","CAT","BA","GS",
]

# ==========================================
# 2. 유틸리티 및 지표 계산 함수
# ==========================================
def now_kst_str() -> str:
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")

def get_us_market_status() -> str:
    now_et = datetime.now(US_EASTERN)
    wd = now_et.weekday()
    if wd >= 5:
        return f"미국장 휴장 ({now_et.strftime('%Y-%m-%d %H:%M:%S ET')})"
    mins = now_et.hour * 60 + now_et.minute
    open_m = 9 * 60 + 30
    close_m = 16 * 60
    if mins < open_m:
        return f"미국장 개장 전 ({now_et.strftime('%Y-%m-%d %H:%M:%S ET')})"
    if open_m <= mins < close_m:
        return f"미국장 개장 중 ({now_et.strftime('%Y-%m-%d %H:%M:%S ET')})"
    return f"미국장 마감 후 ({now_et.strftime('%Y-%m-%d %H:%M:%S ET')})"

def get_usdkrw() -> float:
    try:
        df = yf.download("KRW=X", period="5d", interval="1d", progress=False, auto_adjust=True)
        if not df.empty:
            v = float(df["Close"].dropna().iloc[-1].item())
            if v < 10:
                return round(1 / v, 4)
            return round(v, 4)
    except Exception:
        pass
    try:
        r = requests.get("https://open.er-api.com/v6/latest/USD", timeout=5)
        r.raise_for_status()
        return float(r.json()["rates"]["KRW"])
    except Exception:
        return 1350.0

def rsi(s: pd.Series, period: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    au = up.ewm(alpha=1 / period, adjust=False).mean()
    ad = dn.ewm(alpha=1 / period, adjust=False).mean()
    rs = au / ad.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    pc = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - pc).abs(),
        (df["Low"] - pc).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def load_daily(symbol: str) -> pd.DataFrame:
    df = yf.download(symbol, period="18mo", interval="1d", progress=False, auto_adjust=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["ret5"] = x["Close"].pct_change(5)
    x["ret20"] = x["Close"].pct_change(20)
    x["ma20"] = x["Close"].rolling(20).mean()
    x["ma60"] = x["Close"].rolling(60).mean()
    x["ma120"] = x["Close"].rolling(120).mean()
    x["atr14"] = atr(x, 14)
    x["rsi14"] = rsi(x["Close"], 14)
    x["dollar_value"] = x["Close"] * x["Volume"]
    x["vol20"] = x["Close"].pct_change().rolling(20).std() * np.sqrt(252)
    x["close_pos"] = (x["Close"] - x["Low"]) / (x["High"] - x["Low"]).replace(0, np.nan)
    return x

def score_row(x: pd.Series) -> tuple[float, str]:
    score = 0.0
    reasons = []
    if x["Close"] > x["ma20"]:
        score += 12; reasons.append("종가>20일선")
    if x["ma20"] > x["ma60"]:
        score += 14; reasons.append("20일선>60일선")
    if x["ma60"] > x["ma120"]:
        score += 12; reasons.append("60일선>120일선")
    score += max(-8, min(14, float(x["ret5"]) * 220))
    score += max(-8, min(16, float(x["ret20"]) * 180))
    if 46 <= float(x["rsi14"]) <= 70:
        score += 10; reasons.append("RSI 양호")
    elif float(x["rsi14"]) > 78:
        score -= 8; reasons.append("과열 감점")
    if float(x["vol20"]) < 0.5:
        score += 8; reasons.append("변동성 안정")
    else:
        score -= 6
    if float(x["dollar_value"]) >= CONFIG["min_dollar_volume"]:
        score += 14; reasons.append("유동성 충분")
    else:
        score -= 20; reasons.append("유동성 부족")
    cp = float(x.get("close_pos", 0.5))
    score += max(-4, min(8, (cp - 0.5) * 18))
    if cp > 0.7:
        reasons.append("종가 상단부")
    return round(max(0, min(100, score)), 2), " | ".join(reasons)

def level(score: float) -> str:
    if score >= 85:
        return "LEVEL 3"
    if score >= 75:
        return "LEVEL 2"
    return "LEVEL 1"

def build_rows() -> pd.DataFrame:
    fx = get_usdkrw()
    rows = []
    capital_usd = CONFIG["capital_krw"] / fx
    risk_budget_usd = CONFIG["capital_krw"] * CONFIG["risk_per_trade"] / fx
    
    # 웹 화면 하단에 진행 상태를 보여주기 위한 Streamlit 프로그레스 바
    progress_text = "스캔 진행 중..."
    my_bar = st.progress(0, text=progress_text)
    total_symbols = len(US_SYMBOLS)
    
    for i, symbol in enumerate(US_SYMBOLS):
        try:
            my_bar.progress((i + 1) / total_symbols, text=f"{symbol} 스캔 중... ({i+1}/{total_symbols})")
            df = load_daily(symbol)
            if len(df) < 140:
                continue
            f = add_features(df)
            last = f.iloc[-1]
            score, reasons = score_row(last)
            if score < CONFIG["min_score"]:
                continue
            price = float(last["Close"])
            atr_v = float(last["atr14"])
            stop_dist = max(atr_v * CONFIG["atr_stop_mult"], price * 0.007)
            stop_p = max(price - stop_dist, 0.01)
            target_p = price + stop_dist * CONFIG["target_rr"]
            per_share_risk = max(price - stop_p, price * 0.002)
            qty_risk = math.floor(risk_budget_usd / per_share_risk) if per_share_risk > 0 else 0
            qty_cash = math.floor((capital_usd * (1 - CONFIG["cash_buffer"])) / price) if price > 0 else 0
            qty = max(0, min(qty_risk, qty_cash))
            
            rows.append({
                "timestamp_kst": now_kst_str(),
                "market_status": get_us_market_status(),
                "symbol": symbol,
                "name": symbol,
                "score": score,
                "level": level(score),
                "price_usd": round(price, 4),
                "price_krw": round(price * fx, 2),
                "fx_usdkrw": fx,
                "qty": qty,
                "position_usd": round(qty * price, 2),
                "position_krw": round(qty * price * fx, 2),
                "stop_usd": round(stop_p, 4),
                "stop_krw": round(stop_p * fx, 2),
                "target_usd": round(target_p, 4),
                "target_krw": round(target_p * fx, 2),
                "risk_usd": round(qty * per_share_risk, 2),
                "risk_krw": round(qty * per_share_risk * fx, 2),
                "reasons": reasons,
            })
        except Exception as e:
            pass # 웹 대시보드에서는 로그를 숨기기 위해 pass 처리
            
    my_bar.empty() # 스캔 완료 후 프로그레스 바 숨김
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["score", "position_usd"], ascending=[False, False]).head(CONFIG["max_positions"])

def save_csv(df: pd.DataFrame) -> str:
    ts = datetime.now(KST).strftime("%Y%m%d_%H%M%S")
    path = f"{CONFIG['csv_prefix']}_{ts}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path

# ==========================================
# 3. Streamlit 대시보드 UI (main 대체)
# ==========================================
st.set_page_config(page_title="🇺🇸 미국 일봉 퀀트", layout="wide")

st.title("🇺🇸 미국 주식 일봉 퀀트 대시보드")
st.write(f"**현재 시간:** {now_kst_str()}  |  **시장 상태:** {get_us_market_status()}")

if st.button("🚀 데이터 스캔 시작", use_container_width=True):
    with st.spinner("야후 파이낸스에서 데이터를 불러오고 있습니다. 잠시만 기다려주세요..."):
        df = build_rows()
        
        if not df.empty:
            display_df = df.copy()
            
            # 한글 컬럼명 매핑
            rename_dict = {
                "timestamp_kst": "시간",
                "market_status": "시장상태",
                "symbol": "종목코드",
                "name": "종목명",
                "score": "점수",
                "level": "등급",
                "price_usd": "현재가($)",
                "price_krw": "현재가(₩)",
                "fx_usdkrw": "환율",
                "qty": "매수수량",
                "position_usd": "투자금($)",
                "position_krw": "투자금(₩)",
                "stop_usd": "손절가($)",
                "stop_krw": "손절가(₩)",
                "target_usd": "목표가($)",
                "target_krw": "목표가(₩)",
                "risk_usd": "리스크($)",
                "risk_krw": "리스크(₩)",
                "reasons": "상승이유"
            }
            display_df = display_df.rename(columns=rename_dict)
            
            # 화면 표시용 불필요 컬럼 제거 (종목코드가 곧 종목명)
            cols_to_drop = ["시간", "시장상태", "환율", "종목명"]
            display_df = display_df.drop(columns=[c for c in cols_to_drop if c in display_df.columns])

            # 포맷팅 적용
            usd_cols = ["현재가($)", "투자금($)", "손절가($)", "목표가($)", "리스크($)"]
            krw_cols = ["현재가(₩)", "투자금(₩)", "손절가(₩)", "목표가(₩)", "리스크(₩)"]

            for col in usd_cols:
                if col in display_df.columns:
                    display_df[col] = display_df[col].apply(lambda x: f"${float(x):,.2f}")
                    
            for col in krw_cols:
                if col in display_df.columns:
                    display_df[col] = display_df[col].apply(lambda x: f"₩{int(x):,}")

            # 결과 표 출력
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            
            # CSV 저장 로직
            saved_path = save_csv(df)
            st.success(f"스캔이 완료되었습니다! (서버 자동 저장: `{saved_path}`)")
        else:
            st.warning("현재 설정된 조건(최소 점수, 유동성 등)을 만족하는 주식이 없습니다.")