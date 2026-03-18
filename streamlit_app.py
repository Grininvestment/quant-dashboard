"""
퀀트 투자 분석 대시보드 - Streamlit
로컬 실행: streamlit run streamlit_app.py
배포: Streamlit Community Cloud (streamlit.io/cloud)
"""

import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ─── 페이지 기본 설정 ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="퀀트 투자 분석 대시보드",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── 스타일 ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border: 1px solid #333;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .metric-title { color: #888; font-size: 12px; margin-bottom: 4px; }
    .metric-value { font-size: 22px; font-weight: 700; }
    .metric-sub   { font-size: 12px; margin-top: 2px; }
    .positive { color: #4caf50; }
    .negative { color: #f44336; }
    div[data-testid="stSidebarNav"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ─── 설정 ─────────────────────────────────────────────────────────────────────
COLORS = {
    "AAPL":  "#2196F3",
    "MSFT":  "#FF9800",
    "GOOGL": "#4CAF50",
    "AMZN":  "#F44336",
    "NVDA":  "#9C27B0",
    "TSLA":  "#00BCD4",
    "META":  "#3F51B5",
    "BRK-B": "#795548",
    "JPM":   "#607D8B",
    "V":     "#E91E63",
}

# ─── 사이드바 ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ 설정")
    st.markdown("---")

    custom_input = st.text_input(
        "종목 추가 (쉼표 구분)",
        placeholder="예: TSLA, META, TSM",
    )
    default_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    extra = [t.strip().upper() for t in custom_input.split(",") if t.strip()] if custom_input else []
    TICKERS = list(dict.fromkeys(default_tickers + extra))  # 중복 제거

    start_date = st.date_input("시작일", value=pd.Timestamp("2023-01-01"))
    START = str(start_date)

    st.markdown("---")
    st.caption("데이터 제공: Yahoo Finance")
    st.caption("배포: Streamlit Community Cloud")


# ─── 데이터 로드 (캐시) ───────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers: tuple, start: str) -> pd.DataFrame:
    raw = yf.download(list(tickers), start=start, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    prices = prices.dropna(axis=1, how="all").dropna(how="all")
    prices.index = pd.to_datetime(prices.index)

    failed = [t for t in tickers if t not in prices.columns]
    for t in failed:
        for _ in range(3):
            try:
                r = yf.download(t, start=start, auto_adjust=True, progress=False)
                if not r.empty:
                    s = r["Close"]
                    if isinstance(s, pd.DataFrame):
                        s = s.iloc[:, 0]
                    s.name = t
                    prices[t] = s
                    break
            except Exception:
                time.sleep(1)
    return prices.dropna(axis=1, how="all")


@st.cache_data(ttl=3600, show_spinner=False)
def load_info(tickers: tuple) -> dict:
    result = {}
    for t in tickers:
        try:
            result[t] = yf.Ticker(t).info
        except Exception:
            result[t] = {}
    return result


def add_indicators(series: pd.Series) -> pd.DataFrame:
    df = series.dropna().to_frame("Close")
    df["MA20"]     = df["Close"].rolling(20).mean()
    df["MA60"]     = df["Close"].rolling(60).mean()
    df["MA120"]    = df["Close"].rolling(120).mean()
    df["BB_mid"]   = df["Close"].rolling(20).mean()
    df["BB_upper"] = df["BB_mid"] + 2 * df["Close"].rolling(20).std()
    df["BB_lower"] = df["BB_mid"] - 2 * df["Close"].rolling(20).std()
    delta          = df["Close"].diff()
    gain           = delta.clip(lower=0).rolling(14).mean()
    loss           = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"]      = 100 - (100 / (1 + gain / loss))
    return df


# ─── 데이터 로드 ──────────────────────────────────────────────────────────────
with st.spinner("데이터 불러오는 중..."):
    prices  = load_prices(tuple(TICKERS), START)
    info    = load_info(tuple(prices.columns))

avail   = list(prices.columns)
returns = prices.pct_change().dropna(how="all")
cum_ret = (1 + returns).cumprod() - 1


# ─── 헤더 ─────────────────────────────────────────────────────────────────────
st.title("📊 퀀트 투자 분석 대시보드")
st.caption(f"데이터 기준: {prices.index[-1].strftime('%Y-%m-%d')}  |  기간: {START} ~  |  종목: {', '.join(avail)}")
st.markdown("---")

# ─── KPI 카드 ─────────────────────────────────────────────────────────────────
cols = st.columns(len(avail))
for col, t in zip(cols, avail):
    price   = prices[t].iloc[-1]
    ret_pct = cum_ret[t].iloc[-1] * 100
    color   = COLORS.get(t, "#888")
    cls     = "positive" if ret_pct >= 0 else "negative"
    sign    = "▲" if ret_pct >= 0 else "▼"
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">{t}</div>
        <div class="metric-value" style="color:{color}">${price:.2f}</div>
        <div class="metric-sub {cls}">{sign} {abs(ret_pct):.1f}% (since {START[:7]})</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── 탭 ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📈 수익률 개요", "🔍 기술적 분석", "💰 밸류에이션", "🏢 기업 정보"])


# ══════════════════════════════════════════════════════════════════════════════
# 탭 1 : 수익률 개요
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    # 누적 수익률
    fig1 = go.Figure()
    for t in avail:
        fig1.add_trace(go.Scatter(
            x=cum_ret.index, y=(cum_ret[t] * 100).round(2), name=t,
            line=dict(color=COLORS.get(t, "#888"), width=2),
            hovertemplate=f"<b>{t}</b><br>%{{x|%Y-%m-%d}}<br>%{{y:.1f}}%<extra></extra>"
        ))
    fig1.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.4)
    fig1.update_layout(
        title="누적 수익률 비교", yaxis_title="수익률 (%)",
        hovermode="x unified", template="plotly_dark", height=420,
        legend=dict(orientation="h", y=-0.18),
        margin=dict(l=40, r=20, t=50, b=80)
    )
    st.plotly_chart(fig1, use_container_width=True)

    col_a, col_b = st.columns(2)

    # Risk-Return 산점도
    with col_a:
        ann_ret = (returns.mean() * 252 * 100).round(2)
        ann_vol = (returns.std() * np.sqrt(252) * 100).round(2)
        fig2 = go.Figure()
        for t in avail:
            fig2.add_trace(go.Scatter(
                x=[ann_vol[t]], y=[ann_ret[t]], mode="markers+text",
                marker=dict(size=20, color=COLORS.get(t, "#888"), opacity=0.85,
                            line=dict(width=2, color="white")),
                text=[t], textposition="top center", name=t,
                hovertemplate=f"<b>{t}</b><br>수익률: {ann_ret[t]:.1f}%<br>변동성: {ann_vol[t]:.1f}%<extra></extra>"
            ))
        fig2.add_vline(x=float(ann_vol.mean()), line_dash="dot", line_color="gray", opacity=0.4)
        fig2.add_hline(y=float(ann_ret.mean()), line_dash="dot", line_color="gray", opacity=0.4)
        fig2.update_layout(
            title="Risk-Return 산점도", xaxis_title="연간 변동성 (%)", yaxis_title="연간 수익률 (%)",
            template="plotly_dark", height=380, showlegend=False,
            margin=dict(l=40, r=20, t=50, b=40)
        )
        st.plotly_chart(fig2, use_container_width=True)

    # 상관관계 히트맵
    with col_b:
        corr = returns.corr(min_periods=30)
        fig3 = go.Figure(go.Heatmap(
            z=corr.values, x=list(corr.columns), y=list(corr.index),
            colorscale="RdYlGn", zmin=-1, zmax=1,
            text=[[f"{v:.2f}" for v in row] for row in corr.values],
            texttemplate="%{text}",
            hovertemplate="<b>%{y} vs %{x}</b><br>상관계수: %{z:.3f}<extra></extra>"
        ))
        fig3.update_layout(
            title="수익률 상관관계 히트맵", template="plotly_dark", height=380,
            margin=dict(l=40, r=20, t=50, b=40)
        )
        st.plotly_chart(fig3, use_container_width=True)

    # 기초 통계 테이블
    st.subheader("핵심 지표 요약")
    rows = []
    for t in avail:
        r = returns[t].dropna()
        sharpe = (r.mean() * 252) / (r.std() * np.sqrt(252))
        mdd    = (prices[t] / prices[t].cummax() - 1).min() * 100
        rows.append({
            "종목":        t,
            "현재가($)":   f"{prices[t].iloc[-1]:.2f}",
            "연간수익률":  f"{r.mean()*252*100:+.1f}%",
            "연간변동성":  f"{r.std()*np.sqrt(252)*100:.1f}%",
            "샤프지수":    f"{sharpe:.2f}",
            "최대낙폭":    f"{mdd:.1f}%",
            "왜도":        f"{r.skew():.2f}",
            "첨도":        f"{r.kurt():.2f}",
        })
    st.dataframe(pd.DataFrame(rows).set_index("종목"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# 탭 2 : 기술적 분석
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    sel = st.selectbox("종목 선택", avail, key="tech_ticker")
    df  = add_indicators(prices[sel])

    fig4 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                         row_heights=[0.7, 0.3], vertical_spacing=0.04)

    # 볼린저밴드
    fig4.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], name="BB Upper",
                              line=dict(color="rgba(180,180,180,0.25)", width=1), showlegend=False), row=1, col=1)
    fig4.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], name="볼린저밴드",
                              fill="tonexty", fillcolor="rgba(180,180,180,0.08)",
                              line=dict(color="rgba(180,180,180,0.25)", width=1)), row=1, col=1)

    # 이동평균
    ma_colors = {"MA20": "#FFD700", "MA60": "#FF8C00", "MA120": "#FF4500"}
    for ma, c in ma_colors.items():
        fig4.add_trace(go.Scatter(x=df.index, y=df[ma], name=ma,
                                  line=dict(color=c, width=1.2, dash="dash")), row=1, col=1)

    # 종가
    fig4.add_trace(go.Scatter(
        x=df.index, y=df["Close"], name="종가",
        line=dict(color=COLORS.get(sel, "#2196F3"), width=2.2),
        hovertemplate="%{x|%Y-%m-%d}  $%{y:.2f}<extra></extra>"
    ), row=1, col=1)

    # RSI
    fig4.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                              line=dict(color="#E040FB", width=1.5),
                              hovertemplate="RSI: %{y:.1f}<extra></extra>"), row=2, col=1)
    fig4.add_hline(y=70, line_dash="dash", line_color="red",   opacity=0.6, row=2, col=1)
    fig4.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.6, row=2, col=1)
    fig4.add_hrect(y0=70, y1=100, fillcolor="red",   opacity=0.05, row=2, col=1)
    fig4.add_hrect(y0=0,  y1=30,  fillcolor="green", opacity=0.05, row=2, col=1)

    fig4.update_layout(
        title=f"{sel} — 이동평균 · 볼린저밴드 · RSI",
        template="plotly_dark", height=600,
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.12),
        margin=dict(l=40, r=20, t=50, b=80)
    )
    fig4.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig4.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    st.plotly_chart(fig4, use_container_width=True)

    # RSI 현황 요약
    rsi_now = df["RSI"].iloc[-1]
    rsi_col = st.columns(4)
    rsi_col[0].metric("현재 RSI", f"{rsi_now:.1f}")
    rsi_col[1].metric("RSI 상태", "과매수 ⚠️" if rsi_now > 70 else ("과매도 🟢" if rsi_now < 30 else "중립"))
    rsi_col[2].metric("현재가", f"${df['Close'].iloc[-1]:.2f}")
    rsi_col[3].metric("MA20 대비", f"{(df['Close'].iloc[-1]/df['MA20'].iloc[-1]-1)*100:+.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# 탭 3 : 밸류에이션
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    tpe_vals = [info.get(t, {}).get("trailingPE") for t in avail]
    fpe_vals = [info.get(t, {}).get("forwardPE")  for t in avail]

    fig5 = go.Figure()
    fig5.add_trace(go.Bar(name="Trailing P/E (TTM)", x=avail, y=tpe_vals,
                          marker_color="#2196F3",
                          text=[f"{v:.1f}x" if v else "N/A" for v in tpe_vals],
                          textposition="outside"))
    fig5.add_trace(go.Bar(name="Forward P/E (NTM)", x=avail, y=fpe_vals,
                          marker_color="#F44336",
                          text=[f"{v:.1f}x" if v else "N/A" for v in fpe_vals],
                          textposition="outside"))
    fig5.update_layout(
        title="Trailing P/E vs Forward P/E 비교", barmode="group",
        yaxis_title="P/E Ratio (배)", template="plotly_dark", height=420,
        legend=dict(orientation="h", y=-0.15),
        margin=dict(l=40, r=20, t=50, b=80)
    )
    st.plotly_chart(fig5, use_container_width=True)

    # 밸류에이션 테이블
    val_rows = []
    for t in avail:
        nfo = info.get(t, {})
        tpe = nfo.get("trailingPE")
        fpe = nfo.get("forwardPE")
        val_rows.append({
            "종목":          t,
            "Trailing P/E":  f"{tpe:.1f}x" if tpe else "N/A",
            "Forward P/E":   f"{fpe:.1f}x" if fpe else "N/A",
            "P/E 할인율":    f"{(fpe-tpe)/tpe*100:+.1f}%" if tpe and fpe else "N/A",
            "Trailing EPS":  f"${nfo.get('trailingEps', 'N/A')}",
            "Forward EPS":   f"${nfo.get('forwardEps',  'N/A')}",
            "PBR":           f"{nfo.get('priceToBook', 'N/A'):.2f}x" if isinstance(nfo.get('priceToBook'), float) else "N/A",
            "EV/EBITDA":     f"{nfo.get('enterpriseToEbitda', 'N/A'):.1f}x" if isinstance(nfo.get('enterpriseToEbitda'), float) else "N/A",
            "배당수익률":    f"{nfo.get('dividendYield',0)*100:.2f}%" if nfo.get("dividendYield") else "N/A",
        })
    st.dataframe(pd.DataFrame(val_rows).set_index("종목"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# 탭 4 : 기업 정보
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    sel2 = st.selectbox("종목 선택", avail, key="info_ticker")
    nfo  = info.get(sel2, {})

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader(f"{sel2}")
        st.markdown(f"**{nfo.get('longName', 'N/A')}**")
        st.caption(f"{nfo.get('sector','N/A')} > {nfo.get('industry','N/A')}")
        st.markdown("---")
        mktcap = nfo.get('marketCap', 0)
        st.metric("시가총액",      f"${mktcap/1e9:.1f}B" if mktcap else "N/A")
        st.metric("Trailing P/E", f"{nfo.get('trailingPE','N/A'):.1f}x" if isinstance(nfo.get('trailingPE'), float) else "N/A")
        st.metric("Forward P/E",  f"{nfo.get('forwardPE','N/A'):.1f}x"  if isinstance(nfo.get('forwardPE'),  float) else "N/A")
        st.metric("베타",         f"{nfo.get('beta','N/A'):.2f}" if isinstance(nfo.get('beta'), float) else "N/A")

    with col2:
        metrics = [
            ("Trailing EPS",    f"${nfo.get('trailingEps','N/A')}"),
            ("Forward EPS",     f"${nfo.get('forwardEps','N/A')}"),
            ("배당수익률",      f"{nfo.get('dividendYield',0)*100:.2f}%" if nfo.get('dividendYield') else "N/A"),
            ("52주 최고가",     f"${nfo.get('fiftyTwoWeekHigh','N/A')}"),
            ("52주 최저가",     f"${nfo.get('fiftyTwoWeekLow','N/A')}"),
            ("현재가/52주고점", f"{prices[sel2].iloc[-1]/nfo.get('fiftyTwoWeekHigh',1)*100:.1f}%" if nfo.get('fiftyTwoWeekHigh') else "N/A"),
            ("목표주가(평균)",  f"${nfo.get('targetMeanPrice','N/A')}" if nfo.get('targetMeanPrice') else "N/A"),
            ("목표주가(최고)",  f"${nfo.get('targetHighPrice','N/A')}" if nfo.get('targetHighPrice') else "N/A"),
            ("애널리스트 추천", nfo.get('recommendationKey','N/A').upper()),
            ("추천 인원",       f"{nfo.get('numberOfAnalystOpinions','N/A')}명"),
            ("PBR",             f"{nfo.get('priceToBook','N/A'):.2f}x" if isinstance(nfo.get('priceToBook'), float) else "N/A"),
            ("EV/EBITDA",       f"{nfo.get('enterpriseToEbitda','N/A'):.1f}x" if isinstance(nfo.get('enterpriseToEbitda'), float) else "N/A"),
        ]
        grid = [metrics[i:i+3] for i in range(0, len(metrics), 3)]
        for row in grid:
            cols = st.columns(3)
            for col, (label, val) in zip(cols, row):
                col.metric(label, val)

        # 사업 설명
        summary = nfo.get("longBusinessSummary", "")
        if summary:
            st.markdown("---")
            st.caption("사업 개요")
            with st.expander("펼치기"):
                st.write(summary)

# ─── 푸터 ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("📡 데이터: Yahoo Finance (yfinance)  |  ⚠️ 본 대시보드는 교육 목적이며 투자 권유가 아닙니다.")
