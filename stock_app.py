"""
株価予測AI - Streamlit Webアプリ版
"""

import streamlit as st
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="株価予測AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@300;400;700&display=swap');
    html, body, [class*="css"] { font-family: 'Noto Sans JP', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2e 50%, #0a1628 100%); }
    h1, h2, h3 { color: #e8f4fd !important; }
    .metric-card { background: rgba(255,255,255,0.05); border: 1px solid rgba(0,212,170,0.3); border-radius: 12px; padding: 20px; text-align: center; }
    .rise-badge { background: linear-gradient(135deg, #00d4aa, #00a86b); color: white; padding: 6px 16px; border-radius: 20px; font-weight: 700; }
    .fall-badge { background: linear-gradient(135deg, #ff4d6d, #c9184a); color: white; padding: 6px 16px; border-radius: 20px; font-weight: 700; }
    .neutral-badge { background: linear-gradient(135deg, #888, #555); color: white; padding: 6px 16px; border-radius: 20px; font-weight: 700; }
    .disclaimer { background: rgba(255,165,0,0.1); border: 1px solid rgba(255,165,0,0.4); border-radius: 8px; padding: 12px 16px; color: #ffc107; font-size: 13px; }
    .stButton > button { background: linear-gradient(135deg, #00d4aa, #0096c7); color: white; border: none; border-radius: 8px; padding: 10px 28px; font-weight: 700; font-size: 16px; width: 100%; }
</style>
""", unsafe_allow_html=True)
PRESET_TICKERS = {
    "トヨタ自動車": "7203.T",
    "ソニーグループ": "6758.T",
    "任天堂": "7974.T",
    "ソフトバンクG": "9984.T",
    "三菱UFJ": "8306.T",
    "キーエンス": "6861.T",
    "ファーストリテイリング": "9983.T",
    "東京エレクトロン": "8035.T",
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Google": "GOOGL",
    "Amazon": "AMZN",
    "NVIDIA": "NVDA",
    "Tesla": "TSLA",
    "Meta": "META",
}
@st.cache_data(ttl=3600)
def fetch_and_analyze(ticker: str, period: str, predict_days: int):
    try:
        import yfinance as yf
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score

        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        if df.empty or len(df) < 100:
            return None, "データが不足しています"

        data = df.copy()
        data['MA5']  = data['Close'].rolling(5).mean()
        data['MA25'] = data['Close'].rolling(25).mean()
        data['MA75'] = data['Close'].rolling(75).mean()
        data['MA5_ratio']  = data['Close'] / data['MA5']
        data['MA25_ratio'] = data['Close'] / data['MA25']

        delta = data['Close'].diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / (loss + 1e-9)
        data['RSI'] = 100 - (100 / (1 + rs))

        std20 = data['Close'].rolling(20).std()
        ma20  = data['Close'].rolling(20).mean()
        data['BB_upper']   = ma20 + 2 * std20
        data['BB_lower']   = ma20 - 2 * std20
        data['BB_position'] = (data['Close'] - data['BB_lower']) / (data['BB_upper'] - data['BB_lower'] + 1e-9)

        data['Volume_ratio'] = data['Volume'] / (data['Volume'].rolling(20).mean() + 1e-9)
        for d in [1, 3, 5, 10]:
            data[f'Return_{d}d'] = data['Close'].pct_change(d)
        data['HL_ratio'] = (data['High'] - data['Low']) / (data['Close'] + 1e-9)
        data['MACD'] = data['Close'].ewm(span=12).mean() - data['Close'].ewm(span=26).mean()
        data['Target'] = (data['Close'].shift(-predict_days) > data['Close']).astype(int)
        data.dropna(inplace=True)
        feature_cols = [
            'MA5_ratio', 'MA25_ratio', 'RSI', 'BB_position',
            'Volume_ratio', 'Return_1d', 'Return_3d', 'Return_5d',
            'Return_10d', 'HL_ratio', 'MACD'
        ]

        X = data[feature_cols]
        y = data['Target']

        model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight='balanced')
        model.fit(X.iloc[:-predict_days], y.iloc[:-predict_days])

        prob = model.predict_proba(X.iloc[[-1]])[0]
        cv_scores = cross_val_score(model, X.iloc[:-predict_days], y.iloc[:-predict_days], cv=5, scoring='accuracy')

        result = {
            'current_price': float(df['Close'].iloc[-1]),
            'rise_prob': float(prob[1] * 100),
            'fall_prob': float(prob[0] * 100),
            'accuracy': float(cv_scores.mean() * 100),
            'accuracy_std': float(cv_scores.std() * 100),
            'feature_importance': dict(zip(feature_cols, model.feature_importances_)),
            'price_history': df['Close'].tail(90),
            'rsi': float(data['RSI'].iloc[-1]),
            'ma25': float(data['MA25'].iloc[-1]),
            'bb_pos': float(data['BB_position'].iloc[-1]),
        }
        return result, None

    except ImportError as e:
        return None, f"ライブラリ不足: {e}"
    except Exception as e:
        return None, str(e)
st.markdown("""
<div style="text-align:center; padding: 30px 0 10px 0;">
    <h1 style="font-size: 2.8em; letter-spacing: 2px; margin-bottom: 4px;">
        📈 株価予測AI
    </h1>
    <p style="color: #7fb3c8; font-size: 1.1em; letter-spacing: 1px;">
        機械学習による株価方向性予測システム
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="disclaimer">⚠️ このツールは学習・参考用です。実際の投資判断はご自身の責任で行ってください。</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ 分析設定")
    preset_names = list(PRESET_TICKERS.keys())
    selected_presets = st.multiselect(
        "銘柄を選ぶ（複数可）",
        preset_names,
        default=["トヨタ自動車", "Apple", "NVIDIA"]
    )
    custom_ticker = st.text_input(
        "カスタム銘柄コード（例: 6501.T）",
        placeholder="証券コード.T または AAPL"
    )
    predict_days = st.slider("予測日数", min_value=1, max_value=20, value=5, step=1)
    period = st.selectbox("データ期間", ["1y", "2y", "3y", "5y"], index=1)
    analyze_btn = st.button("🔍 分析スタート")
if analyze_btn:
    tickers_to_analyze = []
    for name in selected_presets:
        tickers_to_analyze.append((name, PRESET_TICKERS[name]))
    if custom_ticker.strip():
        tickers_to_analyze.append((custom_ticker.strip(), custom_ticker.strip()))

    if not tickers_to_analyze:
        st.warning("銘柄を1つ以上選んでください")
    else:
        all_results = []
        progress = st.progress(0)
        status = st.empty()

        for i, (name, ticker) in enumerate(tickers_to_analyze):
            status.markdown(f"**🔍 {name} ({ticker}) を分析中...**")
            result, error = fetch_and_analyze(ticker, period, predict_days)
            progress.progress((i + 1) / len(tickers_to_analyze))

            if error:
                st.error(f"{name}: {error}")
            else:
                all_results.append((name, ticker, result))

        status.empty()
        progress.empty()

        if not all_results:
            st.error("分析できた銘柄がありませんでした")
        else:
            st.markdown(f"## 📊 予測結果（{predict_days}日後の方向性）")
            sorted_results = sorted(all_results, key=lambda x: x[2]['rise_prob'], reverse=True)

            cols = st.columns(len(sorted_results))
            for col, (name, ticker, r) in zip(cols, sorted_results):
                with col:
                    rise = r['rise_prob']
                    fall = r['fall_prob']
                    if rise >= 55:
                        badge = '<span class="rise-badge">🟢 上昇予測</span>'
                    elif fall >= 55:
                        badge = '<span class="fall-badge">🔴 下落予測</span>'
                    else:
                        badge = '<span class="neutral-badge">⚪ 中立</span>'

                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size:1.1em; font-weight:700; color:#e8f4fd; margin-bottom:8px;">{name}</div>
                        <div style="font-size:0.85em; color:#7fb3c8; margin-bottom:12px;">{ticker}</div>
                        {badge}
                        <div style="margin-top:14px;">
                            <div style="color:#00d4aa; font-size:1.5em; font-weight:700;">{rise:.1f}%</div>
                            <div style="color:#7fb3c8; font-size:0.8em;">上昇確率</div>
                        </div>
                        <div style="margin-top:8px;">
                            <div style="color:#a0c4d8; font-size:0.9em;">現在値: {r['current_price']:,.1f}</div>
                            <div style="color:#7fb3c8; font-size:0.8em;">精度: {r['accuracy']:.1f}±{r['accuracy_std']:.1f}%</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
              else:
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px; color: #7fb3c8;">
        <div style="font-size: 4em; margin-bottom: 20px;">🤖</div>
        <h3 style="color: #a0c4d8;">サイドバーから銘柄を選んで分析を開始してください</h3>
        <p>機械学習（ランダムフォレスト）を使って、テクニカル指標から株価の方向性を予測します</p>
        <br>
        <div style="display: flex; justify-content: center; gap: 30px; flex-wrap: wrap; margin-top: 20px;">
            <div>📊 RSI分析</div>
            <div>📉 移動平均線</div>
            <div>📈 ボリンジャーバンド</div>
            <div>🔄 出来高分析</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<div style="text-align:center; color: #4a6a7a; font-size: 0.85em; padding: 10px 0;">
    株価予測AI | 機械学習による参考情報 | 投資は自己責任で
</div>
""", unsafe_allow_html=True)

