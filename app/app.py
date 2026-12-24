"""Crypto Risk Analytics Platform: final year project.
Client-facing dashboard: prices, technicals, risk forecasts (volatility/VaR), news, sentiment + AI assistant.
Forecasts RISK, not price direction. Information only; not investment advice.
Admin mode (AI keys/model): open the app with ?admin=1"""
import os, xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone, time as dtime
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, requests, yfinance as yf, streamlit as st, plotly.graph_objects as go
from plotly.subplots import make_subplots
from arch import arch_model
from scipy.stats import t as tdist
from sklearn.ensemble import IsolationForest
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title='Crypto Risk Analytics', page_icon=':material/monitoring:', layout='wide')
st.markdown("""<style>
.block-container{padding-top:1.1rem;padding-bottom:1.5rem;}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-size:.78rem;font-weight:600;}
.live{background:#0f3d24;color:#3fb950;} .tag{background:#1f2a44;color:#9db4ff;margin-right:4px;}
.hero{position:relative;display:flex;justify-content:space-between;align-items:center;padding:26px 32px;border-radius:14px;
 margin-bottom:14px;overflow:hidden;border:1px solid #1d3a6b;
 background:radial-gradient(circle at 88% 15%,rgba(47,129,247,.45),transparent 45%),linear-gradient(120deg,#07122a 0%,#0a2350 55%,#0d3b7a 100%);}
.hero:before{content:'';position:absolute;inset:0;background-image:linear-gradient(rgba(120,160,255,.07) 1px,transparent 1px),
 linear-gradient(90deg,rgba(120,160,255,.07) 1px,transparent 1px);background-size:34px 34px;}
.hero>*{position:relative;}
.hero-t{font-size:1.9rem;font-weight:700;color:#fff;letter-spacing:.3px;}
.hero-s{color:#a9c1ee;font-size:.95rem;margin-top:4px;}
.hero-r{text-align:right;} .hero-time{color:#a9c1ee;font-size:.8rem;margin-top:6px;white-space:nowrap;}
[data-testid="stMetricValue"]{font-size:clamp(1.25rem,2.1vw,1.9rem);} [data-testid="stMetricDelta"]{font-size:.78rem;}
.footer{margin-top:2.2rem;padding:10px;text-align:center;font-size:.76rem;color:#8b98b0;border-top:1px solid #1f2a44;}
</style>""", unsafe_allow_html=True)

ASSETS = {'BTC-USD': 'Bitcoin', 'ETH-USD': 'Ethereum', 'BNB-USD': 'BNB'}
FEEDS = {'CoinDesk': 'https://www.coindesk.com/arc/outboundfeeds/rss/',
         'Cointelegraph': 'https://cointelegraph.com/rss', 'Decrypt': 'https://decrypt.co/feed'}
CRYPTO_LEXICON = {'hack': -2.5, 'hacked': -2.8, 'hackers': -2.5, 'exploit': -2.4, 'exploited': -2.6, 'breach': -2.4, 'stolen': -2.6, 'theft': -2.6,
                  'sanction': -2.0, 'sanctions': -2.0, 'ban': -1.8, 'bans': -1.8, 'banned': -2.0, 'lawsuit': -1.8, 'crackdown': -2.0, 'liquidation': -2.2,
                  'liquidations': -2.2, 'liquidated': -2.2, 'crash': -2.6, 'plunge': -2.4, 'plunges': -2.4, 'dump': -1.8, 'fraud': -2.6, 'scam': -2.6,
                  'insolvency': -2.6, 'bankruptcy': -2.8, 'outflows': -1.6, 'rally': 2.0, 'surge': 2.0, 'adoption': 1.6, 'approval': 1.8, 'approves': 1.8,
                  'inflows': 1.6, 'upgrade': 1.4, 'bullish': 2.2, 'bearish': -2.2}
EVENT_WEIGHT = {'Security': 1.5, 'Regulation': 1.3, 'SEC/ETF': 1.2, 'Fed/Macro': 1.2}   # heuristic severity weights (context only)
ALERT_KEYS = {'Fed/Macro': ['fed ', 'federal reserve', 'powell', 'rate cut', 'rate hike', 'inflation', 'cpi', 'treasury'],
              'SEC/ETF': [' sec ', 'etf'], 'Security': ['hack', 'exploit', 'stolen', 'breach', 'rug pull'],
              'Regulation': ['ban ', 'regulat', 'lawsuit', 'sanction']}
EVIDENCE = ("Project evidence (BTC-USD, walk-forward, out-of-sample): next-day price/direction is NOT predictable "
            "(direction accuracy ~50%, no significant edge vs naive, even with macro and sentiment features). "
            "Volatility IS predictable: GJR-GARCH-t beats rolling std for BTC, ETH and BNB (BTC QLIKE 2.82 vs 2.99). GARCH 95%/99% VaR violation rates "
            "BTC 5.11%/0.74% (Kupiec not rejected, but breaches cluster in time), ETH 4.25%/0.74%, BNB 3.76%/0.80% (conservative). 90% range coverage BTC 89.5%, ETH 91.6%, BNB 92.4%. Fear & Greed reacts to volatility rather than leading it (Granger test). "
            "Volatility-targeting cut volatility ~25% and tail loss ~23% but did not improve Sharpe (0.68 vs 0.74).")

def kpi(col, label, value, delta=None, **kw):
    """Metric card without the misleading up/down arrow (used for informational sub-labels)."""
    try:
        return col.metric(label, value, delta, delta_arrow='off', **kw)
    except TypeError:
        return col.metric(label, value, delta, **kw)

# ============================================================ data and models
@st.cache_data(ttl=300, show_spinner=False)
def load_raw(ticker, years):
    d = yf.download(ticker, period=f'{years}y', auto_adjust=True, progress=False)
    if d is None or len(d) == 0: return pd.DataFrame()
    d.columns = d.columns.get_level_values(0)
    return d[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()

def completed(raw):
    today = pd.Timestamp.now(tz='UTC').tz_localize(None).normalize()
    return raw[raw.index < today]

@st.cache_data(ttl=6*3600, show_spinner=False)
def fit_garch(close):
    r = (np.log(close/close.shift(1))*100).dropna()
    res = arch_model(r, mean='Constant', vol='GARCH', p=1, o=1, q=1, dist='t').fit(disp='off')
    var1 = float(res.forecast(horizon=1).variance.iloc[-1, 0])
    np.random.seed(42)
    sim = res.forecast(horizon=7, method='simulation', simulations=2000, reindex=False).simulations.values[-1]   # (sims, 7), % returns
    fan = np.percentile(np.cumsum(sim, axis=1), [5, 10, 25, 50, 75, 90, 95], axis=0)                              # (7 quantiles, 7 days)
    return dict(mu=float(res.params['mu']), nu=float(res.params['nu']), sigma=float(np.sqrt(var1)),
                cond_vol=res.conditional_volatility, r=r, fan=fan)

@st.cache_data(ttl=6*3600, show_spinner=False)
def anomaly(d):
    r = np.log(d.Close/d.Close.shift(1))
    f = pd.DataFrame({'ret_1': r, 'vol_5': r.rolling(5).std(), 'vol_ratio': r.rolling(5).std()/(r.rolling(20).std() + 1e-9),
                      'hl_range': (d.High - d.Low)/d.Close,
                      'vol_chg': np.log((d.Volume + 1)/(d.Volume.shift(1) + 1))}).replace([np.inf, -np.inf], np.nan).dropna()
    iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=42).fit(f.iloc[:-1])
    return pd.Series(iso.predict(f) == -1, index=f.index)

def analyze(ticker, years):
    raw = load_raw(ticker, years); d = completed(raw)
    if len(d) < 500: return None
    g = fit_garch(d.Close); fl = anomaly(d)
    mu, nu, sg = g['mu'], g['nu'], g['sigma']; sc = np.sqrt((nu - 2)/nu); last = float(d.Close.iloc[-1])
    q = lambda a: mu + sg*tdist.ppf(a, nu)*sc
    pct = float((g['cond_vol'] < sg).mean())
    cur = float(g['cond_vol'].iloc[-1])
    return dict(raw=raw, d=d, g=g, live=float(raw.Close.iloc[-1]), chg=float(raw.Close.iloc[-1]/raw.Close.iloc[-2] - 1),
                last=last, sigma=sg, mu=mu, nu=nu, lo=last*np.exp(q(.05)/100), hi=last*np.exp(q(.95)/100),
                med=last*np.exp(mu/100), var95=1 - np.exp(q(.05)/100), var99=1 - np.exp(q(.01)/100), pct=pct,
                reg='Low' if pct < .25 else 'Normal' if pct < .75 else 'High' if pct < .95 else 'Extreme',
                trend='▲ rising' if sg > cur*1.05 else '▼ falling' if sg < cur*0.95 else '► steady',
                anom=bool(fl.iloc[-1]), anom30=int(fl.iloc[-30:].sum()),
                lo50=last*np.exp(q(.25)/100), hi50=last*np.exp(q(.75)/100), lo80=last*np.exp(q(.10)/100), hi80=last*np.exp(q(.90)/100),
                p_up=float(tdist.cdf(mu/(sg*sc), nu)), fan_prices=last*np.exp(g['fan']/100))

# --- original semester models: each model is paired with ITS OWN scaler and the feature formulas that reproduce that scaler
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
OLD_MODELS = {   # ticker -> {name: (model file, window, kind, scaler file)}
    'BTC-USD': {'LSTM (90 days)': ('BTC-USD_lstm.h5', 90, 'LSTM', 'BTC-USD_lstm_scaler.pkl'),
                'GRU (60 days)': ('BTC_LSTM_model__1_.h5', 60, 'GRU', 'BTC_scaler.pkl')},
    'ETH-USD': {'LSTM (90 days)': ('ETH-USD_lstm.h5', 90, 'LSTM', 'ETH-USD_lstm_scaler.pkl')}}
OLD_FEATURES = ['close', 'SMA_7', 'SMA_25', 'EMA_12', 'EMA_26', 'RSI', 'MACD', 'MACD_signal', 'BB_upper', 'BB_lower', 'high_low_pct', 'volatility']
VARIANTS = [dict(rsi=r, bb_ddof=b, adj=a) for r in ('sma', 'wilder', 'ema') for b in (1, 0) for a in (False, True)]

def make_features(d, rsi='sma', bb_ddof=1, adj=False):
    c = d.Close; f = pd.DataFrame(index=d.index); f['close'] = c
    f['SMA_7'] = c.rolling(7).mean(); f['SMA_25'] = c.rolling(25).mean()
    f['EMA_12'] = c.ewm(span=12, adjust=adj).mean(); f['EMA_26'] = c.ewm(span=26, adjust=adj).mean()
    dl = c.diff(); up, dn = dl.clip(lower=0), -dl.clip(upper=0)
    if rsi == 'sma': au, ad = up.rolling(14).mean(), dn.rolling(14).mean()
    elif rsi == 'wilder': au, ad = up.ewm(alpha=1/14, adjust=False).mean(), dn.ewm(alpha=1/14, adjust=False).mean()
    else: au, ad = up.ewm(span=14, adjust=False).mean(), dn.ewm(span=14, adjust=False).mean()
    f['RSI'] = 100 - 100/(1 + au/(ad + 1e-12))
    f['MACD'] = f.EMA_12 - f.EMA_26; f['MACD_signal'] = f.MACD.ewm(span=9, adjust=adj).mean()
    m, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=bb_ddof); f['BB_upper'] = m + 2*sd; f['BB_lower'] = m - 2*sd
    f['high_low_pct'] = (d.High - d.Low)/c*100; f['volatility'] = c.pct_change().rolling(20).std()*100
    return f[OLD_FEATURES].dropna()

@st.cache_data(ttl=3600, show_spinner=False)
def load_since_2020(ticker):
    d = yf.download(ticker, start='2020-01-01', auto_adjust=True, progress=False)
    if d is None or len(d) == 0: return pd.DataFrame()
    d.columns = d.columns.get_level_values(0)
    d = d[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    return d[d.index < pd.Timestamp.now(tz='UTC').tz_localize(None).normalize()]

@st.cache_resource(show_spinner=False)
def load_old_model(path, L, kind):
    import tensorflow as tf
    from tensorflow.keras import Sequential, layers
    try:
        return tf.keras.models.load_model(path, compile=False)
    except Exception:
        cell, u, dn = (layers.LSTM, (128, 64, 32), 16) if kind == 'LSTM' else (layers.GRU, (100, 50, 25), 10)
        m = Sequential([layers.Input((L, 12)), cell(u[0], return_sequences=True), layers.Dropout(.2), cell(u[1], return_sequences=True),
                        layers.Dropout(.2), cell(u[2]), layers.Dropout(.2), layers.Dense(dn, activation='relu'), layers.Dense(1)])
        m.load_weights(path); return m

@st.cache_data(ttl=6*3600, show_spinner=False)
def old_model_forecast(ticker, nback=60):
    import joblib
    d = load_since_2020(ticker); out = {}
    for name, (fn, L, kind, sfn) in OLD_MODELS.get(ticker, {}).items():
        path, spath = os.path.join(MODEL_DIR, fn), os.path.join(MODEL_DIR, sfn)
        if not (os.path.exists(path) and os.path.exists(spath)): continue
        sc = joblib.load(spath); n = int(sc.n_samples_seen_); rng = sc.data_max_ - sc.data_min_
        def gap(v):
            Fn = make_features(d, **v).iloc[:n]
            return float(((np.abs(Fn.min().values - sc.data_min_) + np.abs(Fn.max().values - sc.data_max_))/rng).mean()*100)
        best = min(VARIANTS, key=gap); g = gap(best)
        F = make_features(d, **best); X = sc.transform(F.values); close = F['close'].values
        inv = lambda v, sc=sc: v*(sc.data_max_[0] - sc.data_min_[0]) + sc.data_min_[0]
        m = load_old_model(path, L, kind); idx = np.arange(len(X) - 1 - nback, len(X) - 1)
        ph = inv(m.predict(np.stack([X[i-L+1:i+1] for i in idx]), verbose=0).ravel())
        nxt = float(inv(m.predict(X[-L:][None], verbose=0).ravel())[0])
        out[name] = dict(next=nxt, dates=F.index[idx + 1], pred=ph, actual=close[idx + 1], prev=close[idx], gap=g, run_end=str(F.index[min(n, len(F)) - 1].date()))
    return out

def technicals(df):
    c = df.Close; o = df.copy()
    o['SMA20'], o['SMA50'] = c.rolling(20).mean(), c.rolling(50).mean()
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    o['MACD'], o['SIG'] = m, m.ewm(span=9, adjust=False).mean(); o['HIST'] = o.MACD - o.SIG
    dl = c.diff(); gn = dl.clip(lower=0).rolling(14).mean(); ls = (-dl.clip(upper=0)).rolling(14).mean()
    o['RSI'] = 100 - 100/(1 + gn/(ls + 1e-9)); return o

@st.cache_data(ttl=3600, show_spinner=False)
def fear_greed():
    try:
        j = requests.get('https://api.alternative.me/fng/?limit=30', timeout=15).json()['data']
        return int(j[0]['value']), j[0]['value_classification'], [int(x['value']) for x in j][::-1]
    except Exception:
        return None

@st.cache_data(ttl=900, show_spinner=False)
def news():
    an = SentimentIntensityAnalyzer(); an.lexicon.update(CRYPTO_LEXICON); rows = []
    for src, url in FEEDS.items():
        try:
            r = requests.get(url, timeout=15, headers={'User-Agent': 'Mozilla/5.0'}); root = ET.fromstring(r.content)
            for it in root.iter('item'):
                title = (it.findtext('title') or '').strip()
                if not title: continue
                tl = ' ' + title.lower() + ' '
                tags = [k for k, ws in ALERT_KEYS.items() if any(w in tl for w in ws)]
                wgt = max([EVENT_WEIGHT.get(t, 1.0) for t in tags], default=1.0)
                sent = max(-1.0, min(1.0, an.polarity_scores(title)['compound']*wgt))
                rows.append(dict(source=src, title=title, link=(it.findtext('link') or '').strip(),
                                 time=pd.to_datetime(it.findtext('pubDate'), errors='coerce', utc=True), sent=sent, tags=tags))
        except Exception:
            continue
    if not rows: return pd.DataFrame(columns=['source', 'title', 'link', 'time', 'sent', 'tags'])
    return pd.DataFrame(rows).sort_values('time', ascending=False).head(40).reset_index(drop=True)

def get_api_key(provider):
    if provider == 'Gemini (Google)':
        k = st.session_state.get('gem_key_input') or os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
        names = ('GEMINI_API_KEY', 'GOOGLE_API_KEY')
    else:
        k = st.session_state.get('api_key_input') or os.environ.get('ANTHROPIC_API_KEY')
        names = ('ANTHROPIC_API_KEY',)
    if not k:
        try:
            for n in names:
                k = k or st.secrets.get(n)
        except Exception: k = None
    return k

def ask_gemini(key, model, system, msgs):
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    body = {'systemInstruction': {'parts': [{'text': system}]},
            'contents': [{'role': 'model' if m['role'] == 'assistant' else 'user', 'parts': [{'text': m['content']}]} for m in msgs],
            'generationConfig': {'maxOutputTokens': 1024, 'temperature': 0.3}}
    r = requests.post(url, headers={'x-goog-api-key': key, 'Content-Type': 'application/json'}, json=body, timeout=60)
    try: j = r.json()
    except Exception: j = {}
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {str(j.get('error', {}).get('message', r.text))[:300]}")
    cands = j.get('candidates') or []
    if not cands: return 'Gemini returned no answer (the request may have been blocked). Try rephrasing.'
    return ''.join(p.get('text', '') for p in cands[0].get('content', {}).get('parts', [])) or 'Gemini returned an empty answer.'

# --- market sessions begin
# Regular sessions, Monday to Friday, local exchange time. Holidays and early closes are NOT included.
# Edit this list to add or change markets. Verify hours with each exchange.
MARKETS = [
    ('Tokyo (TSE)', 'Asia/Tokyo', [('09:00', '11:30'), ('12:30', '15:30')]),
    ('Hong Kong (HKEX)', 'Asia/Hong_Kong', [('09:30', '12:00'), ('13:00', '16:00')]),
    ('Dubai (DFM)', 'Asia/Dubai', [('10:00', '15:00')]),          # continuous 10:00-14:45 + closing auction to 15:00
    ('London (LSE)', 'Europe/London', [('08:00', '16:30')]),
    ('New York (NYSE/Nasdaq)', 'America/New_York', [('09:30', '16:00')]),  # regular session; extended hours not shown
]
DISPLAY_TZS = {'Addis Ababa (EAT, UTC+3)': 'Africa/Addis_Ababa', 'Dubai (GST, UTC+4)': 'Asia/Dubai', 'UTC': 'UTC',
               'London': 'Europe/London', 'New York': 'America/New_York'}

def market_intervals(tzname, sessions, around):
    tz = ZoneInfo(tzname); base = around.astimezone(tz).date(); out = []
    for dd in range(-2, 9):
        d = base + timedelta(days=dd)
        if d.weekday() >= 5: continue
        for o, c in sessions:
            out.append((datetime.combine(d, dtime.fromisoformat(o), tzinfo=tz), datetime.combine(d, dtime.fromisoformat(c), tzinfo=tz)))
    return sorted(out)

def market_status(now, tzname, sessions):
    """-> (status, verb, timestamp): status in open / lunch / closed; verb 'closes' or 'opens'."""
    tz = ZoneInfo(tzname); ivs = market_intervals(tzname, sessions, now)
    cur = next(((a, b) for a, b in ivs if a <= now < b), None)
    if cur: return 'open', 'closes', cur[1]
    nxt = next(iv for iv in ivs if iv[0] > now)
    prev_end = max((b for a, b in ivs if b <= now), default=None)
    today = now.astimezone(tz).date()
    lunch = prev_end is not None and prev_end.astimezone(tz).date() == today and nxt[0].astimezone(tz).date() == today
    return ('lunch' if lunch else 'closed'), 'opens', nxt[0]

def fmt_delta(td):
    m = int(td.total_seconds() // 60); d, rem = divmod(m, 1440); h, mm = divmod(rem, 60)
    return (f'{d}d ' if d else '') + f'{h}h {mm:02d}m'
# --- market sessions end

def cfg(name, default=None):
    v = os.environ.get(name)
    if not v:
        try: v = st.secrets.get(name)
        except Exception: v = None
    return v or default

ADMIN_TOKEN = cfg('ADMIN_TOKEN')                      # optional: set in secrets so only you can open admin mode (?admin=<token>)
ADMIN = (str(st.query_params.get('admin', '')) == str(ADMIN_TOKEN)) if ADMIN_TOKEN else (str(st.query_params.get('admin', '')) == '1')
MAX_Q = int(cfg('MAX_AI_QUESTIONS', 30) or 30)           # cap on AI assistant questions per browser session

# ============================================================ sidebar
with st.sidebar:
    st.header('Settings')
    sel = st.selectbox('Focus asset', list(ASSETS), format_func=lambda t: f'{ASSETS[t]} ({t})')
    years = st.slider('History for models (years)', 3, 10, 6)
    capital = st.number_input('Position size (USD)', 100.0, 10_000_000.0, 10_000.0, step=500.0)
    target_ann = st.slider('Target annual volatility (%)', 10, 80, 40)
    window = st.slider('Risk-metrics window (days)', 90, 1095, 365, step=30)
    disp_label = st.selectbox('Display time zone', list(DISPLAY_TZS), index=0)
    disp_tz = DISPLAY_TZS[disp_label]
    tech = st.checkbox('Show technical validation details', value=False)
    if ADMIN:
        st.divider(); st.subheader('AI assistant (admin)')
        provider = st.radio('Provider', ['Claude (Anthropic)', 'Gemini (Google)'], key='provider')
        if provider == 'Gemini (Google)':
            st.text_input('Gemini API key', type='password', key='gem_key_input', help='Or set GEMINI_API_KEY in secrets.toml')
            model_name = st.text_input('Model', 'gemini-3.5-flash-lite', help='Model names change; check Google AI Studio.')
        else:
            st.text_input('Anthropic API key', type='password', key='api_key_input', help='Or set ANTHROPIC_API_KEY in secrets.toml')
            model_name = st.text_input('Model', 'claude-sonnet-5-5')
    else:
        has_g = cfg('GEMINI_API_KEY') or cfg('GOOGLE_API_KEY'); has_a = cfg('ANTHROPIC_API_KEY')
        provider = cfg('AI_PROVIDER') or ('Gemini (Google)' if has_g and not has_a else 'Claude (Anthropic)')
        model_name = cfg('AI_MODEL') or ('gemini-3.5-flash-lite' if provider == 'Gemini (Google)' else 'claude-sonnet-5-5')
    if st.button('Refresh data and refit'): st.cache_data.clear(); st.rerun()

# ============================================================ load everything
with st.spinner('Loading market data and fitting models (first run takes ~30 s)...'):
    RES = {tk: analyze(tk, years) for tk in ASSETS}
if any(v is None for v in RES.values()):
    st.error('Could not download enough market data. Check your connection and use Refresh.'); st.stop()
A = RES[sel]; FG = fear_greed(); NW = news()

_nu = datetime.now(timezone.utc); _nl = _nu.astimezone(ZoneInfo(disp_tz))
hero_time = f'{_nu:%b %d, %H:%M} UTC' if disp_tz == 'UTC' else f'{_nl:%b %d, %H:%M} {_nl.tzname()} / {_nu:%H:%M} UTC'
st.markdown(f"""<div class="hero"><div><div class="hero-t">Crypto Price Forecasting &amp; Risk Analytics</div>
<div class="hero-s">Probabilistic price forecasts, volatility and Value-at-Risk for digital assets</div></div>
<div class="hero-r"><span class="badge live">● Live data</span><div class="hero-time">{hero_time}</div></div></div>""",
            unsafe_allow_html=True)

cols = st.columns(3)
for c, (tk, nm) in zip(cols, ASSETS.items()):
    c.metric(f'{nm} ({tk})', f"${RES[tk]['live']:,.2f}", f"{RES[tk]['chg']*100:+.2f}% today (UTC)", help='Change since 00:00 UTC, the start of the current UTC day.')

now_utc = datetime.now(timezone.utc); DZ = ZoneInfo(disp_tz); now_d = now_utc.astimezone(DZ)
SESS_ROWS = []
for _nm, _tzn, _sess in MARKETS:
    _st, _verb, _ts = market_status(now_utc, _tzn, _sess)
    SESS_ROWS.append(dict(name=_nm, tz=_tzn, sessions=_sess, status=_st, verb=_verb, ts=_ts))

t_dash, t_fc, t_ai, t_risk, t_ev, t_about = st.tabs([':material/dashboard: Dashboard', ':material/trending_up: Price Forecast', ':material/smart_toy: AI Assistant', ':material/shield: Risk Lab', ':material/verified: Model validation', ':material/info: About'])

# ============================================================ DASHBOARD
with t_dash:
    left, right = st.columns([2, 1])
    with left, st.container(border=True):
        st.subheader(f'Price movement: {ASSETS[sel]}')
        T = technicals(A['raw']).tail(150)
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[.6, .2, .2], vertical_spacing=.03)
        fig.add_trace(go.Candlestick(x=T.index, open=T.Open, high=T.High, low=T.Low, close=T.Close, name='Price'), 1, 1)
        fig.add_trace(go.Scatter(x=T.index, y=T.SMA20, name='SMA 20', line=dict(width=1.2)), 1, 1)
        fig.add_trace(go.Scatter(x=T.index, y=T.SMA50, name='SMA 50', line=dict(width=1.2)), 1, 1)
        fig.add_trace(go.Bar(x=T.index, y=T.HIST, name='MACD hist', marker_color=np.where(T.HIST >= 0, '#3fb950', '#f85149')), 2, 1)
        fig.add_trace(go.Scatter(x=T.index, y=T.MACD, name='MACD', line=dict(width=1)), 2, 1)
        fig.add_trace(go.Scatter(x=T.index, y=T.SIG, name='Signal', line=dict(width=1)), 2, 1)
        fig.add_trace(go.Scatter(x=T.index, y=T.RSI, name='RSI 14', line=dict(width=1.2)), 3, 1)
        for lv in (30, 70): fig.add_hline(y=lv, line_dash='dot', line_width=.8, row=3, col=1)
        fig.update_layout(height=620, margin=dict(t=10, b=10), xaxis_rangeslider_visible=False, legend=dict(orientation='h', y=1.03))
        st.plotly_chart(fig, width='stretch')

    with right:
        with st.container(border=True):
            st.subheader('Risk Forecast Engine')
            for tk, nm in ASSETS.items():
                a = RES[tk]
                st.markdown(f"**{nm}** &nbsp; daily volatility **{a['sigma']:.2f}%** (about {a['sigma']*np.sqrt(365):.0f}% a year) {a['trend']}  \n"
                            f"90% range **${a['lo']:,.0f} – ${a['hi']:,.0f}** &nbsp;|&nbsp; regime **{a['reg']}**"
                            + (' &nbsp; ⚠️ anomaly' if a['anom'] else ''))
            st.caption('Probabilistic ranges for the next daily close (UTC); see the Price Forecast tab. Measured calibration: the 90% range '
                       'contained the realised return 89.5% of the time for BTC (91.6% ETH, 92.4% BNB), out-of-sample. Volatility is the daily standard deviation of returns; '
                       'annualised = daily x sqrt(365). The regime (Low, Normal, High, Extreme) is relative to each asset\'s own history, not an absolute risk rating.')
        with st.container(border=True):
            st.subheader('Market sentiment')
            if FG:
                v, lab, hist = FG
                gf = go.Figure(go.Indicator(mode='gauge+number', value=v, title={'text': f'Fear & Greed: {lab}'},
                    gauge={'axis': {'range': [0, 100]}, 'bar': {'color': '#2f81f7'},
                           'steps': [{'range': [0, 25], 'color': '#7a1f1f'}, {'range': [25, 45], 'color': '#7a4a1f'},
                                     {'range': [45, 55], 'color': '#555'}, {'range': [55, 75], 'color': '#3b6b2a'},
                                     {'range': [75, 100], 'color': '#1f7a3a'}]}))
                gf.update_layout(height=230, margin=dict(t=50, b=0, l=20, r=20)); st.plotly_chart(gf, width='stretch')
            else:
                st.info('Fear & Greed index unavailable right now.')
            if len(NW):
                ms = NW.sent.mean(); st.metric('Average headline sentiment (VADER)', f'{ms:+.2f}',
                                               'positive' if ms > .05 else 'negative' if ms < -.05 else 'neutral', delta_color='off')
            st.caption('Sentiment is shown as market context, not as a trading signal.')

    with st.container(border=True):
        st.subheader('Global market sessions')
        st.caption(f'Times shown in {disp_label}. Now: {now_d:%a %d %b, %H:%M}. Crypto trades 24/7; traditional market sessions are shown as context.')
        cl, cr = st.columns([1, 1])
        with cl:
            ICON = {'open': '🟢 Open', 'lunch': '🟡 Lunch break', 'closed': '🔴 Closed'}
            rows = []
            for r in SESS_ROWS:
                abbr = now_utc.astimezone(ZoneInfo(r['tz'])).tzname()
                rows.append({'Market': r['name'], 'Status': ICON[r['status']],
                             'Next event': f"{r['verb']} {r['ts'].astimezone(DZ):%a %H:%M} (in {fmt_delta(r['ts'] - now_utc)})",
                             'Local hours': ' + '.join(f'{o}-{c}' for o, c in r['sessions']) + f' {abbr}'})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        with cr:
            day0 = now_d.replace(hour=0, minute=0, second=0, microsecond=0); day1 = day0 + timedelta(days=1)
            palette = ['#2f81f7', '#a371f7', '#3fb950', '#f0883e', '#db61a2']
            figm = go.Figure()
            for i, r in enumerate(SESS_ROWS):
                for a, b in market_intervals(r['tz'], r['sessions'], now_utc):
                    a2, b2 = max(a, day0), min(b, day1)
                    if a2 < b2:
                        figm.add_trace(go.Bar(y=[r['name']], x=[(b2 - a2).total_seconds()/3600], base=[(a2 - day0).total_seconds()/3600],
                                              orientation='h', marker_color=palette[i % 5], showlegend=False,
                                              hovertemplate=f"{r['name']}<br>{a2:%H:%M}-{b2:%H:%M}<extra></extra>"))
            figm.add_vline(x=(now_d - day0).total_seconds()/3600, line_dash='dash', line_color='#f85149')
            figm.update_layout(height=260, margin=dict(t=10, b=10, l=10, r=10), barmode='overlay',
                               xaxis=dict(range=[0, 24], tickvals=list(range(0, 25, 3)), ticktext=[f'{h:02d}:00' for h in range(0, 25, 3)]),
                               yaxis=dict(autorange='reversed'))
            st.plotly_chart(figm, width='stretch')
        st.caption('Regular sessions, Monday to Friday. Public holidays and early closes are not included, and US extended/overnight '
                   'sessions are not shown. Verify with each exchange.')

    with st.container(border=True):
        st.subheader('News alerts and announcements')
        if len(NW) == 0:
            st.info('No headlines available (feeds unreachable).')
        else:
            alerts = NW[NW.tags.apply(len) > 0].head(6); rest = NW[NW.tags.apply(len) == 0].head(6)
            for _, r in pd.concat([alerts, rest]).iterrows():
                dot = '🟢' if r.sent > .2 else '🔴' if r.sent < -.2 else '⚪'
                tg = ' '.join(f'`{t}`' for t in r.tags)
                st.markdown(f'{dot} [{r.title}]({r.link}) — *{r.source}* {tg}')

# ============================================================ PRICE FORECAST
MODEL_FC = None
with t_fc:
    st.subheader(f'Price forecast: {ASSETS[sel]}')
    st.caption('Forecasts refer to the next daily close (UTC) after the last completed day. They are probabilistic: a median plus ranges that '
               'widen with the horizon. The forecast distribution comes from a GJR-GARCH model refit on fresh data.')
    chg_med = (A['med']/A['last'] - 1)*100
    c = st.columns(2)
    c[0].metric('Last completed close', f"${A['last']:,.0f}")
    kpi(c[1], 'Median forecast (next close)', f"${A['med']:,.0f}", f'{chg_med:+.2f}%', delta_color='off')
    c = st.columns(2)
    c[0].metric('80% range', f"${A['lo80']:,.0f} to ${A['hi80']:,.0f}")
    c[1].metric('90% range', f"${A['lo']:,.0f} to ${A['hi']:,.0f}")
    st.caption(f"Ranges are centred on the last completed daily close (${A['last']:,.0f}, {A['d'].index[-1]:%d %b} UTC), not on the live price, "
               'and are symmetric in log terms, so the percentage distances above and below differ slightly.')
    c = st.columns(3)
    c[0].metric('Model-implied P(close higher)', f"{A['p_up']*100:.1f}%", help='Probability from the forecast distribution. Values near 50% mean the model sees no meaningful direction.')
    kpi(c[1], 'Daily volatility (1 sigma)', f"±{A['sigma']:.2f}%", f"about {A['sigma']*np.sqrt(365):.0f}% annualised", delta_color='off')
    kpi(c[2], 'Volatility regime', A['reg'], A['trend'], delta_color='off', help='Relative to this asset\'s own history (percentile of past forecast volatility), not an absolute risk rating.')

    fp = A['fan_prices']; fut = [A['d'].index[-1] + pd.Timedelta(days=i) for i in range(1, 8)]; xs = [A['d'].index[-1]] + fut
    hist = A['d'].Close.iloc[-60:]
    ff = go.Figure(go.Scatter(x=hist.index, y=hist.values, name='Close', line=dict(width=2)))
    for (ihi, ilo, nm, col) in ((6, 0, '90% range', 'rgba(47,129,247,.15)'), (4, 2, '50% range', 'rgba(47,129,247,.30)')):
        ff.add_trace(go.Scatter(x=xs, y=[A['last']] + list(fp[ihi]), line=dict(width=0), showlegend=False, hoverinfo='skip'))
        ff.add_trace(go.Scatter(x=xs, y=[A['last']] + list(fp[ilo]), fill='tonexty', fillcolor=col, line=dict(width=0), name=nm))
    ff.add_trace(go.Scatter(x=xs, y=[A['last']] + list(fp[3]), name='Median forecast', line=dict(color='#f0883e', width=2, dash='dash')))
    ff.update_layout(title='7-day forecast fan (ranges widen with the horizon)', height=380, margin=dict(t=50, b=10), yaxis_title='USD')
    st.plotly_chart(ff, width='stretch')
    ft = pd.DataFrame({'Day': [f'+{i}' for i in range(1, 8)], 'Date (UTC)': [x.strftime('%a %d %b') for x in fut],
                       'Median': [f'${v:,.0f}' for v in fp[3]], '80% range': [f'${a_:,.0f} to ${b_:,.0f}' for a_, b_ in zip(fp[1], fp[5])],
                       '90% range': [f'${a_:,.0f} to ${b_:,.0f}' for a_, b_ in zip(fp[0], fp[6])]})
    st.dataframe(ft, hide_index=True, width='stretch')

    st.markdown('#### Neural-network forecasts (original semester models)')
    if sel not in OLD_MODELS:
        st.info(f'No original neural-network model with a matching scaler is available for {ASSETS[sel]} (available: Bitcoin and Ethereum).')
    else:
        try:
            MODEL_FC = old_model_forecast(sel)
        except Exception as e:
            st.info(f'Neural-network forecasts are unavailable in this environment ({type(e).__name__}). They need TensorFlow plus the model and scaler files in the models folder.')
        if MODEL_FC == {}:
            st.info('Model or scaler files were not found in the models folder.')
        if MODEL_FC:
            rows = [{'Method': 'Naive (last close)', 'Next close': f"${A['last']:,.0f}", 'vs last close': '0.00%'},
                    {'Method': 'GARCH median', 'Next close': f"${A['med']:,.0f}", 'vs last close': f'{chg_med:+.2f}%'}]
            for nm, r_ in MODEL_FC.items():
                rows.append({'Method': nm, 'Next close': f"${r_['next']:,.0f}", 'vs last close': f"{(r_['next']/A['last'] - 1)*100:+.2f}%"})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
            tr = []
            for nm, r_ in MODEL_FC.items():
                mape = np.mean(np.abs((r_['actual'] - r_['pred'])/r_['actual']))*100; mape_n = np.mean(np.abs((r_['actual'] - r_['prev'])/r_['actual']))*100
                hit = np.mean(np.sign(r_['pred'] - r_['prev']) == np.sign(r_['actual'] - r_['prev']))*100
                tr.append({'Model': nm, 'MAPE, last 60 days': f'{mape:.2f}%', 'Naive MAPE': f'{mape_n:.2f}%', 'Direction hit rate': f'{hit:.0f}%',
                           'Trained on data to': r_['run_end'], 'Feature match': f"{r_['gap']:.1f}% gap"})
            st.markdown('**Track record (last 60 days, one-day-ahead):**'); st.dataframe(pd.DataFrame(tr), hide_index=True, width='stretch')
            if max(r_['gap'] for r_ in MODEL_FC.values()) > 2:
                st.warning('The feature formulas could not be matched closely to the original scaler for at least one model, so its accuracy figures may be unreliable.')
            fm = go.Figure(); r0 = list(MODEL_FC.values())[0]
            fm.add_trace(go.Scatter(x=r0['dates'], y=r0['actual'], name='Actual', line=dict(color='#e6edf3', width=2)))
            fm.add_trace(go.Scatter(x=r0['dates'], y=r0['prev'], name='Naive', line=dict(dash='dot')))
            for nm, r_ in MODEL_FC.items(): fm.add_trace(go.Scatter(x=r_['dates'], y=r_['pred'], name=nm))
            fm.update_layout(title='Predicted vs actual close, last 60 days', height=340, margin=dict(t=50, b=10)); st.plotly_chart(fm, width='stretch')
            st.caption('A forecast is only useful if it beats the naive line. The track record shows how each model performed recently. '
                       'Forecasts are not trading signals.')

# ============================================================ AI ASSISTANT
def build_context():
    L = [f'Now: {pd.Timestamp.now(tz="UTC"):%Y-%m-%d %H:%M} UTC. User position size ${capital:,.0f}; target annual vol {target_ann}%.']
    for tk, a in RES.items():
        w = min(1.0, target_ann/np.sqrt(365)/a['sigma'])
        L.append(f"{tk}: live ${a['live']:,.2f} ({a['chg']*100:+.2f}% since 00:00 UTC); next-day vol forecast {a['sigma']:.2f}% "
                 f"({a['trend']}, {a['reg']} regime, {a['pct']*100:.0f}th pct); 90% range ${a['lo']:,.0f}-${a['hi']:,.0f}; "
                 f"VaR95 {a['var95']*100:.2f}%, VaR99 {a['var99']*100:.2f}%; vol-target exposure {w*100:.0f}%; "
                 f"anomaly today: {a['anom']} ({a['anom30']} flagged in last 30d).")
    L.append('Market sessions now (regular hours, display tz ' + disp_tz + '): ' + '; '.join(
        f"{r['name']} {r['status']} ({r['verb']} {r['ts'].astimezone(DZ):%a %H:%M})" for r in SESS_ROWS))
    L.append(f"Price forecast ({sel}, next daily close): median ${A['med']:,.0f}, 80% range ${A['lo80']:,.0f}-${A['hi80']:,.0f}, 90% range ${A['lo']:,.0f}-${A['hi']:,.0f}; model-implied P(higher close) {A['p_up']*100:.1f}%.")
    if MODEL_FC: L.append('Neural-network next-close forecasts (BTC): ' + '; '.join(f"{k} ${v['next']:,.0f}" for k, v in MODEL_FC.items()))
    if FG: L.append(f'Fear & Greed index: {FG[0]} ({FG[1]}).')
    if len(NW):
        L.append('Recent headlines (sentiment): ' + ' | '.join(f'{r.title} ({r.sent:+.2f}) {r.tags}' for _, r in NW.head(8).iterrows()))
    return '\n'.join(L)

SYSTEM = ("You are the assistant inside a crypto RISK analytics dashboard. Use ONLY the live data and project evidence "
          "below; do not invent numbers. Explain finance and statistics terms simply. You may explain the forecasts and ranges shown "
          "on the dashboard and their track record, always stressing uncertainty, but do not invent your own predictions and never tell the user to buy, sell or hold. "
          "Validation found no statistically reliable edge in predicting price direction, so forecasts are probabilistic ranges and not trading signals. Forecast ranges refer to the next daily close "
          "(UTC) after the last completed day; do not call it 'tomorrow'. Mention that this is not financial advice when relevant. "
          "Be concise (under 200 words unless asked for more).\n\n" + EVIDENCE + "\n\nLIVE DASHBOARD DATA:\n")

QUICK = {'Explain today\'s risk': 'Explain the current risk picture for the focus asset in plain language.',
         'What is VaR?': 'What does the 1-day VaR on this dashboard mean, using the current numbers?',
         'What does this platform cover?': 'Explain what this platform does and what it does not do.',
         'Summarise the news': 'Summarise the recent headlines and whether any matter for risk.'}

with t_ai:
    st.subheader(':material/smart_toy: AI Assistant')
    st.caption('Answers are grounded in the live numbers on this dashboard. It will not give price predictions or trading advice.')
    key = get_api_key(provider)
    if not key:
        st.info(f'Admin: add your {provider} API key in the sidebar (open the app with ?admin=1) or in secrets.toml.' if ADMIN
                else 'The AI assistant is not available right now.')
    st.session_state.setdefault('chat', [])
    qc = st.columns(len(QUICK))
    for c, (lbl, q) in zip(qc, QUICK.items()):
        if c.button(lbl, key='q_' + lbl): st.session_state['pending'] = q
    for m in st.session_state.chat:
        with st.chat_message(m['role']): st.markdown(m['content'])
    prompt = st.chat_input('Ask about the dashboard, risk metrics or the project...') or st.session_state.pop('pending', None)
    if prompt:
        st.session_state.chat.append({'role': 'user', 'content': prompt})
        with st.chat_message('user'): st.markdown(prompt)
        with st.chat_message('assistant'):
            if not key:
                reply = f'Please add your {provider} API key (admin sidebar).' if ADMIN else 'The assistant is currently unavailable.'
            elif sum(1 for m in st.session_state.chat if m['role'] == 'user') > MAX_Q:
                reply = f'The question limit for this session ({MAX_Q}) has been reached. Please try again later.'
            else:
                try:
                    ctx = SYSTEM + f'Focus asset: {sel}\n' + build_context()
                    hist = [{'role': m['role'], 'content': m['content']} for m in st.session_state.chat[-10:]]
                    if provider == 'Gemini (Google)':
                        reply = ask_gemini(key, model_name, ctx, hist)
                    else:
                        import anthropic
                        resp = anthropic.Anthropic(api_key=key).messages.create(model=model_name, max_tokens=700, system=ctx, messages=hist)
                        reply = resp.content[0].text
                except Exception as e:
                    reply = f'Sorry, the assistant request failed: {type(e).__name__}: {e}'
            st.markdown(reply)
        st.session_state.chat.append({'role': 'assistant', 'content': reply})

# ============================================================ RISK LAB
with t_risk:
    st.subheader(f'Risk lab: {ASSETS[sel]}')
    w = min(1.0, target_ann/np.sqrt(365)/A['sigma'])
    c = st.columns(4)
    kpi(c[0], '1-day VaR 95%', f"{A['var95']*100:.2f}%", f"≈ ${capital*A['var95']:,.0f} on your position", delta_color='off')
    kpi(c[1], '1-day VaR 99%', f"{A['var99']*100:.2f}%", f"≈ ${capital*A['var99']:,.0f} on your position", delta_color='off')
    kpi(c[2], 'Vol-targeted exposure', f'{w*100:.0f}%', f'≈ ${capital*w:,.0f} of ${capital:,.0f}', delta_color='off')
    kpi(c[3], 'Anomaly flag', 'YES' if A['anom'] else 'No', f"{A['anom30']} flagged in last 30d", delta_color='off')
    if A['anom'] or A['reg'] == 'Extreme':
        st.error('⚠️ Abnormal conditions. In our tests flagged days had ~1.7x larger average moves. Treat forecasts with extra caution.')
    sr = A['d'].Close.pct_change().dropna().iloc[-window:]
    eq = (1 + sr).cumprod(); dd = eq/eq.cummax() - 1; v95 = sr.quantile(.05)
    c = st.columns(5)
    c[0].metric('Ann. volatility', f'{sr.std()*np.sqrt(365)*100:.1f}%'); c[1].metric('Sharpe (rf=0)', f'{sr.mean()/sr.std()*np.sqrt(365):.2f}')
    c[2].metric('Max drawdown', f'{dd.min()*100:.1f}%'); c[3].metric('Hist. VaR 95%', f'{v95*100:.2f}%')
    c[4].metric('Hist. CVaR 95%', f'{sr[sr <= v95].mean()*100:.2f}%')
    g = A['g']; cv = g['cond_vol'].iloc[-365:]; roll = g['r'].rolling(20).std().iloc[-365:]
    f2 = go.Figure(); f2.add_trace(go.Scatter(x=cv.index, y=cv, name='GARCH conditional vol'))
    f2.add_trace(go.Scatter(x=roll.index, y=roll, name='20-day rolling std', line=dict(dash='dot')))
    f2.update_layout(title='Daily volatility (%), last 365 days', height=300, margin=dict(t=50, b=10)); st.plotly_chart(f2, width='stretch')
    f3 = go.Figure(go.Scatter(x=dd.index, y=dd*100, fill='tozeroy', name='Drawdown'))
    f3.update_layout(title=f'Buy-and-hold drawdown, last {window} days (%)', height=280, margin=dict(t=50, b=10)); st.plotly_chart(f3, width='stretch')
    rr = g['r'].iloc[-365:]; cvv = g['cond_vol'].reindex(rr.index); sc = np.sqrt((A['nu'] - 2)/A['nu'])
    b95 = (rr < A['mu'] + cvv*tdist.ppf(.05, A['nu'])*sc).mean()*100; b99 = (rr < A['mu'] + cvv*tdist.ppf(.01, A['nu'])*sc).mean()*100
    st.caption(f'In-sample calibration, last 365 days: 95% VaR breached on {b95:.1f}% of days (target 5%), 99% on {b99:.1f}% (target 1%). '
               'Out-of-sample results are in the Model validation tab.')

# ============================================================ MODEL VALIDATION
with t_ev:
    st.subheader('Model validation')
    st.caption('Out-of-sample validation of the risk models on about 1,600 days (BTC-USD, walk-forward: models are refit on past data only).')
    c = st.columns(4)
    kpi(c[0], '95% VaR breach rate (BTC)', '5.11%', 'target 5%', delta_color='off')
    kpi(c[1], '99% VaR breach rate (BTC)', '0.74%', 'target 1%', delta_color='off')
    kpi(c[2], '90% range coverage (BTC)', '89.5%', 'target 90%', delta_color='off')
    kpi(c[3], 'Volatility error, BTC (QLIKE)', '2.82', 'baseline 2.99 (lower is better)', delta_color='off')
    _cal = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calibration.csv')
    if os.path.exists(_cal):
        try:
            st.markdown('**Calibration by asset (walk-forward, out of sample)**'); st.dataframe(pd.read_csv(_cal), hide_index=True, width='stretch')
        except Exception:
            pass
    else:
        st.caption('Headline figures are for Bitcoin. A per-asset table (BTC, ETH, BNB) appears here when calibration.csv is placed next to app.py.')
    st.markdown('Observed breach rates match the stated confidence levels (Kupiec coverage test not rejected), and the volatility model '
                'is more accurate than a simple rolling-window baseline.')
    with st.expander('VaR backtest details (Bitcoin, notebook 02 run, 1,602 days)'):
        st.dataframe(pd.DataFrame({'Violation rate': ['5.06%', '4.56%', '1.87%', '0.62%', '1.37%', '0.50%'], 'Target': ['5%', '5%', '5%', '1%', '1%', '1%'],
            'Kupiec p': ['0.918', '0.409', '<0.001', '0.104', '0.155', '0.026'], 'Christoffersen p': ['0.025', '0.006', 'n/a', '0.050', '0.307', 'n/a']},
            index=['GARCH 95%', 'Hist. sim 95%', 'Constant normal 95%', 'GARCH 99%', 'Hist. sim 99%', 'Constant normal 99%']), width='stretch')
        st.caption('Kupiec p > 0.05: breach rate consistent with target. Christoffersen p: independence of breaches; GARCH shows mild clustering at 95% (p = 0.025); in the latest run to 22 Dec 2026, breaches cluster more (p = 0.011 at 95%, 0.002 at 99%).')
    with st.expander('Volatility forecast accuracy'):
        st.dataframe(pd.DataFrame({'QLIKE (lower better)': [2.79, 2.96], 'Corr. with |return|': [0.165, 0.123]}, index=['GJR-GARCH-t', 'Rolling 20d std']), width='stretch')  # Bitcoin, notebook 02 run
    with st.expander('Risk-managed exposure (volatility targeting) vs buy-and-hold'):
        st.dataframe(pd.DataFrame({'Ann. return %': [26.9, 19.5, 21.6, 19.6], 'Ann. vol %': [47.5, 35.7, 40.3, 35.1], 'Sharpe': [0.74, 0.68, 0.69, 0.69],
            'Max DD %': [-53.1, -48.6, -52.3, -50.6], 'CVaR95 daily %': [-5.42, -4.17, -4.69, -4.08]},
            index=['Buy & hold', 'Vol-target (GARCH)', 'Vol-target (rolling std)', 'Vol-target + anomaly cut']), width='stretch')
        st.caption('Out-of-sample, 10 bps costs. Volatility targeting reduced volatility, tail loss and drawdown; Sharpe was not improved in this strongly trending sample (one asset, one period).')
    if tech:
        st.divider(); st.subheader('Technical details: price and direction forecasting (research results)')
        st.markdown('**1. Price models vs naive baseline** (BTC-USD test period)')
        st.dataframe(pd.DataFrame({'RMSE ($)': [1818, 21998, 1815], 'MAPE (%)': [1.51, 21.70, 1.51], 'R2': [0.9905, -0.39, 0.9905],
            'Direction acc. (%)': [np.nan, 50.7, 51.8]}, index=['Naive (tomorrow = today)', 'LSTM, price target', 'LSTM, return target']), width='stretch')
        st.caption('Walk-forward (4 folds): average skill vs naive about -0.15%; direction accuracy about 49%. High R2 on raw price mostly reflects autocorrelation.')
        st.markdown('**2. Direction forecasting, with and without macro and sentiment features** (pooled out-of-sample)')
        st.dataframe(pd.DataFrame({'Direction acc. (%)': [50.5, 50.3, 51.0, 49.5], 'IC': [0.012, 0.012, 0.009, -0.000], 'p vs majority': [0.53, 0.47, 0.37, 0.82]},
            index=['XGBoost price-only (best)', 'XGBoost + macro', 'XGBoost + macro + sentiment', 'LSTM']), width='stretch')
        st.caption('No model showed a statistically significant edge in predicting direction. For this reason forecasts are shown as probabilistic ranges with track records, not as trading signals.')

# ============================================================ ABOUT
with t_about:
    st.markdown("""
### About this platform
Crypto Price Forecasting & Risk Analytics: probabilistic price forecasts, volatility and Value-at-Risk for Bitcoin, Ethereum and BNB,
with market context and an AI assistant that explains the numbers.

### Important limits
- Price forecasts are **probabilistic ranges, not trading recommendations**. Validation found no statistically reliable edge in predicting price direction.
- VaR is **not a worst-case loss**. Sudden events (hacks, regulation, exchange outages) can cause moves beyond any statistical forecast.
- Prices come from Yahoo Finance and may be delayed. Headline sentiment (VADER with a crypto word list and event weights) is a heuristic context indicator, not an input to the forecasts, and it can disagree with the Fear & Greed index.
- Volatility figures are daily (annualised = daily x sqrt(365)). The regime label is relative to each asset's own history.

*Analytics for information only. Not investment, legal or tax advice. Digital assets are highly volatile and you can lose most or all of your investment.*
""")
    with st.expander('Methodology (full details in the project report)'):
        st.markdown("""
- **Volatility:** GJR-GARCH(1,1) with Student-t errors on daily returns, refit on fresh data.
- **Price ranges and VaR:** from the forecast return distribution (simulation for multi-day ranges).
- **Neural-network forecasts:** LSTM (90-day window) and GRU (60-day window) on 12 technical features, scored against a naive baseline.
- **Anomaly detection:** Isolation Forest on return, volatility, trading-range and volume features.
- **Exposure:** min(1, target volatility / forecast volatility), long-only, no leverage.
- **Validation:** walk-forward out-of-sample tests with Kupiec and Christoffersen backtests.
""")

st.markdown('<div class="footer">Analytics for information only. Not investment advice. Digital assets are volatile; past performance does not guarantee future results.</div>',
            unsafe_allow_html=True)
