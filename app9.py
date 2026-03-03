"""
CBDR Strategy Engine v4 — Auto-Detecting Adaptive Signal Generator
===================================================================
Full backtest + auto-detects today's conditions from data + adaptive sizing.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings, json, io
warnings.filterwarnings("ignore")

st.set_page_config(page_title="CBDR Strategy Engine", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.main .block-container{padding-top:1rem;max-width:1440px}
.mc{background:linear-gradient(135deg,#1a1a2e,#16213e);border:1px solid #0f3460;
border-radius:12px;padding:1rem .8rem;text-align:center;color:#e0e0e0;min-height:110px}
.mc h3{color:#00d4ff;font-size:.78rem;margin-bottom:.2rem;text-transform:uppercase;letter-spacing:.5px}
.mc .val{color:#fff;font-size:1.3rem;font-weight:700;word-break:break-all}
.profit{color:#00e676!important}.loss{color:#ff5252!important}
div[data-testid="stSidebar"]{background-color:#0d1117}
.sb{background:#1a1a2e;border-left:4px solid #00d4ff;padding:1rem;border-radius:0 8px 8px 0;margin:.5rem 0}
.eb{background:#1a1a2e;border-left:4px solid #ff9800;padding:1rem;border-radius:0 8px 8px 0;margin:.5rem 0;font-size:.9rem}
.signal-card{background:linear-gradient(135deg,#0d2137,#162447);border:2px solid #00d4ff;
border-radius:16px;padding:1.5rem;margin:.5rem 0}
.signal-bull{border-color:#00e676}.signal-bear{border-color:#ff5252}.signal-wait{border-color:#ff9800}
.factor-row{display:flex;justify-content:space-between;padding:8px 12px;border-bottom:1px solid #1e3a5f;align-items:center}
.factor-name{color:#ccc;font-size:.88rem}.factor-val{font-weight:700;font-size:.85rem}
.factor-pos{color:#00e676}.factor-neg{color:#ff5252}.factor-neutral{color:#ff9800}
.detected-box{background:linear-gradient(135deg,#0a1628,#132240);border:1px solid #1e3a5f;
border-radius:12px;padding:1rem;margin:.3rem 0}
.detected-box .label{color:#888;font-size:.75rem;text-transform:uppercase;letter-spacing:.5px;margin-bottom:2px}
.detected-box .value{color:#fff;font-size:1.1rem;font-weight:600}
.detected-box .sub{color:#00d4ff;font-size:.8rem}
.price-level{background:linear-gradient(135deg,#0d2137,#162447);border-radius:12px;padding:1.2rem;
text-align:center;margin:.3rem 0;border:1px solid #1e3a5f}
.price-level .plabel{color:#888;font-size:.75rem;text-transform:uppercase;margin-bottom:4px}
.price-level .pprice{font-size:1.4rem;font-weight:700}
.price-level .pdelta{font-size:.8rem;margin-top:2px}
.entry-price{border-color:#00d4ff}.entry-price .pprice{color:#00d4ff}
.sl-price{border-color:#ff5252}.sl-price .pprice{color:#ff5252}
.tp-price{border-color:#00e676}.tp-price .pprice{color:#00e676}
.summary-text{background:#0d1117;border:1px solid #1e3a5f;border-radius:12px;padding:1.2rem;
color:#ddd;font-size:.95rem;line-height:1.7;margin:.5rem 0}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# ASSETS
# ═══════════════════════════════════════════════
ASSETS = {
    "Gold (XAUUSD)":{"ticker":"GC=F","spread":0.3},
    "EUR/USD":{"ticker":"EURUSD=X","spread":0.00012},
    "GBP/USD":{"ticker":"GBPUSD=X","spread":0.00015},
    "USD/JPY":{"ticker":"JPY=X","spread":0.015},
    "GBP/JPY":{"ticker":"GBPJPY=X","spread":0.025},
    "AUD/USD":{"ticker":"AUDUSD=X","spread":0.00014},
    "Silver (XAGUSD)":{"ticker":"SI=F","spread":0.02},
    "US Oil (WTI)":{"ticker":"CL=F","spread":0.03},
    "S&P 500":{"ticker":"ES=F","spread":0.5},
    "NASDAQ 100":{"ticker":"NQ=F","spread":0.75},
    "BTC/USD":{"ticker":"BTC-USD","spread":15},
}

# ═══════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_data(ticker, period_days):
    import yfinance as yf
    end = datetime.now()
    # Yahoo limits hourly data to ~730 days; try full then fallback
    max_days = min(period_days + 10, 729)
    for attempt_days in [max_days, 365, 180, 90]:
        try:
            start = end - timedelta(days=attempt_days)
            df = yf.download(ticker, start=start, end=end, interval="1h", progress=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df.index = df.index.tz_localize(None) if df.index.tz is None else df.index.tz_convert(None)
                if len(df) > 20:
                    return df
        except Exception:
            continue
    st.error(f"Could not fetch data for {ticker}. Try a shorter period or upload CSV.")
    return pd.DataFrame()

def load_csv(f):
    try:
        df = pd.read_csv(f, parse_dates=True)
        dc = [c for c in df.columns if any(k in c.lower() for k in ["date","time"])]
        if dc: df.index = pd.to_datetime(df[dc[0]]); df.drop(columns=dc, inplace=True, errors="ignore")
        else: df.index = pd.to_datetime(df.iloc[:,0]); df = df.iloc[:,1:]
        cm = {}
        for c in df.columns:
            cl = c.lower().strip()
            if "open" in cl: cm[c]="Open"
            elif "high" in cl: cm[c]="High"
            elif "low" in cl: cm[c]="Low"
            elif "close" in cl: cm[c]="Close"
        df.rename(columns=cm, inplace=True); return df
    except: return pd.DataFrame()

# ═══════════════════════════════════════════════
# ENGINE
# ═══════════════════════════════════════════════
class CBDREngine:
    def __init__(self, df, gmt_offset=3, spread=0.3, sl_mode="range",
                 sl_multiplier=1.0, tp_sd=2.0, risk_per_trade=1.0,
                 initial_capital=10000.0, sr_lookback=20):
        self.df = df.copy(); self.gmt_offset = gmt_offset; self.spread = spread
        self.sl_mode = sl_mode; self.sl_multiplier = sl_multiplier
        self.tp_sd = tp_sd; self.risk_per_trade = risk_per_trade
        self.initial_capital = initial_capital; self.sr_lookback = sr_lookback
        self.cbdr_start_utc = (23 - gmt_offset) % 24
        self.cbdr_end_utc = (3 - gmt_offset) % 24
        self.session_start_utc = self.cbdr_end_utc
        self.session_end_utc = self.cbdr_start_utc

    def _sr(self, df_slice):
        if len(df_slice)<10: return {"supports":[],"resistances":[]}
        h,l = df_slice["High"].values, df_slice["Low"].values
        s,r = [],[]
        for i in range(2,len(l)-2):
            if l[i]<=l[i-1] and l[i]<=l[i-2] and l[i]<=l[i+1] and l[i]<=l[i+2]: s.append(l[i])
            if h[i]>=h[i-1] and h[i]>=h[i-2] and h[i]>=h[i+1] and h[i]>=h[i+2]: r.append(h[i])
        return {"supports":s[-5:],"resistances":r[-5:]}

    def _cc(self, o, h, l, c):
        body=abs(c-o); fr=h-l if h!=l else .0001; br=body/fr
        uw=h-max(o,c); lw=min(o,c)-l
        return {"is_green":c>o,"is_red":c<o,"is_doji":br<.1,"is_large_body":br>.7,
                "is_small_body":br<.3,"body_ratio":br,"body_size":body,"range_size":fr}

    def _near_sr(self, price, levels, tol=0.3):
        for lv in levels:
            if lv>0 and abs(price-lv)/lv*100<tol: return True, lv
        return False, None

    def _session(self, day_df):
        if self.cbdr_start_utc > self.cbdr_end_utc:
            return day_df[(day_df["hour"]>=self.session_start_utc)&(day_df["hour"]<self.session_end_utc)]
        return day_df[(day_df["hour"]>=self.session_start_utc)&(day_df["hour"]<self.session_end_utc)]

    # ═══ AUTO-DETECT latest CBDR conditions from data ═══
    def detect_latest(self, trades_list=None):
        """Reads actual data to auto-fill all signal conditions."""
        df = self.df.copy()
        if df.empty: return None
        df["date"] = df.index.date; df["hour"] = df.index.hour
        dates = sorted(df["date"].unique())
        if len(dates) < 3: return None

        # Find most recent day with valid CBDR candles
        cbdr = pd.DataFrame(); attempt_date = None
        for d in reversed(dates[-5:]):
            dd = df[df["date"]==d]
            pi = dates.index(d)-1; pd2 = dates[pi] if pi>=0 else None
            if self.cbdr_start_utc > self.cbdr_end_utc:
                late = df[df["date"]==pd2][lambda x:x["hour"]>=self.cbdr_start_utc] if pd2 else pd.DataFrame()
                early = dd[dd["hour"]<self.cbdr_end_utc] if self.cbdr_end_utc>0 else pd.DataFrame()
                cbdr = pd.concat([late, early])
            else:
                cbdr = dd[(dd["hour"]>=self.cbdr_start_utc)&(dd["hour"]<self.cbdr_end_utc)]
            if len(cbdr)>=2:
                attempt_date = d; break
        if attempt_date is None: return None

        dd = df[df["date"]==attempt_date]
        rh=cbdr["High"].max(); rl=cbdr["Low"].min(); rs=rh-rl
        if rs<=0: return None

        fc=cbdr.iloc[0]; lc=cbdr.iloc[-1]
        f_cls=self._cc(fc["Open"],fc["High"],fc["Low"],fc["Close"])
        l_cls=self._cc(lc["Open"],lc["High"],lc["Low"],lc["Close"])

        # S/R from lookback
        try:
            fi=df.index.get_indexer([cbdr.index[0]],method="nearest")[0]
            sr=self._sr(df.iloc[max(0,fi-self.sr_lookback*24):fi])
        except: sr={"supports":[],"resistances":[]}
        ns,ns_lv=self._near_sr(rl,sr["supports"])
        nr,nr_lv=self._near_sr(rh,sr["resistances"])

        # Check session for breakout already happened
        sess=self._session(dd)
        bdir=None; retest=None; entry_close=None
        if len(sess)>=1:
            for j in range(len(sess)):
                c=sess.iloc[j]
                if c["Close"]>rh and bdir is None:
                    bdir="bullish"
                    for k in range(j+1,min(j+8,len(sess))):
                        rc=sess.iloc[k]
                        if rc["Low"]<=rh: retest=True; entry_close=rc["Close"]; break
                    if retest is None: retest=False; entry_close=c["Close"]
                    break
                elif c["Close"]<rl and bdir is None:
                    bdir="bearish"
                    for k in range(j+1,min(j+8,len(sess))):
                        rc=sess.iloc[k]
                        if rc["High"]>=rl: retest=True; entry_close=rc["Close"]; break
                    if retest is None: retest=False; entry_close=c["Close"]
                    break

        # Bias from backtest trades
        pdd=None; pwb="neutral"; pmb="neutral"
        if trades_list and len(trades_list)>0:
            pdd=trades_list[-1].get("direction")
            r5=[t["direction"] for t in trades_list[-5:]]
            b5=r5.count("bullish"); e5=r5.count("bearish")
            pwb="bullish" if b5>e5 else("bearish" if e5>b5 else "neutral")
            r20=[t["direction"] for t in trades_list[-20:]]
            b20=r20.count("bullish"); e20=r20.count("bearish")
            pmb="bullish" if b20>e20 else("bearish" if e20>b20 else "neutral")

        current_price=df.iloc[-1]["Close"]
        csl=cbdr.index[0]+timedelta(hours=self.gmt_offset)
        cel=cbdr.index[-1]+timedelta(hours=self.gmt_offset)

        return {
            "date":attempt_date, "day_of_week":pd.Timestamp(attempt_date).day_name(),
            "range_high":round(rh,2),"range_low":round(rl,2),"range_size":round(rs,2),
            "first_candle_green":f_cls["is_green"],"first_candle_large_body":f_cls["is_large_body"],
            "first_body_ratio":round(f_cls["body_ratio"],3),
            "last_candle_green":l_cls["is_green"],"last_candle_large_body":l_cls["is_large_body"],
            "last_body_ratio":round(l_cls["body_ratio"],3),
            "near_support":ns,"support_level":round(ns_lv,2) if ns_lv else None,
            "near_resistance":nr,"resistance_level":round(nr_lv,2) if nr_lv else None,
            "support_levels":[round(x,2) for x in sr["supports"]],
            "resistance_levels":[round(x,2) for x in sr["resistances"]],
            "breakout_detected":bdir is not None,"direction":bdir,
            "retest_entry":retest,"entry_candle_close":round(entry_close,2) if entry_close else None,
            "prev_day_dir":pdd,"prev_week_bias":pwb,"prev_month_bias":pmb,
            "current_price":round(current_price,2),
            "cbdr_candles":len(cbdr),"session_candles":len(sess),
            "cbdr_window":f"{csl.strftime('%Y-%m-%d %H:%M')} → {cel.strftime('%H:%M')} GMT+{self.gmt_offset}",
        }

    # ═══ BACKTEST ═══
    def run_backtest(self):
        df=self.df.copy()
        if df.empty: return {"trades":[],"daily_ranges":[],"equity_curve":[]}
        df["date"]=df.index.date; df["hour"]=df.index.hour
        dates=sorted(df["date"].unique())
        trades,ranges,equity=[],[],self.initial_capital
        eq_curve=[(df.index[0],equity)]
        prev_trade_dir=None

        for i,date in enumerate(dates):
            dd=df[df["date"]==date]
            if len(dd)<4: continue
            pd2=dates[i-1] if i>0 else None

            if self.cbdr_start_utc>self.cbdr_end_utc:
                late=df[df["date"]==pd2][lambda x:x["hour"]>=self.cbdr_start_utc] if pd2 else pd.DataFrame()
                early=dd[dd["hour"]<self.cbdr_end_utc] if self.cbdr_end_utc>0 else pd.DataFrame()
                cbdr=pd.concat([late,early])
            else:
                cbdr=dd[(dd["hour"]>=self.cbdr_start_utc)&(dd["hour"]<self.cbdr_end_utc)]
            if len(cbdr)<2: continue

            rh=cbdr["High"].max(); rl=cbdr["Low"].min(); rs=rh-rl
            if rs<=0: continue
            fc=cbdr.iloc[0]; lc=cbdr.iloc[-1]
            f_cls=self._cc(fc["Open"],fc["High"],fc["Low"],fc["Close"])
            l_cls=self._cc(lc["Open"],lc["High"],lc["Low"],lc["Close"])
            sd1u=rh+rs; sd2u=rh+2*rs; sd1l=rl-rs; sd2l=rl-2*rs

            try:
                fi=df.index.get_indexer([cbdr.index[0]],method="nearest")[0]
                sr=self._sr(df.iloc[max(0,fi-self.sr_lookback*24):fi])
            except: sr={"supports":[],"resistances":[]}
            ns,_=self._near_sr(rl,sr["supports"]); nr,_=self._near_sr(rh,sr["resistances"])

            r5=[t["direction"] for t in trades[-5:]] if trades else []
            b5=r5.count("bullish"); e5=r5.count("bearish")
            pwb="bullish" if b5>e5 else("bearish" if e5>b5 else "neutral")
            r20=[t["direction"] for t in trades[-20:]] if trades else []
            b20=r20.count("bullish"); e20=r20.count("bearish")
            pmb="bullish" if b20>e20 else("bearish" if e20>b20 else "neutral")

            sess=self._session(dd)
            if len(sess)<2:
                ranges.append({"date":date,"range_high":rh,"range_low":rl,"range_size":rs,
                    "breakout":"none","trade_taken":False,"first_candle":f_cls,"last_candle":l_cls,
                    "near_support":ns,"near_resistance":nr,"sd1_upper":sd1u,"sd1_lower":sd1l,
                    "sd2_upper":sd2u,"sd2_lower":sd2l,"day_of_week":pd.Timestamp(date).day_name()})
                continue

            bdir=None; retest=None; ep=None; et=None
            for j in range(len(sess)):
                c=sess.iloc[j]
                if c["Close"]>rh and bdir is None:
                    bdir="bullish"
                    for k in range(j+1,min(j+8,len(sess))):
                        rc=sess.iloc[k]
                        if rc["Low"]<=rh: ep=rc["Close"]+self.spread; et=sess.index[k]; retest=True; break
                    if retest is None: ep=c["Close"]+self.spread; et=sess.index[j]; retest=False
                    break
                elif c["Close"]<rl and bdir is None:
                    bdir="bearish"
                    for k in range(j+1,min(j+8,len(sess))):
                        rc=sess.iloc[k]
                        if rc["High"]>=rl: ep=rc["Close"]-self.spread; et=sess.index[k]; retest=True; break
                    if retest is None: ep=c["Close"]-self.spread; et=sess.index[j]; retest=False
                    break

            sd_rej=False; rej_lv=None
            if bdir and ep and et:
                try:
                    eidx=sess.index.get_loc(et); rem=sess.iloc[eidx:]
                    for r in range(len(rem)):
                        rc=rem.iloc[r]; rcl=self._cc(rc["Open"],rc["High"],rc["Low"],rc["Close"])
                        if bdir=="bullish":
                            if rc["High"]>=sd1u and rcl["is_doji"]: sd_rej=True; rej_lv="SD1"; break
                            if rc["High"]>=sd2u and rcl["is_doji"]: sd_rej=True; rej_lv="SD2"; break
                        else:
                            if rc["Low"]<=sd1l and rcl["is_doji"]: sd_rej=True; rej_lv="SD1"; break
                            if rc["Low"]<=sd2l and rcl["is_doji"]: sd_rej=True; rej_lv="SD2"; break
                except: pass

            if bdir and ep and et:
                sld=rs*0.5*self.sl_multiplier if self.sl_mode=="half_range" else rs*self.sl_multiplier
                tpd=rs*self.tp_sd
                if bdir=="bullish": slp=ep-sld; tpp=ep+tpd
                else: slp=ep+sld; tpp=ep-tpd

                outcome="open"; exp=ep; ext=et; mfe=0; mae=0
                try: eloc=sess.index.get_loc(et)
                except: eloc=0
                rem=sess.iloc[eloc+1:]
                ni=dates.index(date)+1 if date in dates and dates.index(date)+1<len(dates) else None
                if ni:
                    nd=df[df["date"]==dates[ni]]
                    rem=pd.concat([rem,nd[nd["hour"]<self.session_end_utc]])

                for idx in range(len(rem)):
                    cc2=rem.iloc[idx]
                    if bdir=="bullish":
                        mfe=max(mfe,cc2["High"]-ep); mae=max(mae,ep-cc2["Low"])
                        if cc2["Low"]<=slp: outcome="loss";exp=slp;ext=rem.index[idx];break
                        if cc2["High"]>=tpp: outcome="win";exp=tpp;ext=rem.index[idx];break
                    else:
                        mfe=max(mfe,ep-cc2["Low"]); mae=max(mae,cc2["High"]-ep)
                        if cc2["High"]>=slp: outcome="loss";exp=slp;ext=rem.index[idx];break
                        if cc2["Low"]<=tpp: outcome="win";exp=tpp;ext=rem.index[idx];break

                if outcome=="open" and len(rem)>0:
                    exp=rem.iloc[-1]["Close"]; ext=rem.index[-1]
                    outcome="win" if (exp>ep if bdir=="bullish" else exp<ep) else "loss"

                pnl_pts=(exp-ep) if bdir=="bullish" else (ep-exp)
                risk_amt=equity*(self.risk_per_trade/100)
                ps=risk_amt/sld if sld>0 else risk_amt/rs
                pnl_d=pnl_pts*ps; equity+=pnl_d
                r_mult=pnl_pts/sld if sld>0 else 0
                el=et+timedelta(hours=self.gmt_offset); xl=ext+timedelta(hours=self.gmt_offset)
                prev_trade_dir=bdir

                trades.append({
                    "date":date,"day_of_week":pd.Timestamp(date).day_name(),"direction":bdir,
                    "entry_price":round(ep,2),"entry_time_utc":str(et),"entry_time_local":str(el),
                    "exit_price":round(exp,2),"exit_time_utc":str(ext),"exit_time_local":str(xl),
                    "sl_price":round(slp,2),"tp_price":round(tpp,2),
                    "outcome":outcome,"pnl_points":round(pnl_pts,2),"pnl_dollar":round(pnl_d,2),
                    "r_multiple":round(r_mult,2),"range_size":round(rs,2),
                    "range_high":round(rh,2),"range_low":round(rl,2),
                    "sd_rejection":sd_rej,"rejection_level":rej_lv,"retest_entry":retest,
                    "max_favorable_excursion":round(mfe,2),"max_adverse_excursion":round(mae,2),
                    "first_candle_green":f_cls["is_green"],
                    "first_candle_body_ratio":round(f_cls["body_ratio"],3),
                    "first_candle_large_body":f_cls["is_large_body"],
                    "last_candle_green":l_cls["is_green"],
                    "last_candle_body_ratio":round(l_cls["body_ratio"],3),
                    "last_candle_large_body":l_cls["is_large_body"],
                    "near_support":ns,"near_resistance":nr,
                    "equity_after":round(equity,2),"position_size":round(ps,4),
                    "prev_day_dir":prev_trade_dir,
                    "prev_week_bias":pwb,"prev_month_bias":pmb,
                })
                eq_curve.append((ext,equity))

            ranges.append({"date":date,"range_high":rh,"range_low":rl,"range_size":rs,
                "breakout":bdir or "none","trade_taken":bdir is not None,
                "first_candle":f_cls,"last_candle":l_cls,
                "near_support":ns,"near_resistance":nr,"sd1_upper":sd1u,"sd1_lower":sd1l,
                "sd2_upper":sd2u,"sd2_lower":sd2l,"day_of_week":pd.Timestamp(date).day_name()})

        return {"trades":trades,"daily_ranges":ranges,"equity_curve":eq_curve,"final_equity":equity}


# ═══════════════════════════════════════════════
# CONDITION SCORER
# ═══════════════════════════════════════════════
class ConditionScorer:
    def __init__(self, trades_df):
        self.tdf=trades_df; self.factors={}
        self.base_wr=0; self.base_r=0
        if not trades_df.empty:
            self.base_wr=(trades_df["outcome"]=="win").mean()
            self.base_r=trades_df["r_multiple"].mean()
            self._build()

    def _edge(self, mask, label):
        s=self.tdf[mask]
        if len(s)<5: return None
        wr=(s["outcome"]=="win").mean(); ar=s["r_multiple"].mean(); n=len(s)
        conf=min(1.0,n/30)
        return {"label":label,"wr":wr,"avg_r":ar,"wr_edge":wr-self.base_wr,
                "r_edge":ar-self.base_r,"n":n,"confidence":conf,
                "score":(((wr-self.base_wr)*50)+((ar-self.base_r)*30))*conf}

    def _build(self):
        t=self.tdf
        for k,m,l in [("fg",t["first_candle_green"]==True,"First candle GREEN"),
                       ("fr",t["first_candle_green"]==False,"First candle RED"),
                       ("lg",t["last_candle_green"]==True,"Last candle GREEN"),
                       ("lr",t["last_candle_green"]==False,"Last candle RED"),
                       ("ns",t["near_support"]==True,"Near support"),
                       ("nr2",t["near_resistance"]==True,"Near resistance"),
                       ("nsr",(t["near_support"]==False)&(t["near_resistance"]==False),"No S/R nearby"),
                       ("ret",t["retest_entry"]==True,"Retest entry"),
                       ("imm",t["retest_entry"]==False,"Immediate entry"),
                       ("db",t["direction"]=="bullish","Bullish breakout"),
                       ("dbe",t["direction"]=="bearish","Bearish breakout"),
                       ("flb",t["first_candle_large_body"]==True,"First candle large body"),
                       ("fsb",t["first_candle_large_body"]==False,"First candle small/medium body")]:
            self.factors[k]=self._edge(m,l)

        for day in ["Monday","Tuesday","Wednesday","Thursday","Friday"]:
            self.factors[f"d_{day}"]=self._edge(t["day_of_week"]==day, day)

        if "prev_day_dir" in t.columns:
            for d in ["bullish","bearish"]:
                self.factors[f"al_{d}"]=self._edge((t["direction"]==d)&(t["prev_day_dir"]==d),f"Aligned prev day ({d})")
                self.factors[f"ct_{d}"]=self._edge((t["direction"]==d)&(t["prev_day_dir"]!=d)&(t["prev_day_dir"].notna()),f"Counter prev day ({d})")
        if "prev_week_bias" in t.columns:
            for b in ["bullish","bearish","neutral"]:
                self.factors[f"wb_{b}"]=self._edge(t["prev_week_bias"]==b,f"Week bias: {b}")
        if "prev_month_bias" in t.columns:
            for b in ["bullish","bearish","neutral"]:
                self.factors[f"mb_{b}"]=self._edge(t["prev_month_bias"]==b,f"Month bias: {b}")

        try:
            q=t["range_size"].quantile([.25,.5,.75]); self.rq=q
            self.factors["rq1"]=self._edge(t["range_size"]<=q[.25],"Tight range (Q1)")
            self.factors["rq4"]=self._edge(t["range_size"]>=q[.75],"Wide range (Q4)")
            self.factors["rqm"]=self._edge((t["range_size"]>q[.25])&(t["range_size"]<q[.75]),"Medium range (Q2-Q3)")
        except: self.rq=None

    def score(self, cond):
        active=[]
        def add(key):
            f=self.factors.get(key)
            if f: active.append(f)

        if cond.get("first_candle_green") is not None:
            add("fg" if cond["first_candle_green"] else "fr")
        if cond.get("last_candle_green") is not None:
            add("lg" if cond["last_candle_green"] else "lr")
        if cond.get("near_support"): add("ns")
        elif cond.get("near_resistance"): add("nr2")
        else: add("nsr")
        if cond.get("retest_entry") is not None:
            add("ret" if cond["retest_entry"] else "imm")
        if cond.get("day_of_week"): add(f"d_{cond['day_of_week']}")
        d=cond.get("direction")
        if d: add("db" if d=="bullish" else "dbe")
        if d and cond.get("prev_day_dir"):
            add(f"al_{d}" if d==cond["prev_day_dir"] else f"ct_{d}")
        if cond.get("prev_week_bias"): add(f"wb_{cond['prev_week_bias']}")
        if cond.get("prev_month_bias"): add(f"mb_{cond['prev_month_bias']}")
        if cond.get("first_large_body") is not None:
            add("flb" if cond["first_large_body"] else "fsb")
        rs=cond.get("range_size")
        if rs and self.rq is not None:
            if rs<=self.rq[.25]: add("rq1")
            elif rs>=self.rq[.75]: add("rq4")
            else: add("rqm")

        if not active: return {"total_score":0,"confidence":0,"risk_multiplier":1.0,"factors":[]}
        ts=sum(f["score"] for f in active)
        ac=np.mean([f["confidence"] for f in active])
        rm=max(0.25,min(2.0,1.0+(ts/20)))
        if ac<0.4: rm=1.0+(rm-1.0)*ac
        return {"total_score":round(ts,2),"confidence":round(ac*100,1),
                "risk_multiplier":round(rm,3),
                "factors":sorted(active,key=lambda x:abs(x["score"]),reverse=True)}

    def optimal_tp(self, tdf):
        if tdf.empty: return 2.0, {}
        t=tdf.copy(); t["mfe_sd"]=t["max_favorable_excursion"]/t["range_size"]
        best=1.0; bev=0; tbl={}
        for sd in np.arange(0.5,4.1,0.5):
            rp=(t["mfe_sd"]>=sd).mean(); ev=rp*sd-(1-rp)*1.0
            tbl[sd]={"reach_pct":rp,"ev":ev}
            if ev>bev: bev=ev; best=sd
        return best, tbl


# ═══════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════
def compute_metrics(tdf, ic):
    if tdf.empty: return {}
    total=len(tdf); wins=tdf[tdf["outcome"]=="win"]; losses=tdf[tdf["outcome"]=="loss"]
    wr=len(wins)/total*100; tpnl=tdf["pnl_dollar"].sum()
    aw=wins["pnl_dollar"].mean() if len(wins)>0 else 0
    al=losses["pnl_dollar"].mean() if len(losses)>0 else 0
    ls=losses["pnl_dollar"].sum()
    pf=abs(wins["pnl_dollar"].sum()/ls) if ls!=0 else float("inf")
    rm=tdf["r_multiple"].values; er=np.mean(rm) if len(rm)>0 else 0
    eq=tdf["equity_after"].values; pk=ic; md=mdp=0
    for e in eq:
        if e>pk: pk=e
        d=pk-e; dp=d/pk*100 if pk>0 else 0
        if d>md: md,mdp=d,dp
    sh=np.mean(rm)/np.std(rm) if np.std(rm)>0 else 0
    oc=tdf["outcome"].values; mcw=mcl=cw=cl=0
    for o in oc:
        if o=="win": cw+=1;cl=0;mcw=max(mcw,cw)
        else: cl+=1;cw=0;mcl=max(mcl,cl)
    return {"total_trades":total,"wins":len(wins),"losses":len(losses),
            "win_rate":wr,"total_pnl":tpnl,"avg_win":aw,"avg_loss":al,
            "profit_factor":pf,"expectancy_r":er,"max_drawdown":md,"max_drawdown_pct":mdp,
            "sharpe_ratio":sh,"max_consec_wins":mcw,"max_consec_losses":mcl,
            "avg_r_multiple":np.mean(rm) if len(rm)>0 else 0,
            "avg_pnl_points":tdf["pnl_points"].mean(),
            "avg_range_size":tdf["range_size"].mean(),
            "return_pct":(tpnl/ic)*100,
            "avg_mfe":tdf["max_favorable_excursion"].mean(),
            "avg_mae":tdf["max_adverse_excursion"].mean()}

def seg_analysis(tdf, col, ic):
    if tdf.empty: return pd.DataFrame()
    res=[]
    for v,g in tdf.groupby(col):
        m=compute_metrics(g,ic); m["segment"]=v; res.append(m)
    return pd.DataFrame(res)

def fmt_d(v):
    if abs(v)>=1e6: return f"${v/1e6:,.1f}M"
    elif abs(v)>=1e4: return f"${v/1e3:,.1f}K"
    return f"${v:,.2f}"

# ═══════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════
st.sidebar.markdown("## 📊 CBDR Engine v4")
st.sidebar.markdown("---")
asset_name=st.sidebar.selectbox("**Asset**",list(ASSETS.keys()),index=0)
asset=ASSETS[asset_name]
data_source=st.sidebar.radio("**Data Source**",["Yahoo Finance","Upload CSV"],index=0)
uploaded_file=None
if data_source=="Upload CSV":
    uploaded_file=st.sidebar.file_uploader("Upload hourly OHLC CSV",type=["csv"])
period_options={"1 Month":30,"3 Months":90,"6 Months":180,"1 Year":365,"2 Years":730}
period_label=st.sidebar.selectbox("**Backtest Period**",list(period_options.keys()),index=2)
period_days=period_options[period_label]

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Strategy Parameters")
gmt_offset=st.sidebar.number_input("**GMT Offset**",-12,14,3)
tp_sd=st.sidebar.slider("**Take Profit (SD)**",0.5,5.0,2.0,0.5)
sl_mode=st.sidebar.selectbox("**Stop Loss Mode**",["range","half_range"],index=0)
sl_multiplier=st.sidebar.slider("**SL Multiplier**",0.5,3.0,1.0,0.25)
base_risk=st.sidebar.slider("**Base Risk per Trade (%)**",0.25,5.0,1.0,0.25)
initial_capital=st.sidebar.number_input("**Initial Capital ($)**",1000,1000000,10000,1000)
spread=st.sidebar.number_input("**Spread**",0.0,10.0,float(asset["spread"]),0.01)
sr_lookback=st.sidebar.slider("**S/R Lookback (days)**",5,60,20,5)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎯 Adaptive Sizing")
available_capital=st.sidebar.number_input("**Your Available Capital ($)**",1000,10000000,10000,500)
enable_adaptive=st.sidebar.checkbox("Enable Adaptive Sizing",value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔍 Filters")
f_fg=st.sidebar.checkbox("First candle GREEN only")
f_fr=st.sidebar.checkbox("First candle RED only")
f_ns=st.sidebar.checkbox("Near support only")
f_nr=st.sidebar.checkbox("Near resistance only")
f_rt=st.sidebar.checkbox("Retest entries only")

run_btn=st.sidebar.button("🚀 Run Backtest & Build Model",type="primary",use_container_width=True)

# ═══════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════
st.markdown("# 📈 CBDR Strategy Engine")
cs=(23-gmt_offset)%24; ce=(3-gmt_offset)%24
st.markdown(f"**{asset_name}** | **{period_label}** | CBDR 23:00–03:00 GMT+{gmt_offset} = {cs:02d}:00–{ce:02d}:00 UTC")

if run_btn or "results" in st.session_state:
    if run_btn:
        with st.spinner("Fetching data, backtesting, building model, detecting conditions..."):
            if data_source=="Upload CSV" and uploaded_file: df=load_csv(uploaded_file)
            else: df=fetch_data(asset["ticker"],period_days)
            if df.empty: st.error("No data available. Try a shorter period or upload CSV."); st.stop()
            cutoff=datetime.now()-timedelta(days=period_days)
            df=df[df.index>=cutoff]
            if df.empty:
                st.error("No data in the selected period. Using all available data instead.")
                if data_source=="Upload CSV" and uploaded_file: df=load_csv(uploaded_file)
                else: df=fetch_data(asset["ticker"],period_days)
            if df.empty: st.error("No data."); st.stop()
            actual_days = (df.index[-1] - df.index[0]).days
            if actual_days < period_days - 30:
                st.info(f"Note: Only {actual_days} days of hourly data available (requested {period_days}). Yahoo Finance limits hourly data to ~730 days.")

            engine=CBDREngine(df=df,gmt_offset=gmt_offset,spread=spread,sl_mode=sl_mode,
                sl_multiplier=sl_multiplier,tp_sd=tp_sd,risk_per_trade=base_risk,
                initial_capital=initial_capital,sr_lookback=sr_lookback)
            results=engine.run_backtest()
            tdf=pd.DataFrame(results["trades"])
            scorer=ConditionScorer(tdf) if not tdf.empty else None
            detected=engine.detect_latest(results["trades"])

            st.session_state.update({"results":results,"initial_capital":initial_capital,
                "df":df,"gmt_offset":gmt_offset,"scorer":scorer,"engine":engine,
                "detected":detected})
            if "journal" not in st.session_state: st.session_state["journal"]=[]

    results=st.session_state["results"]; ic=st.session_state["initial_capital"]
    scorer=st.session_state.get("scorer"); detected=st.session_state.get("detected")
    trades_df=pd.DataFrame(results["trades"]); ranges_df=pd.DataFrame(results["daily_ranges"])
    if trades_df.empty: st.warning("No trades generated."); st.stop()

    filt=trades_df.copy()
    if f_fg: filt=filt[filt["first_candle_green"]==True]
    if f_fr: filt=filt[filt["first_candle_green"]==False]
    if f_ns: filt=filt[filt["near_support"]==True]
    if f_nr: filt=filt[filt["near_resistance"]==True]
    if f_rt: filt=filt[filt["retest_entry"]==True]
    if filt.empty: st.warning("No trades match filters."); st.stop()
    metrics=compute_metrics(filt,ic)

    def mc(col,title,value,fmt="auto",cs2=False):
        if fmt=="dollar": d=fmt_d(value)
        elif fmt=="pct": d=f"{value:.1f}%"
        elif fmt=="int": d=str(int(value))
        elif fmt=="r": d=f"{value:.2f}R"
        else: d=f"{value:.2f}" if isinstance(value,float) else str(value)
        cc=""
        if cs2 and isinstance(value,(int,float)): cc="profit" if value>0 else("loss" if value<0 else "")
        col.markdown(f'<div class="mc"><h3>{title}</h3><div class="val {cc}">{d}</div></div>',unsafe_allow_html=True)

    c1,c2,c3,c4,c5,c6=st.columns(6)
    mc(c1,"Trades",metrics["total_trades"],"int"); mc(c2,"Win Rate",metrics["win_rate"],"pct")
    mc(c3,"Total P&L",metrics["total_pnl"],"dollar",True); mc(c4,"Profit Factor",metrics["profit_factor"])
    mc(c5,"Max DD",metrics["max_drawdown_pct"],"pct"); mc(c6,"Return",metrics["return_pct"],"pct",True)
    st.markdown("<br>",unsafe_allow_html=True)
    c7,c8,c9,c10,c11,c12=st.columns(6)
    mc(c7,"Avg Win",metrics["avg_win"],"dollar",True); mc(c8,"Avg Loss",metrics["avg_loss"],"dollar",True)
    mc(c9,"Sharpe",metrics["sharpe_ratio"]); mc(c10,"Avg R",metrics["avg_r_multiple"],"r")
    mc(c11,"Expectancy",metrics["expectancy_r"],"r"); mc(c12,"Avg Range",metrics["avg_range_size"])
    st.markdown("<br>",unsafe_allow_html=True)

    # ═══ TABS ═══
    tab_sig,tab_jrn,tab_eq,tab_seg,tab_cd,tab_sd,tab_log,tab_tm,tab_sum=st.tabs([
        "🎯 Today's Signal","📓 Trade Journal","📈 Equity & P&L",
        "📊 Segmentation","🕯️ Candles","📐 SD & Range",
        "📋 Trade Log","🗓️ Day/Time","📝 Summary"])

    # ═══════════════════════════════════════════
    # TAB: TODAY'S SIGNAL (auto-detected)
    # ═══════════════════════════════════════════
    with tab_sig:
        st.markdown("### 🎯 Today's Signal — Auto-Detected from Data")

        if detected:
            det = detected
            # ── Show what was auto-detected ──
            st.markdown(f"**Latest CBDR detected:** {det['cbdr_window']} | **{det['day_of_week']}** | Current price: **{det['current_price']:.2f}**")
            st.markdown("---")

            # Row 1: Range and candles (auto-detected, read-only display)
            st.markdown("#### 📊 Auto-Detected Conditions")
            dc1,dc2,dc3,dc4,dc5 = st.columns(5)
            dc1.markdown(f'<div class="detected-box"><div class="label">Range High</div><div class="value">{det["range_high"]:.2f}</div></div>',unsafe_allow_html=True)
            dc2.markdown(f'<div class="detected-box"><div class="label">Range Low</div><div class="value">{det["range_low"]:.2f}</div></div>',unsafe_allow_html=True)
            dc3.markdown(f'<div class="detected-box"><div class="label">Range Size</div><div class="value">{det["range_size"]:.2f} pts</div></div>',unsafe_allow_html=True)

            fc_color = "🟢 Green" if det["first_candle_green"] else "🔴 Red"
            fc_body = "Large" if det["first_candle_large_body"] else f"{'Doji' if det['first_body_ratio']<0.1 else 'Normal'} ({det['first_body_ratio']:.0%})"
            dc4.markdown(f'<div class="detected-box"><div class="label">First Candle (23:00)</div><div class="value">{fc_color}</div><div class="sub">{fc_body}</div></div>',unsafe_allow_html=True)

            lc_color = "🟢 Green" if det["last_candle_green"] else "🔴 Red"
            lc_body = "Large" if det["last_candle_large_body"] else f"{'Doji' if det['last_body_ratio']<0.1 else 'Normal'} ({det['last_body_ratio']:.0%})"
            dc5.markdown(f'<div class="detected-box"><div class="label">Last Candle (02:00)</div><div class="value">{lc_color}</div><div class="sub">{lc_body}</div></div>',unsafe_allow_html=True)

            # Row 2: S/R, breakout, bias
            dc6,dc7,dc8,dc9,dc10 = st.columns(5)

            sr_text = "⚡ Near Support" if det["near_support"] else ("⚡ Near Resistance" if det["near_resistance"] else "— Neutral")
            sr_sub = f"S: {det['support_level']}" if det["support_level"] else (f"R: {det['resistance_level']}" if det["resistance_level"] else "No nearby levels")
            dc6.markdown(f'<div class="detected-box"><div class="label">S/R Context ({sr_lookback}d lookback)</div><div class="value">{sr_text}</div><div class="sub">{sr_sub}</div></div>',unsafe_allow_html=True)

            if det["breakout_detected"]:
                bo_text = f"{'📈 Bullish' if det['direction']=='bullish' else '📉 Bearish'}"
                bo_sub = f"{'Retest confirmed' if det['retest_entry'] else 'Immediate breakout'}"
            else:
                bo_text = "⏳ No breakout yet"
                bo_sub = "Waiting for range break"
            dc7.markdown(f'<div class="detected-box"><div class="label">Breakout Status</div><div class="value">{bo_text}</div><div class="sub">{bo_sub}</div></div>',unsafe_allow_html=True)

            pd_text = f"{'📈 Bullish' if det['prev_day_dir']=='bullish' else '📉 Bearish' if det['prev_day_dir']=='bearish' else '— None'}"
            dc8.markdown(f'<div class="detected-box"><div class="label">Yesterday\'s Bias</div><div class="value">{pd_text}</div></div>',unsafe_allow_html=True)

            pw_text = f"{'📈 Bullish' if det['prev_week_bias']=='bullish' else '📉 Bearish' if det['prev_week_bias']=='bearish' else '➖ Neutral'}"
            dc9.markdown(f'<div class="detected-box"><div class="label">Last Week Bias</div><div class="value">{pw_text}</div><div class="sub">Last 5 trades</div></div>',unsafe_allow_html=True)

            pm_text = f"{'📈 Bullish' if det['prev_month_bias']=='bullish' else '📉 Bearish' if det['prev_month_bias']=='bearish' else '➖ Neutral'}"
            dc10.markdown(f'<div class="detected-box"><div class="label">Last Month Bias</div><div class="value">{pm_text}</div><div class="sub">Last 20 trades</div></div>',unsafe_allow_html=True)

            # S/R levels display
            if det["support_levels"] or det["resistance_levels"]:
                st.markdown(f"**Support levels** ({sr_lookback}d): {', '.join(str(x) for x in det['support_levels']) or 'None found'} | "
                           f"**Resistance levels**: {', '.join(str(x) for x in det['resistance_levels']) or 'None found'}")

            # ── Override section (collapsible) ──
            with st.expander("🔧 Override detected values (optional — for what-if scenarios)"):
                oc1,oc2,oc3=st.columns(3)
                with oc1:
                    ov_day=st.selectbox("Day",["Monday","Tuesday","Wednesday","Thursday","Friday"],
                        index=["Monday","Tuesday","Wednesday","Thursday","Friday"].index(det["day_of_week"]) if det["day_of_week"] in ["Monday","Tuesday","Wednesday","Thursday","Friday"] else 0,key="ov_day")
                    ov_fc=st.selectbox("First candle",["Green","Red"],index=0 if det["first_candle_green"] else 1,key="ov_fc")
                    ov_lc=st.selectbox("Last candle",["Green","Red"],index=0 if det["last_candle_green"] else 1,key="ov_lc")
                with oc2:
                    dir_opts=["Not yet","Bullish","Bearish"]
                    dir_idx=dir_opts.index(det["direction"].capitalize()) if det["direction"] and det["direction"].capitalize() in dir_opts else 0
                    ov_dir=st.selectbox("Direction",dir_opts,index=dir_idx,key="ov_dir")
                    ret_opts=["Not yet","Retest","Immediate"]
                    ret_idx=1 if det["retest_entry"]==True else(2 if det["retest_entry"]==False else 0)
                    ov_ret=st.selectbox("Entry type",ret_opts,index=ret_idx,key="ov_ret")
                with oc3:
                    ov_ns=st.checkbox("Near support",value=det["near_support"],key="ov_ns")
                    ov_nr2=st.checkbox("Near resistance",value=det["near_resistance"],key="ov_nr")
            # Use overrides if changed, else use detected
            use_day = st.session_state.get("ov_day", det["day_of_week"])
            use_fc = st.session_state.get("ov_fc", "Green" if det["first_candle_green"] else "Red") == "Green"
            use_lc = st.session_state.get("ov_lc", "Green" if det["last_candle_green"] else "Red") == "Green"
            ov_dir_val = st.session_state.get("ov_dir", "Not yet")
            use_dir = det["direction"] if ov_dir_val == "Not yet" else ov_dir_val.lower()
            ov_ret_val = st.session_state.get("ov_ret", "Not yet")
            use_ret = det["retest_entry"] if ov_ret_val == "Not yet" else (ov_ret_val == "Retest")
            use_ns = st.session_state.get("ov_ns", det["near_support"])
            use_nr2 = st.session_state.get("ov_nr", det["near_resistance"])

            st.markdown("---")

            # ── Score it ──
            if scorer:
                conditions = {
                    "first_candle_green": use_fc,
                    "last_candle_green": use_lc,
                    "near_support": use_ns,
                    "near_resistance": use_nr2,
                    "retest_entry": use_ret,
                    "day_of_week": use_day,
                    "direction": use_dir,
                    "prev_day_dir": det["prev_day_dir"],
                    "prev_week_bias": det["prev_week_bias"],
                    "prev_month_bias": det["prev_month_bias"],
                    "first_large_body": det["first_candle_large_body"],
                    "range_size": det["range_size"],
                }
                result = scorer.score(conditions)
                opt_tp, tp_tbl = scorer.optimal_tp(filt)

                risk_mult = result["risk_multiplier"] if enable_adaptive else 1.0
                adj_risk = base_risk * risk_mult
                risk_amt = available_capital * (adj_risk / 100)
                rs = det["range_size"]
                sld = rs*0.5*sl_multiplier if sl_mode=="half_range" else rs*sl_multiplier
                tpd = rs * tp_sd
                opt_tpd = rs * opt_tp
                pos_size = risk_amt / sld if sld > 0 else 0

                # Entry/SL/TP
                if use_dir == "bullish":
                    if det["entry_candle_close"]:
                        entry_p = det["entry_candle_close"] + spread
                    else:
                        entry_p = det["range_high"] + spread
                    sl_p = entry_p - sld; tp_p = entry_p + tpd; otp_p = entry_p + opt_tpd
                    sd1_p = det["range_high"] + rs; sd2_p = det["range_high"] + 2*rs
                elif use_dir == "bearish":
                    if det["entry_candle_close"]:
                        entry_p = det["entry_candle_close"] - spread
                    else:
                        entry_p = det["range_low"] - spread
                    sl_p = entry_p + sld; tp_p = entry_p - tpd; otp_p = entry_p - opt_tpd
                    sd1_p = det["range_low"] - rs; sd2_p = det["range_low"] - 2*rs
                else:
                    entry_p = sl_p = tp_p = otp_p = sd1_p = sd2_p = None

                # ── SCORE CARD ──
                score = result["total_score"]
                grade = "A+" if score>8 else("A" if score>5 else("B" if score>2 else("C" if score>-2 else("D" if score>-5 else "F"))))
                sc_cls = "signal-bull" if score>3 else("signal-bear" if score<-3 else "signal-wait")

                st.markdown(f"""
                <div class="signal-card {sc_cls}">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap">
                    <div><h2 style="color:white;margin:0">Score: {score:.1f} — Grade {grade}</h2>
                    <p style="color:#aaa;margin:0">Confidence: {result['confidence']:.0f}% | Based on {metrics['total_trades']} backtest trades</p></div>
                    <div style="text-align:right"><h2 style="color:#00d4ff;margin:0">{adj_risk:.2f}% Risk</h2>
                    <p style="color:#aaa;margin:0">{risk_mult:.2f}x × {base_risk}% base = ${risk_amt:,.0f} risked</p></div>
                </div></div>
                """, unsafe_allow_html=True)

                # ── PRICE LEVELS ──
                if entry_p:
                    st.markdown("#### 📍 Exact Trade Levels")
                    rr = tpd / sld if sld > 0 else 0
                    opt_rr = opt_tpd / sld if sld > 0 else 0

                    pc1,pc2,pc3,pc4,pc5,pc6=st.columns(6)
                    pc1.markdown(f'<div class="price-level entry-price"><div class="plabel">Entry Price</div><div class="pprice">{entry_p:.2f}</div><div class="pdelta">{"Retest" if use_ret else "Breakout"} entry</div></div>',unsafe_allow_html=True)
                    pc2.markdown(f'<div class="price-level sl-price"><div class="plabel">Stop Loss</div><div class="pprice">{sl_p:.2f}</div><div class="pdelta">{sld:.2f} pts | 1R</div></div>',unsafe_allow_html=True)
                    pc3.markdown(f'<div class="price-level tp-price"><div class="plabel">Take Profit ({tp_sd} SD)</div><div class="pprice">{tp_p:.2f}</div><div class="pdelta">+{tpd:.2f} pts | {rr:.1f}R</div></div>',unsafe_allow_html=True)
                    pc4.markdown(f'<div class="price-level tp-price"><div class="plabel">Optimal TP ({opt_tp} SD) ⭐</div><div class="pprice">{otp_p:.2f}</div><div class="pdelta">+{opt_tpd:.2f} pts | {opt_rr:.1f}R</div></div>',unsafe_allow_html=True)
                    pc5.markdown(f'<div class="price-level"><div class="plabel">SD1</div><div class="pprice" style="color:#ff9800">{sd1_p:.2f}</div></div>',unsafe_allow_html=True)
                    pc6.markdown(f'<div class="price-level"><div class="plabel">SD2</div><div class="pprice" style="color:#ff9800">{sd2_p:.2f}</div></div>',unsafe_allow_html=True)

                    st.markdown("#### 💰 Position Sizing")
                    ps1,ps2,ps3,ps4=st.columns(4)
                    ps1.metric("Capital at Risk",f"${risk_amt:,.2f}")
                    ps2.metric("Position Size (units)",f"{pos_size:,.2f}")
                    ps3.metric("R:R Ratio",f"{rr:.1f}:1")
                    ps4.metric("Max Loss if SL Hit",f"${risk_amt:,.2f}")

                # ── TEXT SUMMARY ──
                st.markdown("#### 📝 Decision Summary")
                dir_word = use_dir.upper() if use_dir else "UNKNOWN"
                fc_word = "green" if use_fc else "red"
                lc_word = "green" if use_lc else "red"
                sr_word = "near a support level" if use_ns else ("near a resistance level" if use_nr2 else "in neutral territory (no nearby S/R)")
                ret_word = "with a confirmed retest" if use_ret else "as an immediate breakout"
                bias_words = []
                if det["prev_day_dir"]: bias_words.append(f"yesterday was {det['prev_day_dir']}")
                bias_words.append(f"last 5 trades lean {det['prev_week_bias']}")
                bias_words.append(f"last 20 trades lean {det['prev_month_bias']}")
                bias_text = ", ".join(bias_words)

                pos_factors = [f for f in result["factors"] if f and f["score"]>0.5]
                neg_factors = [f for f in result["factors"] if f and f["score"]<-0.5]
                pos_text = ", ".join([f["label"] for f in pos_factors[:3]]) if pos_factors else "none significantly"
                neg_text = ", ".join([f["label"] for f in neg_factors[:3]]) if neg_factors else "none significantly"

                if entry_p:
                    summary = f"""
**{det['day_of_week']}** — {dir_word} breakout on **{asset_name}**.

**Range:** {det['range_high']:.2f} – {det['range_low']:.2f} ({det['range_size']:.2f} pts). First candle was {fc_word}, last candle was {lc_word}. Range is {sr_word}.

**Entry:** {entry_p:.2f} ({ret_word}). **Stop loss:** {sl_p:.2f} ({sld:.2f} pts from entry). **Take profit:** {tp_p:.2f} ({tpd:.2f} pts, {rr:.1f}R). **Optimal TP:** {otp_p:.2f} ({opt_tpd:.2f} pts, {opt_rr:.1f}R).

**Context:** {bias_text}.

**Score: {score:.1f} (Grade {grade})** — Risk adjusted to **{adj_risk:.2f}%** ({risk_mult:.2f}x base). Risking **${risk_amt:,.2f}** on **{pos_size:,.2f} units**.

**Positive factors:** {pos_text}. **Negative factors:** {neg_text}.

**In backtest**, these combined conditions produced a {result['confidence']:.0f}% confidence signal across {metrics['total_trades']} historical trades with {metrics['win_rate']:.1f}% baseline win rate and {metrics['avg_r_multiple']:.2f}R avg return.
"""
                else:
                    summary = f"""
**{det['day_of_week']}** — **No breakout detected yet** on {asset_name}.

**Range:** {det['range_high']:.2f} – {det['range_low']:.2f} ({det['range_size']:.2f} pts). First candle was {fc_word}, last candle was {lc_word}. Range is {sr_word}.

**Waiting for breakout.** If bullish: watch for close above {det['range_high']:.2f}. If bearish: watch for close below {det['range_low']:.2f}.

**Context:** {bias_text}.

**Pre-breakout score: {score:.1f} (Grade {grade})** — Once direction is confirmed, risk would be **{adj_risk:.2f}%** ({risk_mult:.2f}x base).

**Positive factors so far:** {pos_text}. **Negative factors:** {neg_text}.
"""
                st.markdown(f'<div class="summary-text">{summary}</div>',unsafe_allow_html=True)

                # ── Factor breakdown ──
                st.markdown("#### 🔬 Factor-by-Factor Scoring")
                st.markdown(f"_Baseline: {scorer.base_wr*100:.1f}% WR, {scorer.base_r:.2f}R avg. Factors show edge above/below this._")
                for f in result["factors"]:
                    if f is None: continue
                    sc2=f["score"]
                    cls="factor-pos" if sc2>0.5 else("factor-neg" if sc2<-0.5 else "factor-neutral")
                    edge=f"+{f['wr_edge']*100:.1f}%" if f["wr_edge"]>=0 else f"{f['wr_edge']*100:.1f}%"
                    st.markdown(f'<div class="factor-row"><span class="factor-name">{f["label"]} <span style="color:#555">(n={f["n"]})</span></span>'
                        f'<span class="factor-val {cls}">Score {sc2:+.2f} | WR {f["wr"]*100:.1f}% ({edge}) | Avg R {f["avg_r"]:.2f}</span></div>',unsafe_allow_html=True)

                # Optimal TP table
                if tp_tbl:
                    st.markdown("#### 📐 Optimal TP Analysis")
                    tp_rows=[]
                    for sv,info in tp_tbl.items():
                        pts=rs*sv if rs>0 else metrics["avg_range_size"]*sv
                        price=""
                        if entry_p:
                            if use_dir=="bullish": price=f"{entry_p+pts:.2f}"
                            elif use_dir=="bearish": price=f"{entry_p-pts:.2f}"
                        tp_rows.append({"SD":sv,"% Reaching":f"{info['reach_pct']*100:.1f}%",
                            "Expected R":f"{info['ev']:.2f}R","Points":f"{pts:.1f}",
                            "Price":price,"Best":"⭐" if sv==opt_tp else ""})
                    st.dataframe(pd.DataFrame(tp_rows),use_container_width=True,hide_index=True)

                # Store for journal
                st.session_state["last_signal"]={
                    "date":str(det["date"]),"day":use_day,"direction":use_dir or "pending",
                    "score":score,"grade":grade,"risk_pct":adj_risk,"risk_amt":risk_amt,
                    "range_high":det["range_high"],"range_low":det["range_low"],"range_size":rs,
                    "entry_est":entry_p,"sl":sl_p,"tp":tp_p,"opt_tp":otp_p,
                    "pos_size":pos_size,"summary":summary,
                }

        else:
            st.warning("Could not detect CBDR conditions from data. The most recent data may not contain enough candles for the CBDR window.")

    # ═══ TAB: JOURNAL ═══
    with tab_jrn:
        st.markdown("### 📓 Trade Journal")
        jc1,jc2=st.columns([2,1])
        with jc1:
            if "last_signal" in st.session_state:
                sig=st.session_state["last_signal"]
                _e = f'{sig["entry_est"]:.2f}' if sig["entry_est"] else "TBD"
                _s = f'{sig["sl"]:.2f}' if sig["sl"] else "TBD"
                _t = f'{sig["tp"]:.2f}' if sig["tp"] else "TBD"
                st.markdown(f'<div class="sb"><h4>Latest Signal — {sig["date"]}</h4>'
                    f'<p>Direction: <b>{sig["direction"].upper()}</b> | Score: <b>{sig["score"]:.1f}</b> ({sig["grade"]}) | Risk: <b>{sig["risk_pct"]:.2f}%</b></p>'
                    f'<p>Entry: <b>{_e}</b> | SL: <b>{_s}</b> | TP: <b>{_t}</b></p></div>',unsafe_allow_html=True)
                if st.button("➕ Add Signal to Journal"):
                    st.session_state["journal"].append({
                        "date":sig["date"],"day":sig["day"],"direction":sig["direction"],
                        "score":sig["score"],"grade":sig["grade"],"risk_pct":sig["risk_pct"],
                        "range_size":sig["range_size"],"entry_est":sig["entry_est"],
                        "sl":sig["sl"],"tp":sig["tp"],"pos_size":sig["pos_size"],
                        "actual_entry":None,"actual_exit":None,"actual_outcome":"Pending","actual_pnl":None,"notes":""})
                    st.success("Added!")
        with jc2:
            st.markdown("#### Update Last Entry")
            jrn=st.session_state.get("journal",[])
            if jrn:
                last=jrn[-1]
                ae=st.number_input("Actual Entry",value=last["actual_entry"] or last["entry_est"] or 0.0,format="%.2f",key="je")
                ax=st.number_input("Actual Exit",value=last["actual_exit"] or 0.0,format="%.2f",key="jx")
                ao=st.selectbox("Outcome",["Pending","Win","Loss","Breakeven"],key="jo")
                jn=st.text_input("Notes",value=last.get("notes",""),key="jn")
                if st.button("💾 Update"):
                    jrn[-1].update({"actual_entry":ae,"actual_exit":ax,"actual_outcome":ao,"notes":jn})
                    if ae and ax and ao!="Pending":
                        d=jrn[-1]["direction"]
                        if d=="bullish": jrn[-1]["actual_pnl"]=round((ax-ae)*(jrn[-1]["pos_size"] or 1),2)
                        elif d=="bearish": jrn[-1]["actual_pnl"]=round((ae-ax)*(jrn[-1]["pos_size"] or 1),2)
                    st.success("Updated!")

        if jrn:
            st.markdown("---")
            jdf=pd.DataFrame(jrn)
            st.dataframe(jdf.round(2),use_container_width=True,hide_index=True)
            done=jdf[jdf["actual_outcome"].isin(["Win","Loss"])]
            if not done.empty:
                jw=len(done[done["actual_outcome"]=="Win"]); jl=len(done[done["actual_outcome"]=="Loss"])
                jc1,jc2,jc3=st.columns(3)
                jc1.metric("Journal WR",f"{jw/(jw+jl)*100:.0f}%"); jc2.metric("Completed",jw+jl)
                jc3.metric("Journal P&L",f"${done['actual_pnl'].sum():,.2f}" if done['actual_pnl'].notna().any() else "N/A")
            st.download_button("📥 Download Journal CSV",jdf.to_csv(index=False),"cbdr_journal.csv","text/csv")

    # ═══ TAB: EQUITY ═══
    with tab_eq:
        cl,cr=st.columns([3,2])
        with cl:
            st.markdown("### Equity Curve")
            eqdf=pd.DataFrame(results["equity_curve"],columns=["time","equity"])
            fig=go.Figure(); fig.add_trace(go.Scatter(x=eqdf["time"],y=eqdf["equity"],mode="lines",line=dict(color="#00d4ff",width=2),fill="tozeroy",fillcolor="rgba(0,212,255,0.1)"))
            fig.add_hline(y=ic,line_dash="dash",line_color="gray"); fig.update_layout(template="plotly_dark",height=400,margin=dict(l=20,r=20,t=30,b=20))
            st.plotly_chart(fig,use_container_width=True)
        with cr:
            st.markdown("### P&L Distribution")
            fig=go.Figure()
            fig.add_trace(go.Histogram(x=filt[filt["outcome"]=="win"]["pnl_points"],name="Wins",marker_color="#00e676",opacity=.7,nbinsx=20))
            fig.add_trace(go.Histogram(x=filt[filt["outcome"]=="loss"]["pnl_points"],name="Losses",marker_color="#ff5252",opacity=.7,nbinsx=20))
            fig.update_layout(template="plotly_dark",height=400,barmode="overlay",margin=dict(l=20,r=20,t=30,b=20))
            st.plotly_chart(fig,use_container_width=True)

        fs=filt.sort_values("date"); fs["cum"]=fs["pnl_points"].cumsum()
        st.markdown("### Cumulative P&L")
        fig=go.Figure()
        fig.add_trace(go.Bar(x=fs["date"].astype(str),y=fs["pnl_points"],marker_color=["#00e676" if x>=0 else "#ff5252" for x in fs["pnl_points"]],opacity=.6))
        fig.add_trace(go.Scatter(x=fs["date"].astype(str),y=fs["cum"],line=dict(color="#00d4ff",width=2)))
        fig.update_layout(template="plotly_dark",height=350,margin=dict(l=20,r=20,t=30,b=20))
        st.plotly_chart(fig,use_container_width=True)

        st.markdown("### Drawdown")
        ev=fs["equity_after"].values; pk2=np.maximum.accumulate(np.concatenate([[ic],ev])); dd=(pk2[1:]-ev)/pk2[1:]*100
        fig=go.Figure(); fig.add_trace(go.Scatter(x=fs["date"].astype(str),y=-dd,fill="tozeroy",fillcolor="rgba(255,82,82,0.3)",line=dict(color="#ff5252",width=1)))
        fig.update_layout(template="plotly_dark",height=250,yaxis_title="DD%",margin=dict(l=20,r=20,t=30,b=20))
        st.plotly_chart(fig,use_container_width=True)

    # ═══ TAB: SEGMENTATION ═══
    with tab_seg:
        st.markdown("### Segmentation Analysis")
        for sn,sc2,mp in [("Direction","direction",None),("Day","day_of_week",None),
                          ("Retest","retest_entry",{True:"Retest",False:"Immediate"}),
                          ("SD Rejection","sd_rejection",{True:"Rejection",False:"None"}),
                          ("Prev Week","prev_week_bias",None),("Prev Month","prev_month_bias",None)]:
            if sc2 not in filt.columns: continue
            st.markdown(f"#### By {sn}")
            seg=seg_analysis(filt,sc2,ic)
            if seg.empty: continue
            if mp: seg["segment"]=seg["segment"].map(mp)
            if sc2=="day_of_week":
                do=["Monday","Tuesday","Wednesday","Thursday","Friday"]
                seg["sk"]=seg["segment"].apply(lambda x: do.index(x) if x in do else 99)
                seg=seg.sort_values("sk")
            c1,c2x=st.columns(2)
            with c1:
                fig=go.Figure(data=[go.Bar(x=seg["segment"],y=seg["win_rate"],marker_color="#00d4ff",name="WR"),
                                     go.Bar(x=seg["segment"],y=seg["profit_factor"].clip(upper=10),marker_color="#7c4dff",name="PF")])
                fig.update_layout(template="plotly_dark",height=300,barmode="group"); st.plotly_chart(fig,use_container_width=True)
            with c2x:
                st.dataframe(seg[["segment","total_trades","win_rate","total_pnl","profit_factor","avg_r_multiple","avg_pnl_points"]].round(2),use_container_width=True,hide_index=True)

    # ═══ TAB: CANDLES ═══
    with tab_cd:
        st.markdown("### Candle Analysis")
        cm2={"Green":"#00e676","Red":"#ff5252"}
        for label,src in [("First","first_candle_green"),("Last","last_candle_green")]:
            filt[f"{label.lower()}_color"]=filt[src].map({True:"Green",False:"Red"})
            seg=seg_analysis(filt,f"{label.lower()}_color",ic)
            if not seg.empty:
                st.markdown(f"#### {label} Candle Color")
                c1,c2x=st.columns(2)
                with c1:
                    fig=make_subplots(rows=1,cols=2,subplot_titles=["Win Rate","Avg P&L"])
                    for _,r in seg.iterrows():
                        fig.add_trace(go.Bar(x=[r["segment"]],y=[r["win_rate"]],marker_color=cm2.get(r["segment"],"#888"),showlegend=False),row=1,col=1)
                        fig.add_trace(go.Bar(x=[r["segment"]],y=[r["avg_pnl_points"]],marker_color=cm2.get(r["segment"],"#888"),showlegend=False),row=1,col=2)
                    fig.update_layout(template="plotly_dark",height=300); st.plotly_chart(fig,use_container_width=True)
                with c2x:
                    st.dataframe(seg[["segment","total_trades","win_rate","total_pnl","profit_factor"]].round(2),use_container_width=True,hide_index=True)

    # ═══ TAB: SD ═══
    with tab_sd:
        st.markdown("### SD & Range")
        c1,c2x=st.columns(2)
        with c1:
            fig=go.Figure(data=[go.Histogram(x=filt["range_size"],nbinsx=30,marker_color="#00d4ff",opacity=.8)])
            fig.update_layout(template="plotly_dark",height=350,title="Range Distribution"); st.plotly_chart(fig,use_container_width=True)
        with c2x:
            fig=go.Figure(data=[go.Scatter(x=filt["range_size"],y=filt["pnl_points"],mode="markers",
                marker=dict(color=filt["outcome"].map({"win":"#00e676","loss":"#ff5252"}),size=8,opacity=.7))])
            fig.update_layout(template="plotly_dark",height=350,title="Range vs P&L"); st.plotly_chart(fig,use_container_width=True)

        filt["mfe_sd"]=filt["max_favorable_excursion"]/filt["range_size"]
        fig=go.Figure(data=[go.Histogram(x=filt["mfe_sd"],nbinsx=30,marker_color="#00e676",opacity=.7)])
        for sv in [1,1.5,2,2.5,3]:
            pct=(filt["mfe_sd"]>=sv).mean()*100
            fig.add_vline(x=sv,line_dash="dash",line_color="gray",annotation_text=f"SD{sv}:{pct:.0f}%")
        fig.update_layout(template="plotly_dark",height=400,title="MFE Distribution"); st.plotly_chart(fig,use_container_width=True)

    # ═══ TAB: TRADE LOG ═══
    with tab_log:
        st.markdown("### Trade Log")
        go2=st.session_state.get("gmt_offset",gmt_offset)
        dc2=["date","day_of_week","direction","outcome","entry_time_local","entry_price","exit_time_local","exit_price",
            "sl_price","tp_price","pnl_points","pnl_dollar","r_multiple","range_high","range_low","range_size",
            "retest_entry","sd_rejection","prev_day_dir","prev_week_bias","prev_month_bias","near_support","near_resistance"]
        dc2=[c for c in dc2 if c in filt.columns]
        disp=filt[dc2].copy()
        disp.rename(columns={"entry_time_local":f"entry_GMT+{go2}","exit_time_local":f"exit_GMT+{go2}"},inplace=True)
        st.dataframe(disp,use_container_width=True,hide_index=True,height=600)
        st.download_button("📥 CSV",disp.to_csv(index=False),"cbdr_trades.csv","text/csv")

    # ═══ TAB: TIME ═══
    with tab_tm:
        st.markdown("### Temporal Analysis")
        piv=filt.pivot_table(values="outcome",index="day_of_week",columns="direction",aggfunc=lambda x:(x=="win").mean()*100)
        do=["Monday","Tuesday","Wednesday","Thursday","Friday"]
        piv=piv.reindex([d for d in do if d in piv.index])
        fig=go.Figure(data=go.Heatmap(z=piv.values,x=piv.columns,y=piv.index,colorscale="RdYlGn",
            text=np.round(piv.values,1),texttemplate="%{text}%",textfont=dict(size=14)))
        fig.update_layout(template="plotly_dark",height=350); st.plotly_chart(fig,use_container_width=True)

        try:
            eh=pd.to_datetime(filt["entry_time_local"]).dt.hour
            fig=go.Figure(data=[go.Histogram(x=eh,nbinsx=24,marker_color="#00d4ff")])
            fig.update_layout(template="plotly_dark",height=300,title=f"Entry Hours (GMT+{go2})"); fig.update_xaxes(dtick=1)
            st.plotly_chart(fig,use_container_width=True)
        except: pass

        filt["month"]=pd.to_datetime(filt["date"]).dt.to_period("M").astype(str)
        mo=filt.groupby("month").agg(trades=("outcome","count"),wr=("outcome",lambda x:(x=="win").mean()*100),pnl=("pnl_dollar","sum")).round(2)
        fig=go.Figure(data=[go.Bar(x=mo.index,y=mo["pnl"],marker_color=["#00e676" if x>0 else "#ff5252" for x in mo["pnl"]])])
        fig.update_layout(template="plotly_dark",height=350,title="Monthly P&L"); st.plotly_chart(fig,use_container_width=True)

    # ═══ TAB: SUMMARY ═══
    with tab_sum:
        st.markdown("### 📝 Summary")
        sd2=seg_analysis(filt,"day_of_week",ic); sdr=seg_analysis(filt,"direction",ic)
        bd=sd2.loc[sd2["total_pnl"].idxmax(),"segment"] if not sd2.empty else "N/A"
        wd=sd2.loc[sd2["total_pnl"].idxmin(),"segment"] if not sd2.empty else "N/A"
        bdr=sdr.loc[sdr["win_rate"].idxmax(),"segment"] if not sdr.empty else "N/A"

        filt["mfe_sd"]=filt["max_favorable_excursion"]/filt["range_size"]
        btp=1.0;bs2=0
        for sv in np.arange(0.5,4.1,0.5):
            sc3=(filt["mfe_sd"]>=sv).mean()*sv
            if sc3>bs2: bs2,btp=sc3,sv

        robust=metrics["profit_factor"]>1.2 and metrics["win_rate"]>40 and metrics["expectancy_r"]>0.1
        v="✅ VIABLE" if metrics["total_pnl"]>0 and robust else("⚠️ MARGINAL" if metrics["total_pnl"]>0 else "❌ NOT RECOMMENDED")

        st.markdown(f"""
<div class="sb"><h4>🎯 {v}</h4>
<p><b>{metrics['total_trades']}</b> trades | <b>{metrics['win_rate']:.1f}%</b> WR | PF <b>{metrics['profit_factor']:.2f}</b> |
Return: <b>{fmt_d(metrics['total_pnl'])}</b> ({metrics['return_pct']:.1f}%) | Max DD: <b>{metrics['max_drawdown_pct']:.1f}%</b></p>
<p>Best day: <b>{bd}</b> | Worst: <b>{wd}</b> | Best direction: <b>{bdr}</b> | Optimal TP: <b>{btp:.1f} SD</b></p></div>
<div class="sb"><h4>🎯 Adaptive Model</h4>
<p>10 factors scored from backtest data. Each factor's edge vs baseline is weighted by sample confidence.
Score maps to 0.25x–2.0x risk multiplier. All conditions auto-detected from latest data.</p></div>
        """,unsafe_allow_html=True)

else:
    st.info("👈 Click **Run Backtest & Build Model** to start.")
    st.markdown("""
### v4: Auto-Detecting Signal Engine
- **All conditions auto-detected** from your data — range, candles, S/R, breakout, bias
- **Exact prices** for entry, SL, TP with text summaries explaining every decision
- **10-factor adaptive sizing** adjusts risk based on historical edge
- **Override panel** for what-if scenarios
- **Trade journal** with running P&L tracking
    """)
