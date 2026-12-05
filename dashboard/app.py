import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from failure_simulator import SENSOR_GROUPS, inject_failure
from reconstruction import build_features, temp_features, time_split

st.set_page_config(page_title="SensorGuard AI", layout="wide")

st.markdown("""
<style>
:root { --ink:#17251f; --muted:#66766e; --line:#dfe8e2; --paper:#f4f7f4; --green:#176b4b; --mint:#dcefe4; }
.stApp { background:var(--paper); color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#14251f; border-right:1px solid #243b32; }
[data-testid="stSidebar"] * { color:#eaf3ed; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color:#b8c9bf; font-size:.78rem; font-weight:600; }
[data-testid="stSidebar"] [data-baseweb="select"] > div, [data-testid="stSidebar"] [data-baseweb="slider"] { background:#20372d; border-color:#355245; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#a9bbb0; }
.block-container { max-width:1440px; padding-top:2.1rem; padding-bottom:3.5rem; }
h1,h2,h3 { color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; letter-spacing:-.035em; }
h1 { font-size:2.15rem !important; font-weight:800 !important; margin:0; }
h2 { font-size:1.35rem !important; font-weight:750 !important; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:14px; padding:1rem 1.1rem; box-shadow:0 3px 12px rgba(20,48,34,.035); }
[data-testid="stMetricLabel"] p { color:var(--muted); font-size:.78rem; font-weight:650; }
[data-testid="stMetricValue"] { color:var(--ink); font-weight:750; }
[data-testid="stAlert"] { border-radius:10px; }
.eyebrow { color:var(--green); font:600 .72rem ui-monospace,SFMono-Regular,Menlo,monospace; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.5rem; }
.hero { display:flex; justify-content:space-between; align-items:flex-end; gap:2rem; padding:1.45rem 1.65rem; background:linear-gradient(115deg,#fff 0%,#edf5ef 100%); border:1px solid var(--line); border-radius:18px; margin-bottom:1.15rem; }
.hero-copy { max-width:760px; }
.hero-sub { color:var(--muted); margin:.5rem 0 0; font-size:.91rem; line-height:1.55; }
.hero-tag { flex:0 0 auto; border:1px solid #c7dfd0; background:#e3f2e8; color:#176b4b; border-radius:999px; padding:.52rem .8rem; font:500 .7rem ui-monospace,SFMono-Regular,Menlo,monospace; letter-spacing:.06em; }
.hero-tag.alert { border-color:#f0d4ad; background:#fff1dc; color:#895319; }
.hero-tag.recovered { border-color:#c7dfd0; background:#e3f2e8; color:#176b4b; }
.hero-tag.normal { border-color:#cbd9e7; background:#eaf1f8; color:#385c7d; }
.section-kicker { color:var(--muted); font:500 .7rem ui-monospace,SFMono-Regular,Menlo,monospace; text-transform:uppercase; letter-spacing:.12em; margin:1.3rem 0 .65rem; }
.status-title { font-size:1rem; font-weight:750; letter-spacing:-.02em; margin-bottom:.5rem; }
.status-meta { color:var(--muted); font:500 .68rem ui-monospace,SFMono-Regular,Menlo,monospace; text-transform:uppercase; letter-spacing:.07em; margin-top:.65rem; }
.stPlotlyChart { background:#fff; border:1px solid var(--line); border-radius:16px; padding:.4rem .45rem; box-shadow:0 3px 12px rgba(20,48,34,.035); }
div[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--line); border-radius:14px; background:#fff; }
.scenario-strip { display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.8rem 1rem; background:#fff; border:1px solid var(--line); border-left:4px solid #188052; border-radius:12px; margin:.75rem 0 1rem; color:#43554b; font-size:.86rem; }
.scenario-strip.alert { border-left-color:#c97938; }
.scenario-strip strong { color:var(--ink); }
.scenario-copy { flex:1; }
.scenario-meta { flex:0 0 auto; color:#5d6d63; font:500 .68rem ui-monospace,SFMono-Regular,Menlo,monospace; }
@media (max-width:800px) { .hero { align-items:flex-start; flex-direction:column; gap:1rem; } h1 { font-size:1.65rem !important; } }
</style>
""", unsafe_allow_html=True)

PRIMARY = {"vibration": "vib_rms", "acoustic": "acoustic_db", "temperature": "temp_c"}
UNITS = {"vibration": "mm/s", "acoustic": "dB", "temperature": "°C"}


@st.cache_resource
def load_everything():
    healthy = pd.read_csv(ROOT / "data" / "healthy_features.csv")
    tr, te = time_split(len(healthy))
    out = {}
    for sensor in SENSOR_GROUPS:
        b = joblib.load(ROOT / "models" / f"recon_{sensor}.joblib")
        if sensor == "temperature":
            X = temp_features(healthy, b["inputs"], b["mu"], b["sd"])
        else:
            X = build_features(healthy, b["inputs"])
        pred = np.asarray(b["model"].predict(X.iloc[te].values)).reshape(len(te), -1)
        col = PRIMARY[sensor]
        j = b["columns"].index(col)
        out[sensor] = {
            "pred": pred[:, j],
            "halfwidth": float(b["interval_halfwidth"][j]),
            "inputs": b["inputs"],
            "baseline": float(healthy.loc[tr, col].mean()),
            "confidence": b.get("confidence", "normal"),
        }
    return healthy, te, out


healthy, te, models = load_everything()
print("\n--- FULL TEST MODEL EVALUATION ---")

for sensor, info in models.items():
    col = PRIMARY[sensor]
    truth = healthy.iloc[te][col].values

    ai_mae = np.abs(truth - info["pred"]).mean()
    baseline_mae = np.abs(truth - info["baseline"]).mean()

    improvement = (baseline_mae - ai_mae) / baseline_mae * 100

    print(f"\n{sensor.upper()}")
    print(f"AI MAE: {ai_mae:.3f}")
    print(f"Baseline MAE: {baseline_mae:.3f}")
    print(f"Improvement: {improvement:.2f}%")
test_df = healthy.iloc[te].reset_index(drop=True)
n = len(test_df)
total_min = n // 60

# ---------------- Sidebar controls ----------------
st.sidebar.markdown('<div class="eyebrow" style="color:#8ed3a9">SENSORGUARD / CONTROL ROOM</div>', unsafe_allow_html=True)
st.sidebar.title("Scenario setup")
st.sidebar.caption("Configure a simulated sensor fault and follow the system response.")
failed_sensor = st.sidebar.selectbox("Sensor that fails", list(SENSOR_GROUPS))
mode = st.sidebar.selectbox("Failure type", ["disconnect", "intermittent"])
start_min, end_min = st.sidebar.slider("Failure window (minutes)", 0, total_min, (20, 60))
now_min = st.sidebar.slider("Current time (minutes)", 0, total_min, 40)
st.sidebar.markdown("---")
st.sidebar.caption("Move the current time through the highlighted window to see detection, reconstruction, and recovery.")

if end_min <= start_min:
    st.warning("Make the failure window longer than zero minutes.")
    st.stop()

observed, mask = inject_failure(test_df, failed_sensor, mode,
                                start_min * 60, end_min * 60, seed=1)
idx = min(int(now_min * 60), n - 1)
t = np.arange(n) / 60.0

sensor_offline = bool(mask[idx])
if sensor_offline:
    state_label, state_class = "FAULT ACTIVE", "alert"
    state_message = f"<strong>{failed_sensor.title()} sensor offline.</strong> The displayed value is reconstructed by the model."
elif now_min >= end_min:
    state_label, state_class = "RECOVERED", "recovered"
    state_message = f"<strong>{failed_sensor.title()} sensor recovered.</strong> Live readings are available again."
elif now_min < start_min:
    state_label, state_class = "MONITORING", "normal"
    state_message = f"<strong>All sensors reporting.</strong> The {failed_sensor} fault window begins at {start_min} minutes."
else:
    state_label, state_class = "SIGNAL AVAILABLE", "normal"
    state_message = f"<strong>{failed_sensor.title()} currently reporting.</strong> Intermittent failure window is active."
scenario_class = "alert" if sensor_offline else ""

st.markdown(f'<div class="hero"><div class="hero-copy"><div class="eyebrow">MOTOR HEALTH / LIVE SIMULATION</div><h1>Sensor continuity monitor</h1><p class="hero-sub">See how the system responds when a sensor goes offline, reconstructs its signal, and returns to measured readings.</p></div><div class="hero-tag {state_class}">● &nbsp; {state_label}</div></div>', unsafe_allow_html=True)
st.caption("Synthetic motor data · held-out test period · one sensor fault at a time. This demonstrates the method and does not establish real-world industrial performance; degradation detection is not implemented.")
st.markdown(f'<div class="scenario-strip {scenario_class}"><span class="scenario-copy">{state_message}</span><span class="scenario-meta">FAULT WINDOW {start_min}–{end_min} MIN &nbsp;·&nbsp; TIME {now_min} MIN</span></div>', unsafe_allow_html=True)

# ---------------- Status cards ----------------
st.markdown('<div class="section-kicker">01 / Sensor status</div>', unsafe_allow_html=True)
cards = st.columns(3)
for card, s in zip(cards, SENSOR_GROUPS):
    col = PRIMARY[s]
    inferred = (s == failed_sensor) and bool(mask[idx])
    with card.container(border=True):
        st.markdown(f'<div class="status-title">{s.title()}</div>', unsafe_allow_html=True)
        if inferred:
            info = models[s]
            st.markdown('<div class="status-meta" style="color:#a15c25">● &nbsp; AI RECONSTRUCTION</div>', unsafe_allow_html=True)
            st.metric(f"{col} ({UNITS[s]})",
                      f"{info['pred'][idx]:.2f}", f"± {info['halfwidth']:.2f}",
                      delta_color="off")
        else:
            st.markdown('<div class="status-meta" style="color:#176b4b">● &nbsp; LIVE MEASUREMENT</div>', unsafe_allow_html=True)
            st.metric(f"{col} ({UNITS[s]})", f"{observed[col].iloc[idx]:.2f}")

# ---------------- Plots ----------------
st.markdown('<div class="section-kicker">02 / Signal timeline</div>', unsafe_allow_html=True)
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                    subplot_titles=[f"{s.title()}: {PRIMARY[s]} ({UNITS[s]})"
                                    for s in SENSOR_GROUPS])
for r, s in enumerate(SENSOR_GROUPS, start=1):
    col = PRIMARY[s]
    sl = slice(0, idx + 1)
    if s == failed_sensor:
        info = models[s]
        recon = np.where(mask, info["pred"], np.nan)
        hw = info["halfwidth"]
        fig.add_trace(go.Scatter(x=t[sl], y=test_df[col].values[sl], name="reference (evaluation only)",
                                 line=dict(color="#b7c4bd", width=1, dash="dash")), row=r, col=1)
        fig.add_trace(go.Scatter(x=t[sl], y=recon[sl] + hw, line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"), row=r, col=1)
        fig.add_trace(go.Scatter(x=t[sl], y=recon[sl] - hw, line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(38,137,91,0.14)",
                                 name="nominal 90% interval", hoverinfo="skip"), row=r, col=1)
        fig.add_trace(go.Scatter(x=t[sl], y=recon[sl], name="AI reconstruction",
                                 line=dict(color="#188052", width=2, dash="dot")), row=r, col=1)
        fig.add_vrect(x0=start_min, x1=end_min, fillcolor="#e7ad58", opacity=0.12,
                      line_width=0, row=r, col=1)
    sensor_colors = {"vibration": "#176b4b", "acoustic": "#39769c", "temperature": "#8763a3"}
    fig.add_trace(go.Scatter(x=t[sl], y=observed[col].values[sl],
                             name=f"{s} measured", line=dict(color=sensor_colors[s], width=1.7)),
                  row=r, col=1)
    fig.add_vline(x=now_min, line_dash="dash", line_color="#bd6b38", line_width=1.5, row=r, col=1)

fig.update_xaxes(range=[0, total_min], title_text="Elapsed time · minutes", row=3, col=1,
                 showgrid=True, gridcolor="#e7ede9", linecolor="#cbd7cf", zeroline=False,
                 tickfont=dict(color="#45574d", size=10), title_font=dict(color="#34483b", size=11))
fig.update_yaxes(showgrid=True, gridcolor="#e7ede9", linecolor="#cbd7cf", zeroline=False,
                 tickfont=dict(color="#45574d", size=10))
fig.update_layout(height=680, margin=dict(t=48, b=52, l=18, r=18),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
                  font=dict(family="Inter, -apple-system, sans-serif", color="#34483b", size=11),
                  legend=dict(orientation="h", y=-0.16, x=0, bgcolor="rgba(255,255,255,0)",
                              font=dict(color="#34483b", size=10)),
                  hovermode="x unified")
for annotation in fig.layout.annotations:
    annotation.font = dict(color="#34483b", size=12, family="Inter, -apple-system, sans-serif")
st.plotly_chart(fig, width="stretch")

# ---------------- Quality of the reconstruction ----------------
info = models[failed_sensor]
col = PRIMARY[failed_sensor]
st.markdown('<div class="section-kicker">03 / Reconstruction quality</div>', unsafe_allow_html=True)
st.subheader(f"{failed_sensor.title()} estimate vs reference")
st.caption("Evaluation is shown only for samples that fall inside the simulated fault window, up to the selected time.")

if info["confidence"] == "low":
    st.warning("Low confidence: temperature reconstruction is only a rough estimate, "
               "and its interval is very wide.")
st.caption(f"Rebuilt from: {', '.join(info['inputs'])} sensor features.")

m = mask[: idx + 1]
if m.any():
    truth = test_df[col].values[: idx + 1][m]
    est = info["pred"][: idx + 1][m]
    mae = np.abs(truth - est).mean()
    naive = np.abs(truth - info["baseline"]).mean()
    cov = (np.abs(truth - est) <= info["halfwidth"]).mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("AI error (MAE)", f"{mae:.3f} {UNITS[failed_sensor]}")
    c2.metric("Baseline error (training average)", f"{naive:.3f} {UNITS[failed_sensor]}")
    c3.metric("Truth inside interval", f"{cov:.0%}")

    if now_min >= end_min:
        st.success(f"Sensor recovered. Checking the AI estimate against the real readings: "
                   f"it was off by {mae:.2f} {UNITS[failed_sensor]} on average, and the real "
                   f"value was inside the interval {cov:.0%} of the time. "
                   f"(Automatic recalibration is future work.)")
else:
    st.info("The sensor has not failed yet at this time. Move 'Current time' into the failure window.")
