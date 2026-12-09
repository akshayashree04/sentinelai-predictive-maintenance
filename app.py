import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
from datetime import datetime, date, timedelta

st.set_page_config(page_title="SentinelAI | Predictive Maintenance", page_icon="⚙️", layout="wide", initial_sidebar_state="expanded")

NAVY = "#14263D"
BLUE = "#2878B5"
TEAL = "#159A91"
GREEN = "#23865B"
AMBER = "#D99A28"
RED = "#C94C4C"
MUTED = "#66758A"
SENSORS = ["temperature", "vibration", "pressure", "current"]
SENSOR_META = {
    "temperature": ("Temperature", "°C", 90),
    "vibration": ("Vibration", "mm/s", 7),
    "pressure": ("Pressure", "bar", 11),
    "current": ("Current", "A", 65),
}

st.markdown("""
<style>
:root { --navy:#14263D; --muted:#66758A; }
.stApp { background:#F4F7FB; color:#1F2937; }
.block-container { padding-top:1.5rem; padding-bottom:2rem; max-width:1550px; }
h1,h2,h3 { color:var(--navy); letter-spacing:-.02em; }
p, label, .stCaption { color:#526174; }
div[data-testid="stMetric"] { background:white; border:1px solid #E4EAF2; padding:16px 18px; border-radius:14px; box-shadow:0 2px 8px rgba(20,38,61,.035); }
div[data-testid="stMetricLabel"] { color:#66758A; }
div[data-testid="stMetricValue"] { color:#14263D; }
section[data-testid="stSidebar"] { background:#14263D; }
section[data-testid="stSidebar"] * { color:#F7FAFC; }
section[data-testid="stSidebar"] div[data-testid="stRadio"] label { padding:5px 2px; }
.stButton>button, .stDownloadButton>button { border-radius:9px; font-weight:600; min-height:2.5rem; }
.stButton>button[kind="primary"] { background:#2878B5; border-color:#2878B5; }
div[data-testid="stAlert"] { border-radius:10px; }
div[data-testid="stDataFrame"] { border:1px solid #E4EAF2; border-radius:10px; overflow:hidden; }
.hero { background:linear-gradient(115deg,#14263D 0%,#244B70 70%,#2878B5 100%); color:white; padding:24px 28px; border-radius:18px; margin-bottom:18px; }
.hero h1 { color:white; margin:0 0 5px 0; }
.hero p { color:#DCE8F4; margin:0; }
.section-note { color:#66758A; font-size:.88rem; }
.pill { display:inline-block; padding:4px 9px; border-radius:20px; font-size:12px; font-weight:700; background:#E8F1FA; color:#245B86; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def demo_data(n=1600, seed=42):
    rng = np.random.default_rng(seed)
    temp = rng.normal(66, 9, n).clip(35, 110)
    vibration = rng.normal(3.2, 1.1, n).clip(.2, 9)
    pressure = rng.normal(7.1, 1, n).clip(2, 12)
    current = rng.normal(41, 7, n).clip(15, 75)
    score = (temp-65)*.025 + (vibration-3)*.28 + (pressure-7)*.10 + (current-40)*.012
    probability = 1/(1+np.exp(-score))
    failure = (rng.random(n) < probability).astype(int)
    return pd.DataFrame({
        "timestamp": pd.date_range(end=pd.Timestamp.now(), periods=n, freq="h"),
        "machine_id": rng.choice(["Pump 01", "Pump 02", "Exhaust Fan 04", "Compressor 03", "Motor 05", "Cooling Unit 06"], n),
        "temperature": temp.round(2), "vibration": vibration.round(2),
        "pressure": pressure.round(2), "current": current.round(2),
        "operating_hours": rng.integers(100, 15000, n), "failure": failure
    })

def health_score(row, limits):
    penalty = (
        max(0, row.temperature-limits["temperature"]*.67)*.35
        + max(0, row.vibration-limits["vibration"]*.36)*5
        + max(0, limits["pressure"]*.73-row.pressure)*1.4
        + max(0, row.current-limits["current"]*.69)*.18
    )
    return int(np.clip(100-penalty, 5, 99))

def status_for(score):
    return "Critical" if score < 55 else "Caution" if score < 75 else "Healthy"

def style_status(value):
    colors = {"Critical":"#FCE8E8", "Caution":"#FFF4D9", "Healthy":"#E5F5EC"}
    return f"background-color: {colors.get(value, '#FFFFFF')}; font-weight:600"

def make_template():
    return pd.DataFrame({
        "timestamp": [datetime.now().isoformat(timespec="minutes")],
        "machine_id": ["Pump 01"], "temperature": [68.5],
        "vibration": [3.4], "pressure": [7.0], "current": [42.0],
        "operating_hours": [5200], "failure": [0]
    }).to_csv(index=False).encode("utf-8")

st.sidebar.markdown("# ⚙️ SentinelAI")
st.sidebar.caption("INDUSTRIAL INTELLIGENCE PLATFORM")
st.sidebar.markdown("---")
page = st.sidebar.radio("WORKSPACE", [
    "Executive Overview", "Machine Monitoring", "AI Workbench",
    "Maintenance Planner", "Alerts Center", "Data & Reports"
])
st.sidebar.markdown("---")
st.sidebar.markdown("**Data source**")
uploaded = st.sidebar.file_uploader("Upload sensor CSV", type=["csv"], help="Required columns: temperature, vibration, pressure, current. Optional: machine_id, timestamp, operating_hours, failure.")
if uploaded:
    try:
        raw = pd.read_csv(uploaded)
        source_name = uploaded.name
    except Exception as exc:
        st.sidebar.error(f"Unable to read CSV: {exc}")
        raw, source_name = demo_data(), "Synthetic demo data"
else:
    raw, source_name = demo_data(), "Synthetic demo data"

missing = [c for c in SENSORS if c not in raw.columns]
if missing:
    st.error("Your CSV is missing required columns: " + ", ".join(missing))
    st.info("Download the sample template below, add your sensor readings, and upload it again.")
    st.download_button("Download CSV template", make_template(), "sentinelai_sensor_template.csv", "text/csv")
    st.stop()

df = raw.copy()
for col, default in [("machine_id", "Machine 01"), ("operating_hours", 5000), ("failure", 0)]:
    if col not in df.columns:
        df[col] = default
if "timestamp" not in df.columns:
    df["timestamp"] = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq="h")
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
for col in SENSORS + ["operating_hours", "failure"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=SENSORS).copy()
df["machine_id"] = df["machine_id"].fillna("Unknown Machine").astype(str)
df["timestamp"] = df["timestamp"].fillna(pd.Timestamp.now())
if df.empty:
    st.error("No valid sensor rows were found. Check the numeric sensor columns in your CSV.")
    st.stop()

# Thresholds are configurable illustrative screening values, not certified limits.
with st.sidebar.expander("⚙️ Alert thresholds", expanded=False):
    st.caption("Illustrative screening values. Confirm limits with your equipment documentation.")
    limits = {
        "temperature": st.number_input("Temperature limit (°C)", 40.0, 150.0, 90.0, 1.0),
        "vibration": st.number_input("Vibration limit (mm/s)", 1.0, 20.0, 7.0, .5),
        "pressure": st.number_input("Pressure upper limit (bar)", 1.0, 30.0, 11.0, .5),
        "current": st.number_input("Current limit (A)", 5.0, 150.0, 65.0, 1.0),
    }

df["health"] = df.apply(lambda r: health_score(r, limits), axis=1)
df["status"] = df["health"].apply(status_for)
df["risk"] = 100-df["health"]
latest = df.sort_values("timestamp").groupby("machine_id", as_index=False).tail(1).copy()
machine_names = sorted(df["machine_id"].unique())
st.sidebar.caption(f"Loaded: {len(df):,} records · {len(machine_names)} machines")
st.sidebar.caption(f"Source: {source_name}")

# Common header
st.markdown(f"""
<div class="hero">
  <div style="font-size:12px;letter-spacing:1.6px;font-weight:700;opacity:.8">SENTINELAI / PREDICTIVE MAINTENANCE</div>
  <h1>{page}</h1>
  <p>Predict failures. Prevent downtime. Protect machines.</p>
</div>
""", unsafe_allow_html=True)
top_a, top_b = st.columns([3,1])
with top_a:
    st.markdown(f"<span class='pill'>● DATA CONNECTED</span> &nbsp; <span class='section-note'>Source: {source_name}</span>", unsafe_allow_html=True)
with top_b:
    st.markdown(f"<div style='text-align:right;color:#66758A;font-size:13px'>Last refreshed<br><b>{datetime.now().strftime('%d %b %Y · %H:%M')}</b></div>", unsafe_allow_html=True)

if page == "Executive Overview":
    st.subheader("Fleet health at a glance")
    f1, f2 = st.columns([1, 2])
    with f1:
        chosen_status = st.multiselect("Filter machine status", ["Healthy", "Caution", "Critical"], default=["Healthy", "Caution", "Critical"])
    with f2:
        chosen_machines = st.multiselect("Filter machines", machine_names, default=machine_names)
    fleet = latest[latest["status"].isin(chosen_status) & latest["machine_id"].isin(chosen_machines)]
    total = len(fleet)
    critical = int((fleet.status == "Critical").sum())
    caution = int((fleet.status == "Caution").sum())
    healthy = int((fleet.status == "Healthy").sum())
    avg_health = int(fleet.health.mean()) if total else 0
    m1,m2,m3,m4,m5 = st.columns(5)
    m1.metric("Machines monitored", total)
    m2.metric("Average health", f"{avg_health}%")
    m3.metric("Healthy", healthy)
    m4.metric("Needs attention", caution)
    m5.metric("Critical", critical)
    left,right = st.columns([1,1.5])
    with left:
        st.markdown("#### Fleet condition")
        if total:
            counts = fleet["status"].value_counts().reindex(["Healthy","Caution","Critical"], fill_value=0).reset_index()
            counts.columns = ["Status","Machines"]
            fig = px.pie(counts, names="Status", values="Machines", hole=.66, color="Status",
                         color_discrete_map={"Healthy":GREEN,"Caution":AMBER,"Critical":RED})
            fig.update_layout(height=320, margin=dict(t=10,b=10,l=10,r=10), legend_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No machines match the selected filters.")
    with right:
        st.markdown("#### Machine health ranking")
        ranking = fleet[["machine_id","health","status"]].sort_values("health")
        if not ranking.empty:
            fig = px.bar(ranking, x="health", y="machine_id", color="status", orientation="h",
                         range_x=[0,100], color_discrete_map={"Healthy":GREEN,"Caution":AMBER,"Critical":RED})
            fig.update_layout(height=320, margin=dict(t=10,b=10,l=10,r=10), xaxis_title="Health score (%)", yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data to display.")
    st.markdown("#### Priority machines")
    priority = fleet.sort_values("health")[["machine_id","health","status","temperature","vibration","pressure","current","operating_hours"]]
    if not priority.empty:
        st.dataframe(priority.style.map(style_status, subset=["status"]), use_container_width=True, hide_index=True)
    st.caption("Health scores are illustrative screening indicators calculated from configurable thresholds. They are not validated failure probabilities.")

elif page == "Machine Monitoring":
    st.subheader("Individual machine diagnostics")
    selected = st.selectbox("Choose a machine", machine_names)
    machine = df[df.machine_id == selected].sort_values("timestamp")
    row = machine.iloc[-1]
    a,b,c,d = st.columns(4)
    a.metric("Health score", f"{int(row.health)}%")
    b.metric("Current status", row.status)
    c.metric("Operating hours", f"{int(row.operating_hours):,}")
    d.metric("Records available", f"{len(machine):,}")
    st.markdown("#### Sensor readings")
    cards = st.columns(4)
    for card, sensor in zip(cards, SENSORS):
        label, unit, _ = SENSOR_META[sensor]
        card.metric(label, f"{row[sensor]:.2f} {unit}")
    st.markdown("#### Sensor history")
    sensors_selected = st.multiselect("Select sensors to plot", SENSORS, default=SENSORS)
    if sensors_selected:
        plotdata = machine[["timestamp"] + sensors_selected].melt("timestamp", var_name="Sensor", value_name="Reading")
        fig = px.line(plotdata, x="timestamp", y="Reading", color="Sensor", markers=False)
        fig.update_layout(height=390, hovermode="x unified", legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    left,right = st.columns(2)
    with left:
        st.markdown("#### Sensor relationship")
        fig = px.scatter(machine, x="temperature", y="vibration", color="status",
                         color_discrete_map={"Healthy":GREEN,"Caution":AMBER,"Critical":RED},
                         hover_data=["pressure","current","timestamp"])
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Recent records")
        st.dataframe(machine.tail(15).sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)

elif page == "AI Workbench":
    st.subheader("Explore sensor risk and train a baseline model")
    st.info("The built-in health score is a rule-based demonstration. The Random Forest option below trains only when your uploaded data contains both failure labels.")
    with st.expander("1 · Sensor what-if analysis", expanded=True):
        st.write("Adjust readings to see how the illustrative health screening score changes.")
        cols = st.columns(4)
        values = {}
        defaults = {"temperature": float(df.temperature.median()), "vibration": float(df.vibration.median()),
                    "pressure": float(df.pressure.median()), "current": float(df.current.median())}
        for col, sensor in zip(cols, SENSORS):
            label, unit, _ = SENSOR_META[sensor]
            values[sensor] = col.number_input(label + " (" + unit + ")", value=defaults[sensor], step=.5, key="whatif_"+sensor)
        sample = pd.Series(values)
        whatif_health = health_score(sample, limits)
        w1,w2 = st.columns(2)
        w1.metric("Illustrative health score", f"{whatif_health}%")
        w2.metric("Screening status", status_for(whatif_health))
        st.progress(whatif_health/100)
        st.caption("This scenario tool is not a diagnostic or certified risk calculation.")
    st.markdown("---")
    with st.expander("2 · Train Random Forest classifier", expanded=True):
        labels = pd.to_numeric(df["failure"], errors="coerce")
        valid = labels.notna()
        X = df.loc[valid, SENSORS]
        y = labels.loc[valid].astype(int)
        if y.nunique() > 1 and len(y) >= 30 and set(y.unique()).issubset({0,1}) and y.value_counts().min() >= 2:
            if st.button("Train and evaluate model", type="primary"):
                try:
                    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
                    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
                    model.fit(X_train,y_train)
                    pred = model.predict(X_test)
                    p1,p2,p3 = st.columns(3)
                    p1.metric("Test accuracy", f"{accuracy_score(y_test,pred):.1%}")
                    p2.metric("Precision", f"{precision_score(y_test,pred,zero_division=0):.1%}")
                    p3.metric("Recall", f"{recall_score(y_test,pred,zero_division=0):.1%}")
                    importance = pd.DataFrame({"Sensor":SENSORS,"Importance":model.feature_importances_}).sort_values("Importance",ascending=False)
                    st.markdown("**Feature importance**")
                    st.plotly_chart(px.bar(importance,x="Importance",y="Sensor",orientation="h"),use_container_width=True)
                    st.success("Model evaluation completed for this session.")
                    st.warning("Evaluation is only as reliable as the uploaded labels and data quality. Use time-aware validation and independent historical data before real operational use.")
                except Exception as exc:
                    st.error(f"Model training failed: {exc}")
        else:
            st.warning("Upload at least 30 valid rows with both failure classes: 0 = normal and 1 = failure. Each class must contain at least two rows.")
    st.markdown("#### Model roadmap")
    r1,r2,r3 = st.columns(3)
    r1.markdown("**Random Forest**\n\nAvailable for labelled CSV data.")
    r2.markdown("**XGBoost**\n\nPlanned extension; not yet trained in this app.")
    r3.markdown("**LSTM**\n\nPlanned sequence model; needs time-ordered data and validation.")

elif page == "Maintenance Planner":
    st.subheader("Maintenance planning workspace")
    st.write("Create a practical follow-up list from current machine screening results. This planner is local to the current session; it does not send work orders.")
    plan = latest.copy()
    plan["recommended_action"] = plan["status"].map({
        "Critical":"Inspect immediately and follow site safety procedures",
        "Caution":"Schedule inspection and review sensor trend",
        "Healthy":"Continue routine monitoring"
    })
    plan["suggested_priority"] = plan["status"].map({"Critical":"High","Caution":"Medium","Healthy":"Routine"})
    show = st.multiselect("Show priorities", ["High","Medium","Routine"], default=["High","Medium"])
    plan = plan[plan.suggested_priority.isin(show)].sort_values("health")
    st.dataframe(plan[["machine_id","status","health","suggested_priority","recommended_action","operating_hours"]].style.map(style_status, subset=["status"]), use_container_width=True, hide_index=True)
    st.markdown("#### Add a maintenance note")
    with st.form("maintenance_note"):
        machine_for_note = st.selectbox("Machine", machine_names)
        note = st.text_area("Maintenance note", placeholder="Example: Check bearing vibration during next scheduled inspection.")
        due = st.date_input("Target date", value=date.today()+timedelta(days=1))
        submitted = st.form_submit_button("Prepare maintenance note")
    if submitted:
        st.success(f"Note prepared for {machine_for_note}, target date {due:%d %b %Y}.")
        st.write(note if note.strip() else "No note entered.")
        st.caption("This is a session-only planning aid, not a saved CMMS work order.")
    st.download_button("Download maintenance priority list", plan.to_csv(index=False).encode("utf-8"), "sentinelai_maintenance_plan.csv", "text/csv")

elif page == "Alerts Center":
    st.subheader("Condition alerts")
    st.write("Alerts are generated from the configurable screening thresholds and health-score rules.")
    alert_rows = latest[latest.status != "Healthy"].copy().sort_values("health")
    if alert_rows.empty:
        st.success("No machines currently require attention under the selected screening rules.")
    else:
        for _, item in alert_rows.iterrows():
            if item.status == "Critical":
                st.error(f"CRITICAL · {item.machine_id} — health score {item.health}%")
            else:
                st.warning(f"CAUTION · {item.machine_id} — health score {item.health}%")
            st.caption(f"Temperature {item.temperature:.1f} °C · Vibration {item.vibration:.2f} mm/s · Pressure {item.pressure:.2f} bar · Current {item.current:.1f} A")
    st.markdown("#### Alert history from latest machine readings")
    st.dataframe(alert_rows[["machine_id","timestamp","status","health"] + SENSORS], use_container_width=True, hide_index=True)
    st.download_button("Export alerts CSV", alert_rows.to_csv(index=False).encode("utf-8"), "sentinelai_alerts.csv", "text/csv")

else:
    st.subheader("Data quality and exports")
    q1,q2,q3 = st.columns(3)
    q1.metric("Valid records", f"{len(df):,}")
    q2.metric("Machines", f"{df.machine_id.nunique():,}")
    q3.metric("Missing sensor values", f"{int(df[SENSORS].isna().sum().sum()):,}")
    st.markdown("#### Dataset preview")
    st.dataframe(df.sort_values("timestamp",ascending=False).head(100), use_container_width=True, hide_index=True)
    st.markdown("#### Download center")
    c1,c2,c3 = st.columns(3)
    with c1:
        st.download_button("Processed sensor data", df.to_csv(index=False).encode("utf-8"), "sentinelai_processed_sensor_data.csv", "text/csv", use_container_width=True)
    with c2:
        st.download_button("Latest machine summary", latest.to_csv(index=False).encode("utf-8"), "sentinelai_machine_summary.csv", "text/csv", use_container_width=True)
    with c3:
        st.download_button("CSV upload template", make_template(), "sentinelai_sensor_template.csv", "text/csv", use_container_width=True)
    st.markdown("#### Required CSV columns")
    st.code("temperature, vibration, pressure, current\n\nOptional: machine_id, timestamp, operating_hours, failure", language="text")

st.markdown("---")
foot1,foot2 = st.columns([3,1])
with foot1:
    st.caption("SentinelAI · Academic demonstration · Not safety-certified maintenance software.")
with foot2:
    st.caption("Build 2.0 · Session dashboard")
