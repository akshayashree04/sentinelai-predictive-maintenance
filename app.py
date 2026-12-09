import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from datetime import datetime

st.set_page_config(page_title="SentinelAI | Predictive Maintenance", page_icon="⚙️", layout="wide")
NAVY, ORANGE, GREEN, YELLOW, RED = "#172B4D", "#E8793E", "#2FA879", "#E7B83F", "#D9534F"

st.markdown("""
<style>
.stApp {background:#f4f6fa}
.block-container {padding-top:1.4rem; max-width:1500px}
h1,h2,h3 {color:#172B4D}
div[data-testid="stMetric"] {background:white;border:1px solid #e5e9f0;padding:16px;border-radius:13px}
div[data-testid="stMetricLabel"] {color:#64748b}
div[data-testid="stMetricValue"] {color:#172B4D}
section[data-testid="stSidebar"] {background:#172B4D}
section[data-testid="stSidebar"] * {color:white}
.stButton>button {background:#172B4D;color:white;border-radius:9px;border:0}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def demo_data(n=1200, seed=42):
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
        "machine_id": rng.choice(["Pump 01", "Pump 02", "Exhaust Fan 04", "Compressor 03"], n),
        "temperature": temp.round(2), "vibration": vibration.round(2),
        "pressure": pressure.round(2), "current": current.round(2),
        "operating_hours": rng.integers(100, 15000, n), "failure": failure
    })

def health_score(row):
    penalty = max(0,row.temperature-60)*.35 + max(0,row.vibration-2.5)*5 + max(0,row.pressure-8)*2 + max(0,row.current-45)*.18
    return int(np.clip(100-penalty, 5, 99))

def machine_status(score):
    return "Critical" if score < 55 else "Caution" if score < 75 else "Healthy"

st.sidebar.markdown("# ⚙️ SentinelAI")
st.sidebar.caption("Predictive Maintenance Platform")
page = st.sidebar.radio("NAVIGATION", ["Overview", "Machine Analytics", "AI Predictions", "Data & Reports"])
uploaded = st.sidebar.file_uploader("Upload sensor CSV", type=["csv"])
if uploaded:
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.sidebar.error(f"Could not read CSV: {exc}")
        df = demo_data()
else:
    df = demo_data()

required = ["temperature", "vibration", "pressure", "current"]
missing = [col for col in required if col not in df.columns]
if missing:
    st.error("CSV is missing required columns: " + ", ".join(missing))
    st.info("Required numeric columns: temperature, vibration, pressure, current. Optional: machine_id, timestamp, operating_hours, failure.")
    st.stop()
for col, default in [("machine_id", "Machine 01"), ("operating_hours", 5000), ("failure", 0)]:
    if col not in df.columns:
        df[col] = default
df[required] = df[required].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=required).copy()
if df.empty:
    st.error("No valid sensor rows found in the uploaded CSV.")
    st.stop()
df["health"] = df.apply(health_score, axis=1)
df["status"] = df["health"].apply(machine_status)
df["risk"] = 100-df["health"]
latest = df.groupby("machine_id", as_index=False).tail(1).copy()
machine_names = sorted(df["machine_id"].astype(str).unique())
selected = st.sidebar.selectbox("Select machine", machine_names)
machine = df[df["machine_id"].astype(str) == selected].copy()
row = machine.iloc[-1]
health = int(row["health"])

st.markdown(f"<div style='color:#64748b'>INDUSTRIAL INTELLIGENCE / {datetime.now().strftime('%d %b %Y, %H:%M')}</div>", unsafe_allow_html=True)
st.title("Predictive Maintenance Dashboard")
st.caption("Monitor equipment health, detect abnormal patterns and anticipate maintenance needs.")

if page == "Overview":
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Machine health", f"{health}%")
    c2.metric("Estimated remaining life", f"~{max(1,int(180*health/100))} days")
    c3.metric("Active alerts", int((latest["status"] != "Healthy").sum()))
    c4.metric("Model confidence", "Not measured")
    left,right = st.columns([1,2])
    with left:
        st.subheader("Health status")
        fig = go.Figure(go.Pie(values=[health,100-health], hole=.76, marker=dict(colors=[ORANGE,"#e9edf3"]), sort=False, textinfo="none"))
        fig.add_annotation(text=f"<b>{health}%</b><br><span style='font-size:13px'>Health</span>", showarrow=False, font=dict(size=25,color=NAVY))
        fig.update_layout(height=280, showlegend=False, margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)
        st.write("Status:", row["status"])
        st.caption("Demo health score uses illustrative sensor thresholds.")
    with right:
        st.subheader("Sensor trend")
        trend = machine.tail(100).reset_index(drop=True)
        long = trend[required].reset_index().melt("index", var_name="Sensor", value_name="Reading")
        fig = px.line(long, x="index", y="Reading", color="Sensor", title="Recent sensor readings")
        fig.update_layout(height=280, margin=dict(t=45,b=10))
        st.plotly_chart(fig, use_container_width=True)
    a,b = st.columns(2)
    with a:
        st.subheader("Monitored parameters")
        for label,value,unit,limit in [("Temperature",row.temperature,"°C",90),("Vibration",row.vibration,"mm/s",7),("Pressure",row.pressure,"bar",11),("RMS current",row.current,"A",65)]:
            st.markdown(f"**{label}** <span style='float:right'>{value:.1f} {unit}</span>", unsafe_allow_html=True)
            st.progress(float(np.clip(value/limit,0,1)))
    with b:
        st.subheader("Monitored machines")
        for _, item in latest[["machine_id","health","status"]].sort_values("health").iterrows():
            color = RED if item.status=="Critical" else YELLOW if item.status=="Caution" else GREEN
            st.markdown(f"**{item.machine_id}** <span style='float:right;color:{color}'>● {item.status} · {item.health}%</span>", unsafe_allow_html=True)
            st.divider()
    st.caption("Illustrative dashboard values only. Remaining-life estimate is not a validated engineering prediction.")

elif page == "Machine Analytics":
    st.subheader(f"{selected} · Sensor analytics")
    cols = st.columns(4)
    for col,label,value,unit in zip(cols,["Temperature","Vibration","Pressure","Current"],[row.temperature,row.vibration,row.pressure,row.current],["°C","mm/s","bar","A"]):
        col.metric(label, f"{value:.2f} {unit}")
    st.plotly_chart(px.scatter(machine,x="temperature",y="vibration",color="status",size="risk",hover_data=["pressure","current"],title="Temperature vs vibration"),use_container_width=True)
    st.plotly_chart(px.histogram(machine,x="temperature",color="status",nbins=25,title="Temperature distribution"),use_container_width=True)

elif page == "AI Predictions":
    st.subheader("Machine failure prediction")
    st.write("Train a Random Forest classifier using labelled sensor data. CSV needs a failure column (0 = normal, 1 = failure).")
    y = pd.to_numeric(df["failure"], errors="coerce").fillna(0).astype(int)
    if y.nunique() > 1 and len(df) >= 30:
        if st.button("Train Random Forest model"):
            try:
                X = df[required].fillna(df[required].median())
                X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
                model = RandomForestClassifier(n_estimators=180,random_state=42,class_weight="balanced")
                model.fit(X_train,y_train)
                prediction = model.predict(X_test)
                st.success(f"Model trained. Test accuracy: {accuracy_score(y_test,prediction):.1%}")
                importance = pd.DataFrame({"Sensor":required,"Importance":model.feature_importances_}).sort_values("Importance",ascending=False)
                st.dataframe(importance,use_container_width=True)
                probability = model.predict_proba(row[required].to_frame().T)[0][1]
                st.metric("Predicted failure probability",f"{probability:.1%}")
                st.warning("Demonstration model only. Validate with representative historical data before operational use.")
            except Exception as exc:
                st.error(f"Training failed: {exc}")
    else:
        st.warning("Upload at least 30 labelled rows containing both failure classes (0 and 1).")
    st.subheader("XGBoost and LSTM")
    st.info("These are planned extensions in this starter version. LSTM needs chronological sensor sequences and time-based validation. XGBoost must be trained and evaluated separately.")

else:
    st.subheader("Data & maintenance reports")
    st.write(f"Rows loaded: **{len(df):,}** · Machines: **{df.machine_id.nunique()}**")
    st.dataframe(df.tail(100),use_container_width=True)
    st.download_button("Download processed sensor data",df.to_csv(index=False).encode("utf-8"),"sentinelai_processed_sensor_data.csv","text/csv")
    alerts = latest[latest.status!="Healthy"][["machine_id","health","status","temperature","vibration","pressure","current"]]
    st.subheader("Maintenance attention list")
    if alerts.empty:
        st.success("No machines currently flagged by demo thresholds.")
    else:
        st.dataframe(alerts,use_container_width=True)

st.markdown("---")
st.caption("SentinelAI · Academic demonstration. Health and remaining-life estimates are illustrative, not safety-certified maintenance advice.")
