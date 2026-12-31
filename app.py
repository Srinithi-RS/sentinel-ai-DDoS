
import sqlite3
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# ---------------- DATABASE: SQLITE ----------------

DB_PATH = "ddos_history.db"


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ddos_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                packet_count INTEGER,
                flow_duration REAL,
                byte_count INTEGER,
                packet_rate REAL,
                protocol TEXT,
                prediction TEXT,
                confidence REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


def save_prediction(record):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO ddos_history (
                packet_count, flow_duration, byte_count,
                packet_rate, protocol, prediction, confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            int(record["packet_count"]),
            float(record["flow_duration"]),
            int(record["byte_count"]),
            float(record["packet_rate"]),
            str(record["protocol"]),
            str(record["prediction"]),
            float(record["confidence"])
        ))
        conn.commit()


def get_history():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("""
            SELECT id, packet_count, flow_duration, byte_count,
                   packet_rate, protocol, prediction, confidence,
                   created_at
            FROM ddos_history
            ORDER BY id DESC
        """, conn)


init_db()

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SentinelAI | DDoS Detection",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: #e5e7eb;
}
[data-testid="stSidebar"] {
    background: #111a2e;
}
h1, h2, h3 {
    color: #f8fafc;
}
.small-muted {
    color: #94a3b8;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

FEATURES = [
    "packet_count",
    "flow_duration",
    "byte_count",
    "packet_rate",
    "protocol"
]
LABEL = "label"

# ---------------- DEMO DATA ----------------

@st.cache_data
def make_demo_data(n=1200, seed=17):
    rng = np.random.default_rng(seed)
    labels = rng.choice(
        ["Normal", "DDoS"],
        size=n,
        p=[0.68, 0.32]
    )

    packet_count = []
    flow_duration = []
    byte_count = []
    packet_rate = []
    protocol = []

    for label in labels:
        if label == "DDoS":
            pc = int(rng.integers(500, 6000))
            dur = float(rng.uniform(0.1, 8))
            rate = float(rng.uniform(150, 1800))
            bc = int(pc * rng.integers(300, 1400))
            proto = rng.choice(
                ["TCP", "UDP", "ICMP"],
                p=[0.45, 0.45, 0.10]
            )
        else:
            pc = int(rng.integers(1, 450))
            dur = float(rng.uniform(1, 120))
            rate = float(rng.uniform(0.1, 90))
            bc = int(pc * rng.integers(60, 1200))
            proto = rng.choice(
                ["TCP", "UDP", "ICMP"],
                p=[0.72, 0.25, 0.03]
            )

        packet_count.append(pc)
        flow_duration.append(round(dur, 3))
        byte_count.append(bc)
        packet_rate.append(round(rate, 2))
        protocol.append(proto)

    return pd.DataFrame({
        "packet_count": packet_count,
        "flow_duration": flow_duration,
        "byte_count": byte_count,
        "packet_rate": packet_rate,
        "protocol": protocol,
        "label": labels
    })


def normalize_columns(df):
    df = df.copy()
    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]

    aliases = {
        "packets": "packet_count",
        "duration": "flow_duration",
        "bytes": "byte_count",
        "protocol_type": "protocol",
        "attack": "label",
        "class": "label",
        "target": "label"
    }

    return df.rename(columns={
        c: aliases[c]
        for c in df.columns
        if c in aliases
    })


# ---------------- TRAIN MODEL ----------------

def train_model(data):
    data = data.dropna(
        subset=FEATURES + [LABEL]
    ).copy()

    for col in [
        "packet_count",
        "flow_duration",
        "byte_count",
        "packet_rate"
    ]:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna(
        subset=[
            "packet_count",
            "flow_duration",
            "byte_count",
            "packet_rate"
        ]
    )

    data["protocol"] = (
        data["protocol"].astype(str).str.upper()
    )
    data[LABEL] = data[LABEL].astype(str).str.strip()

    data[LABEL] = data[LABEL].replace({
        "BENIGN": "Normal",
        "BENIGN TRAFFIC": "Normal",
        "0": "Normal",
        "ATTACK": "DDoS",
        "DDOS": "DDoS",
        "1": "DDoS"
    })

    enc = LabelEncoder()
    data["protocol_code"] = enc.fit_transform(
        data["protocol"]
    )

    X = data[
        [
            "packet_count",
            "flow_duration",
            "byte_count",
            "packet_rate",
            "protocol_code"
        ]
    ]
    y = data[LABEL]

    if y.nunique() < 2:
        raise ValueError(
            "Dataset must contain at least two classes: "
            "Normal and DDoS."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=120,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)
    score = accuracy_score(
        y_test, model.predict(X_test)
    )

    return model, enc, data, score


# ---------------- SIDEBAR ----------------

st.sidebar.title("🛡️ SentinelAI")
st.sidebar.caption("AI-Based DDoS Attack Detection")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analyze Traffic",
        "Prediction History",
        "Dataset & Model"
    ]
)

st.sidebar.markdown("---")
st.sidebar.success("SQLite database ready")
st.sidebar.caption("Academic demo • Authorized data only")

# ---------------- DATASET ----------------

uploaded = st.sidebar.file_uploader(
    "Upload labeled CSV (optional)",
    type=["csv"]
)

if uploaded:
    try:
        data = normalize_columns(pd.read_csv(uploaded))
        missing = [
            c for c in FEATURES + [LABEL]
            if c not in data.columns
        ]

        if missing:
            st.sidebar.error(
                "Missing columns: " + ", ".join(missing)
            )
            data = make_demo_data()
            st.sidebar.info("Using demo data instead.")

    except Exception as e:
        st.sidebar.error(f"Could not read CSV: {e}")
        data = make_demo_data()
else:
    data = make_demo_data()

try:
    model, protocol_encoder, clean_data, accuracy = (
        train_model(data)
    )
except Exception as e:
    st.error(f"Could not train model: {e}")
    st.stop()


# ---------------- PREDICTION FUNCTION ----------------

def predict_frame(frame):
    frame = frame.copy()
    frame["protocol"] = (
        frame["protocol"].astype(str).str.upper()
    )

    known = set(protocol_encoder.classes_)

    frame["protocol"] = frame["protocol"].apply(
        lambda p: (
            p if p in known
            else protocol_encoder.classes_[0]
        )
    )

    frame["protocol_code"] = (
        protocol_encoder.transform(frame["protocol"])
    )

    X = frame[
        [
            "packet_count",
            "flow_duration",
            "byte_count",
            "packet_rate",
            "protocol_code"
        ]
    ]

    frame["prediction"] = model.predict(X)
    probs = model.predict_proba(X)
    frame["confidence"] = np.max(probs, axis=1) * 100

    return frame


# ---------------- APP TITLE ----------------

st.title("🛡️ SentinelAI — DDoS Detection")
st.markdown(
    "<div class='small-muted'>"
    "Machine-learning based network traffic classification dashboard"
    "</div>",
    unsafe_allow_html=True
)


# ---------------- DASHBOARD ----------------

if page == "Dashboard":
    predicted = predict_frame(clean_data[FEATURES])

    total = len(predicted)
    attacks = int(
        (predicted["prediction"].str.lower() == "ddos").sum()
    )
    normal = total - attacks

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Traffic Records", f"{total:,}")
    c2.metric("Normal Traffic", f"{normal:,}")
    c3.metric("DDoS Suspected", f"{attacks:,}")
    c4.metric("Test Accuracy", f"{accuracy * 100:.1f}%")

    st.markdown("### Traffic overview")

    left, right = st.columns(2)

    with left:
        counts = (
            predicted["prediction"]
            .value_counts()
            .rename_axis("Traffic Class")
            .reset_index(name="Records")
        )

        st.plotly_chart(
            px.pie(
                counts,
                names="Traffic Class",
                values="Records",
                hole=0.58,
                title="Predicted Traffic Distribution"
            ),
            use_container_width=True
        )

    with right:
        predicted["rate_band"] = pd.cut(
            predicted["packet_rate"],
            bins=6,
            duplicates="drop"
        )

        chart_data = (
            predicted.groupby(
                ["rate_band", "prediction"],
                observed=False
            )
            .size()
            .reset_index(name="Records")
        )

        chart_data["rate_band"] = (
            chart_data["rate_band"].astype(str)
        )

        st.plotly_chart(
            px.bar(
                chart_data,
                x="rate_band",
                y="Records",
                color="prediction",
                barmode="stack",
                title="Packet-rate distribution"
            ),
            use_container_width=True
        )

    st.markdown("### Latest traffic records")

    view = predicted[
        FEATURES + ["prediction", "confidence"]
    ].tail(12).iloc[::-1]

    st.dataframe(
        view,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Demo mode uses generated sample records. "
        "Accuracy is measured on a held-out split of the sample data."
    )


# ---------------- ANALYZE TRAFFIC ----------------

elif page == "Analyze Traffic":
    st.markdown("### Analyze one traffic flow")

    st.write(
        "Enter traffic details to get a prediction. "
        "This is a demo, not a live network monitor."
    )

    with st.form("traffic_form"):
        a, b, c = st.columns(3)

        with a:
            packet_count = st.number_input(
                "Packet count",
                min_value=0,
                value=1200,
                step=10
            )
            flow_duration = st.number_input(
                "Flow duration (seconds)",
                min_value=0.001,
                value=2.0,
                step=0.1
            )

        with b:
            byte_count = st.number_input(
                "Byte count",
                min_value=0,
                value=900000,
                step=1000
            )
            packet_rate = st.number_input(
                "Packet rate (packets/sec)",
                min_value=0.0,
                value=600.0,
                step=10.0
            )

        with c:
            protocol = st.selectbox(
                "Protocol",
                ["TCP", "UDP", "ICMP"]
            )

        submitted = st.form_submit_button(
            "🔍 Analyze Traffic",
            use_container_width=True
        )

    if submitted:
        one = pd.DataFrame([{
            "packet_count": packet_count,
            "flow_duration": flow_duration,
            "byte_count": byte_count,
            "packet_rate": packet_rate,
            "protocol": protocol
        }])

        prediction_result = predict_frame(one)

        prediction_label = str(
            prediction_result["prediction"].iloc[0]
        )
        confidence_value = float(
            prediction_result["confidence"].iloc[0]
        )

        record = {
            "packet_count": packet_count,
            "flow_duration": flow_duration,
            "byte_count": byte_count,
            "packet_rate": packet_rate,
            "protocol": protocol,
            "prediction": prediction_label,
            "confidence": confidence_value
        }

        try:
            save_prediction(record)
            st.success(
                "Prediction saved to SQLite database!"
            )
        except Exception as e:
            st.error(f"Could not save prediction: {e}")

        if prediction_label.lower() == "ddos":
            st.error("🚨 DDoS-like traffic detected")
        else:
            st.success("✅ Traffic classified as Normal")

        st.metric(
            "Model confidence",
            f"{confidence_value:.1f}%"
        )

        display_result = prediction_result[
            FEATURES + ["prediction", "confidence"]
        ]

        st.dataframe(
            display_result,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Confidence is the model's predicted class probability, "
            "not a guarantee of correctness."
        )


# ---------------- PREDICTION HISTORY ----------------

elif page == "Prediction History":
    st.markdown("### 📚 Saved Prediction History")

    history = get_history()

    if history.empty:
        st.info(
            "No saved predictions yet. "
            "Go to Analyze Traffic and analyze a flow first."
        )
    else:
        total_saved = len(history)
        ddos_saved = int(
            (history["prediction"].str.lower() == "ddos").sum()
        )

        c1, c2 = st.columns(2)
        c1.metric("Total Saved Predictions", total_saved)
        c2.metric("DDoS Predictions", ddos_saved)

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download History as CSV",
            history.to_csv(index=False).encode("utf-8"),
            file_name="ddos_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear All History"):
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("DELETE FROM ddos_history")
                conn.commit()

            st.success("Prediction history cleared.")
            st.rerun()


# ---------------- DATASET & MODEL ----------------

elif page == "Dataset & Model":
    st.markdown("### Dataset preview")
    st.write(f"Rows available: **{len(clean_data):,}**")

    st.dataframe(
        clean_data.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Model information")
    st.write("Algorithm: **Random Forest Classifier**")
    st.write(
        f"Test split accuracy: **{accuracy * 100:.2f}%**"
    )
    st.write(
        "Input features: packet_count, flow_duration, "
        "byte_count, packet_rate, protocol."
    )

    st.info(
        "CSV should include the five input features plus a label column."
    )

    st.download_button(
        "Download current dataset as CSV",
        clean_data.to_csv(index=False).encode("utf-8"),
        file_name="ddos_traffic_dataset.csv",
        mime="text/csv"
    )

st.markdown("---")

