import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# =================================================
# PAGE CONFIG
# =================================================
st.set_page_config(
    page_title="UIDAI Biometric Demand & Difficulty System",
    page_icon="🆔",
    layout="wide"
)

st.title("🆔 UIDAI Biometric Demand & Difficulty System")
st.caption("AI-based Decision Support for UIDAI Operations")
st.divider()

# =================================================
# LOAD DATA
# =================================================
st.write("🔹 Loading data...")
df = pd.read_csv("merged_data.csv")
st.success("✅ Data loaded successfully")
st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
st.divider()

# =================================================
# DASHBOARD (ALWAYS SHOWS)
# =================================================
st.header("📊 Dashboard Overview")

c1, c2, c3 = st.columns(3)
c1.metric("Total Records", len(df))
c2.metric("States Covered", df["state"].nunique())
c3.metric("Districts Covered", df["district"].nunique())

st.subheader("Sample Records")
st.dataframe(df.head(10), use_container_width=True)
st.divider()

# =================================================
# FEATURE ENGINEERING (FAST)
# =================================================
df["demand_score"] = df["bio_age_5_17"] + df["bio_age_17_"]
df["difficulty_score"] = (
    (df["bio_age_5_17"] + df["bio_age_17_"]) /
    (df["demo_age_5_17"] + df["demo_age_17_"] + 1)
)

st.success("✅ Feature engineering completed")
st.divider()

# =================================================
# MODEL TRAINING (OPTIMIZED + CACHED)
# =================================================
@st.cache_resource
def train_models(data):

    # ⚠️ IMPORTANT: SAMPLE DATA (INDUSTRY PRACTICE)
    data = data.sample(n=50000, random_state=42)

    le_state = LabelEncoder()
    le_district = LabelEncoder()

    data["state_enc"] = le_state.fit_transform(data["state"])
    data["district_enc"] = le_district.fit_transform(data["district"])

    features = [
        "demo_age_5_17",
        "demo_age_17_",
        "bio_age_5_17",
        "bio_age_17_",
        "state_enc",
        "district_enc"
    ]

    X = data[features]
    y_demand = data["demand_score"]
    y_difficulty = data["difficulty_score"]

    demand_model = RandomForestRegressor(n_estimators=50, random_state=42)
    difficulty_model = RandomForestRegressor(n_estimators=50, random_state=42)

    demand_model.fit(X, y_demand)
    difficulty_model.fit(X, y_difficulty)

    return demand_model, difficulty_model, le_state, le_district, features

with st.spinner("🤖 Training ML models (optimized)..."):
    demand_model, difficulty_model, le_state, le_district, features = train_models(df)

st.success("✅ Models trained successfully")
st.divider()

# =================================================
# PREDICTION SECTION
# =================================================
st.header("🔮 Predict Demand & Difficulty")

col1, col2 = st.columns(2)

with col1:
    demo5 = st.number_input("Demographic Age 5–17", min_value=0)
    demo17 = st.number_input("Demographic Age 17+", min_value=0)
    bio5 = st.number_input("Biometric Age 5–17", min_value=0)

with col2:
    bio17 = st.number_input("Biometric Age 17+", min_value=0)
    state = st.selectbox("State", le_state.classes_)
    district = st.selectbox(
        "District",
        df[df["state"] == state]["district"].unique()
    )

if st.button("🚀 Predict Now"):
    s = le_state.transform([state])[0]
    d = le_district.transform([district])[0]

    input_df = pd.DataFrame([[
        demo5, demo17, bio5, bio17, s, d
    ]], columns=features)

    demand_pred = demand_model.predict(input_df)[0]
    diff_pred = difficulty_model.predict(input_df)[0]

    st.subheader("📊 Prediction Results")
    st.success(f"Demand Score: {round(demand_pred, 2)}")
    st.success(f"Difficulty Score: {round(diff_pred, 2)}")

    st.subheader("🧠 Operational Recommendation")

    if demand_pred > 150:
        st.error("🔴 High Demand – Deploy more enrolment centres")
    elif demand_pred > 50:
        st.warning("🟡 Medium Demand – Monitor closely")
    else:
        st.info("🟢 Low Demand – Resources sufficient")

    if diff_pred > 7:
        st.error("🔴 High Biometric Failure Risk – Assign skilled operators")
    elif diff_pred > 3:
        st.warning("🟡 Medium Difficulty – Assistance recommended")
    else:
        st.info("🟢 Easy Biometric Capture")

st.divider()

# =================================================
# ABOUT
# =================================================
st.header("📄 About This System")
st.write("""
This system predicts Aadhaar enrolment demand and biometric difficulty
at district level using UIDAI demographic and biometric data.

✔ Reduces enrolment queues  
✔ Reduces biometric failures  
✔ Enables proactive UIDAI planning  
✔ Built using Explainable Machine Learning  
""")
