from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn_housing_model.pkl"
STRUCTURE_PATH = BASE_DIR / "housing_structure.pkl"

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction")
st.write("Enter the house details below. The trained KNN Regression model will estimate its price.")

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    structure = joblib.load(STRUCTURE_PATH)
    return model, structure

if not MODEL_PATH.exists() or not STRUCTURE_PATH.exists():
    st.error("Model files are missing.")
    st.markdown(
        "Make sure `knn_housing_model.pkl` and `housing_structure.pkl` are in the same "
        "GitHub folder as `app.py`. If they are missing, run `python train_model.py` first "
        "after placing `Housing.csv` in that folder."
    )
    st.stop()

try:
    model, structure = load_assets()
except Exception as exc:
    st.error(f"Could not load the model files: {exc}")
    st.stop()

numeric_ranges = structure["numeric_ranges"]
categorical_options = structure["categorical_options"]

with st.form("prediction_form"):
    st.subheader("Property details")
    values = {}

    left, right = st.columns(2)
    for index, feature in enumerate(structure["features"]):
        container = left if index % 2 == 0 else right
        with container:
            if feature in numeric_ranges:
                info = numeric_ranges[feature]
                low, high = info["min"], info["max"]
                default = info["median"]
                # Streamlit number_input requires a sensible range even for constant columns.
                if low == high:
                    values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=float(default),
                    )
                else:
                    values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=float(low),
                        max_value=float(high),
                        value=float(default),
                    )
            else:
                options = categorical_options[feature]
                values[feature] = st.selectbox(
                    feature.replace("_", " ").title(), options=options
                )

    submitted = st.form_submit_button("Predict House Price", type="primary")

if submitted:
    input_df = pd.DataFrame([values], columns=structure["features"])
    try:
        prediction = float(model.predict(input_df)[0])
        st.success("Prediction completed!")
        st.metric("Estimated house price", f"{prediction:,.0f}")
        st.caption("This is an estimate based on patterns in the supplied dataset, not a guaranteed market price.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with st.expander("About this model"):
    st.write("Algorithm: K-Nearest Neighbors (KNN) Regression")
    st.write(f"Number of neighbors: {structure.get('n_neighbors', 5)}")
    metrics = structure.get("metrics", {})
    if metrics:
        st.write(f"Validation MAE: {metrics.get('mae', 0):,.2f}")
        st.write(f"Validation RMSE: {metrics.get('rmse', 0):,.2f}")
        st.write(f"Validation R²: {metrics.get('r2', 0):.4f}")
