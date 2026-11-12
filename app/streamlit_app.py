"""Interactive demo: enter a mix design, get a strength prediction with an interval.

    streamlit run app/streamlit_app.py
"""

import streamlit as st

from concrete_strength.registry import available_models, load_bundle

TITLES = {
    "uci": "Normal / high-performance concrete (UCI)",
    "uhpc": "Ultra-high-performance concrete (UHPC, 28-day)",
}

st.set_page_config(page_title="Concrete strength predictor", layout="wide")
st.title("Concrete compressive strength predictor")

models = available_models()
if not models:
    st.error("No trained models found. Run `concrete-strength train` first.")
    st.stop()

dataset = st.sidebar.radio("Model", models, format_func=TITLES.get)
bundle = st.cache_resource(load_bundle)(dataset)
card = bundle.card

test = card["metrics"]["test"]
st.sidebar.markdown(f"**Algorithm:** {card['model'].upper()}")
st.sidebar.metric("Test RMSE (MPa)", f"{test['RMSE']:.1f}")
st.sidebar.metric("Test R²", f"{test['R2']:.3f}")
unseen = card["metrics"].get("unseen_publication_test")
if unseen:
    st.sidebar.metric("R² on unseen publications", f"{unseen['R2']:.3f}")
    st.sidebar.caption(
        "Accuracy drops sharply for mixes from laboratories not represented in the "
        "training data. Treat predictions for novel mixes as rough estimates."
    )

with st.form("mix"):
    st.subheader("Mix design")
    columns = st.columns(4)
    values = {}
    for i, feature in enumerate(card["features"]):
        col = columns[i % 4]
        name = feature["name"]
        if feature["kind"] == "numeric":
            values[name] = col.number_input(
                name, min_value=0.0, value=float(feature["default"]),
                help=f"Training range: {feature['min']:g} to {feature['max']:g}",
            )
        else:
            options = feature["categories"]
            values[name] = col.selectbox(name, options, index=options.index(feature["default"]))
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    result = bundle.predict([values]).iloc[0]
    coverage = card["conformal"]["coverage_target"]
    left, right = st.columns(2)
    left.metric("Predicted compressive strength", f"{result.prediction:.1f} MPa")
    right.metric(f"{coverage:.0%} prediction interval",
                 f"{result.lower:.1f} to {result.upper:.1f} MPa")

    outside = [
        f["name"] for f in card["features"]
        if f["kind"] == "numeric" and not f["min"] <= values[f["name"]] <= f["max"]
    ]
    if outside:
        st.warning("Outside the range seen in training: " + ", ".join(outside)
                   + ". The model is extrapolating.")
