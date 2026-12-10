import streamlit as st
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium

from parking_core import PEAK_HOURS, load_predictor

# --- App Setup & Model Loading ---
st.set_page_config(page_title="AI Parking Enforcement", page_icon="🚓", layout="wide")
st.title("🚓 AI-Driven Parking Intelligence & Proactive Enforcement")


@st.cache_resource
def get_predictor():
    return load_predictor()


try:
    predict, next_day = get_predictor()
except FileNotFoundError:
    st.error("Missing model! Run `3_pytorch_training_pipeline.py` to create `best_model.pth` and `serving_state.npz`.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["🗺️ Proactive Heatmap", "📋 Enforcement Priority", "🧠 AI Architecture"])

# --- TAB 1: Heatmap ---
with tab1:
    st.markdown("### Predict Future Parking Hotspots")
    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown("Select a target time to dispatch patrol units:")
        target_date = st.date_input("Target Date", next_day.date())
        target_hour = st.slider("Target Hour (IST)", 0, 23, 9)
        is_rush_hour = target_hour in PEAK_HOURS
        st.info(f"**Traffic Status:** {'Rush Hour 🔴' if is_rush_hour else 'Normal 🟢'}")
        st.caption(f"Exact forecast for {next_day.date()}; later dates reuse the latest 28 days of data.")

    zones, preds = predict(target_date, target_hour)
    display_df = zones.assign(predicted_violations=preds,
                              impact_score=preds * (3.0 if is_rush_hour else 1.0))  # hand-set congestion weight
    with col2:
        m = folium.Map(location=[display_df['lat'].mean(), display_df['lon'].mean()], zoom_start=11,
                       tiles='CartoDB dark_matter')
        HeatMap(display_df[['lat', 'lon', 'impact_score']].values.tolist(), radius=15, blur=10).add_to(m)
        st_folium(m, width=800, height=500, key=f"heatmap_{target_date}_{target_hour}")

# --- TAB 2: Priority List ---
with tab2:
    st.markdown("### Top Enforcement Targets")
    st.markdown("Zones with the highest predicted congestion impact for the selected hour.")
    top = display_df.nlargest(15, 'impact_score')[['lat', 'lon', 'predicted_violations', 'impact_score']]
    top.columns = ['Latitude', 'Longitude', 'Predicted Violations (Count)', 'Congestion Impact (Score)']
    st.dataframe(top.style.background_gradient(cmap='Reds'), use_container_width=True)

# --- TAB 3: Architecture ---
with tab3:
    st.markdown("### Model Architecture")
    st.markdown("""
    **Spatio-Temporal Fusion Network** (day-ahead forecast, every feature uses only earlier days)
    1. **Zone embedding (`nn.Embedding`)**: a learned 32-number profile per ~110 m zone.
    2. **History features**: same hour yesterday and last week, 7-day same-hour average, 7- and 28-day zone averages.
    3. **PoissonNLLLoss + Softplus**: for sparse, non-negative ticket counts.
    4. **Time-based split**: trained on earlier weeks, validated and tested on later, unseen weeks.
    """)
