import streamlit as st
from styling import (
    inject_css,
    render_sidebar,
    handle_data_upload,
    render_nav,
    render_home_page,
    render_exploration_page,
    render_preprocessing_page,
    render_sdg_page,
)

# =========================================================
# Page Config
# =========================================================
st.set_page_config(page_icon="✨", page_title="DataSynth", layout="wide")

# =========================================================
# Router helpers (simulate routes via query params)
# =========================================================
ROUTES = ["Home", "Data Exploration", "Data Preprocessing", "Synthetic Data Generation"]

def _get_query_params():
    try:
        return st.query_params
    except Exception:
        return st.experimental_get_query_params()

def _set_query_params(params: dict):
    try:
        st.query_params.from_dict(params)
    except Exception:
        st.experimental_set_query_params(**params)

def set_route(route: str):
    st.session_state.current_route = route
    _set_query_params({"page": route})

def get_initial_route():
    qp = _get_query_params()
    page = qp.get("page", ["Home"])
    return page[0] if isinstance(page, list) else page

if "current_route" not in st.session_state:
    st.session_state.current_route = get_initial_route() if get_initial_route() in ROUTES else "Home"

inject_css()

# =========================================================
# Enhanced Sidebar (brand + file + example + status)
# =========================================================
uploaded_file = render_sidebar()

# =========================================================
# Enhanced Data Loading + Session sync + Progress
# =========================================================
df = handle_data_upload(uploaded_file)
active_df = st.session_state.get("new_df") if st.session_state.get("new_df") is not None else df

# =========================================================
# Enhanced Navigation with better icons and styling
# =========================================================
selected = render_nav(ROUTES, st.session_state.current_route)

if selected != st.session_state.current_route:
    set_route(selected)
    st.rerun()

# =========================================================
# Enhanced HOME (Hero + Features + Stats + CTAs + Quick Start)
# =========================================================
if st.session_state.current_route == "Home":
    render_home_page()

# =========================================================
# DATA EXPLORATION (Overview + Viz)
# =========================================================
elif st.session_state.current_route == "Data Exploration":
    render_exploration_page(active_df)

# =========================================================
# Enhanced DATA PREPROCESSING (Step-by-step pipeline UI)
# =========================================================
elif st.session_state.current_route == "Data Preprocessing":
    render_preprocessing_page(df)

# =========================================================
# SYNTHETIC DATA GENERATION (Copulas-based)
# =========================================================
elif st.session_state.current_route == "Synthetic Data Generation":
    render_sdg_page(active_df)