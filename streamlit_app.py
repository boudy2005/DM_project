"""Student Academic Performance & Risk Analysis - web application entry point.

Run locally:  streamlit run streamlit_app.py
"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Student Lens | AIE323", page_icon=":material/school:", layout="wide")

APP_DIR = Path(__file__).parent / "app_pages"
st.html(APP_DIR / "style.css")
st.logo(str(APP_DIR / "logo.svg"), size="large", icon_image=str(APP_DIR / "mark.svg"))

pages = {
    "Overview": [
        st.Page("app_pages/home.py", title="Home", icon=":material/space_dashboard:", default=True),
        st.Page("app_pages/explore.py", title="Explore the data", icon=":material/query_stats:"),
    ],
    "Predict": [
        st.Page("app_pages/predict.py", title="Single student", icon=":material/person_search:"),
        st.Page("app_pages/batch.py", title="Batch CSV scoring", icon=":material/upload_file:"),
    ],
    "Insights": [
        st.Page("app_pages/groups.py", title="Student groups", icon=":material/groups:"),
        st.Page("app_pages/performance.py", title="Model performance", icon=":material/analytics:"),
    ],
    "Bonus": [
        st.Page("app_pages/whatif.py", title="What-if simulator", icon=":material/tune:"),
        st.Page("app_pages/assistant_page.py", title="AI assistant", icon=":material/forum:"),
    ],
}
page = st.navigation(pages)
page.run()

with st.sidebar:
    st.html('<div class="sidenote"><b>AIE323 Data Mining</b>Two Portuguese schools, Mathematics and Portuguese, '
            '2005-06.<br>Estimates guide support. They are not definitive judgments or evidence of cause.</div>')
