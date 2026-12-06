"""Student Academic Performance & Risk Analysis - web application entry point.

Run locally:  streamlit run streamlit_app.py
"""
import streamlit as st

st.set_page_config(page_title="Student Risk Analysis", page_icon="🎓", layout="wide")

pages = {
    "Overview": [
        st.Page("app_pages/home.py", title="Home", icon="🏠", default=True),
        st.Page("app_pages/explore.py", title="Explore the data", icon="📊"),
    ],
    "Predict": [
        st.Page("app_pages/predict.py", title="Single student", icon="🎯"),
        st.Page("app_pages/batch.py", title="Batch CSV scoring", icon="📁"),
    ],
    "Insights": [
        st.Page("app_pages/groups.py", title="Student groups", icon="👥"),
        st.Page("app_pages/performance.py", title="Model performance", icon="📈"),
    ],
    "Bonus": [
        st.Page("app_pages/whatif.py", title="What-if simulator", icon="🔬"),
        st.Page("app_pages/assistant_page.py", title="AI assistant", icon="🤖"),
    ],
}
st.navigation(pages).run()
