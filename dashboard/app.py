import streamlit as st
from utils import CSS, load

st.set_page_config(page_title="Cambodia Education Resource Equity", page_icon="🎓", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

data = load()
years = sorted(data.academic_year.unique())
provs = sorted(data.province_en.unique())

with st.sidebar:
    st.header("Filters")
    y0, y1 = st.select_slider("Academic years", options=years, value=(years[0], years[-1]))
    chosen = st.multiselect("Provinces", provs, default=provs)
    st.caption("Source: MoEYS public education statistics via Open Development Cambodia. "
               "Counts cover public preschool, primary and secondary levels.")

sel = data[(data.academic_year >= y0) & (data.academic_year <= y1) & data.province_en.isin(chosen)]
if sel.academic_year.nunique() < 1 or len(chosen) < 2:
    st.warning("Select at least 2 provinces.")
    st.stop()
st.session_state["df"] = sel

pg = st.navigation([
    st.Page("pages/overall.py", title="Overall", icon="🏠", default=True),
    st.Page("pages/resource_distribution.py", title="Resource Distribution", icon="⚖️"),
    st.Page("pages/student_teacher_ratio.py", title="Student-Teacher Ratio", icon="👩‍🏫"),
    st.Page("pages/resources_vs_enrollment.py", title="Resources vs Enrollment", icon="📈"),
])
pg.run()
