import pandas as pd
import plotly.express as px
import streamlit as st
from utils import RES, GOLD, NAVY, get_df, style, block, summary, cards, parity_table

df = get_df()
S = summary(df)
first, last = S["first"], S["last"]
st.title("Overall: public education resources in Cambodia")
st.caption(f"{df.province_en.nunique()} provinces · {first} to {last} · counts cover public preschool, primary and secondary schools")

b = df[df.academic_year == last]
a = df[df.academic_year == first]
c = st.columns(4)
for col, (k, v) in zip(c, RES.items()):
    col.metric(f"{k} ({last})", f"{b[v].sum():,.0f}", f"{S['growth'][k]:+.1f}% vs {first}" if first != last else None)

enr = df.groupby("academic_year").total_enrollment.sum().reset_index()
f = px.line(enr, x="academic_year", y="total_enrollment", markers=True, title="Total student enrollment by academic year",
            color_discrete_sequence=[GOLD])
f.update_traces(line_width=4, marker_size=10)
f.update_layout(xaxis_title="", yaxis_title="Students")
e0, e1 = enr.total_enrollment.iloc[0], enr.total_enrollment.iloc[-1]
block(style(f, 400), "Total students in all selected provinces for each academic year.",
      f"Enrollment moved from {e0:,.0f} to {e1:,.0f} ({(e1 / e0 - 1) * 100:+.1f}%). This is the demand that schools, classrooms and teachers must meet.", "enr")

st.header("Overall key findings")
ratio = S["ratio_mean"]
par = S["par"]
rows = [
    ["1. Distribution of resources", f"Raw counts vary {min(S['cv_raw'][k] for k in ['Schools','Classrooms','Teachers']):.0f}–{max(S['cv_raw'][k] for k in ['Schools','Classrooms','Teachers']):.0f}% (CV) against {S['cv_raw']['Students']:.0f}% for students; per-student gaps are {S['cv_per']['classroom']:.0f}–{S['cv_per']['teacher']:.0f}%."],
    ["2. Student-to-teacher ratio", f"Mean ratio {ratio.iloc[0]:.1f} → {ratio.iloc[-1]:.1f}" + (f"; years {'differ' if S['anova']['p_gg'] < .05 else 'do not differ'} significantly (corrected p = {S['anova']['p_gg']:.3f}, effect size {S['anova']['ges']:.3f})." if S["anova"] else ".")],
    ["3. Resources vs enrollment", "Correlation with enrollment: " + ", ".join(f"{k.lower()} r = {v:.2f}" for k, v in S["corr"].items()) + "."],
    ["4. Provinces under pressure", f"Most students per teacher: {S['press']['teacher'].index[0]} and {S['press']['teacher'].index[1]}. Most per classroom: {S['press']['classroom'].index[0]} and {S['press']['classroom'].index[1]}."],
]
st.dataframe(pd.DataFrame(rows, columns=["Research objective", "Key finding"]), hide_index=True)

cards(
    f"Resources broadly follow enrollment: classrooms ({S['corr']['Classrooms']:.2f}), teachers ({S['corr']['Teachers']:.2f}) and schools ({S['corr']['Schools']:.2f}) all rise with students. The average student-to-teacher ratio is {ratio.iloc[-1]:.1f}.",
    f"Teacher supply is the weakest link. Teachers changed {S['growth']['Teachers']:+.1f}% against {S['growth']['Students']:+.1f}% for students, and teacher parity is lowest in {S['low_t'].index[0]} and {S['low_t'].index[1]}.",
    f"Match teacher growth to enrollment growth, start with {S['low_t'].index[0]} and {S['low_t'].index[1]}, and add classroom capacity where students per classroom is highest ({S['press']['classroom'].index[0]}).",
)
st.info("Limitations: provincial totals hide urban–rural gaps; the data say nothing about school quality, distance or teacher skills; "
        "counts mix preschool, primary and secondary levels; correlation is not causation.")