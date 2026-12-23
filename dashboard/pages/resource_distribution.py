import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from utils import RES, NAVY, ORANGE, TEAL, GOLD, PAL, PER, get_df, style, block, cards, summary, cv

df = get_df()
S = summary(df)
ys, first, last = S["ys"], S["first"], S["last"]
par = S["par"]
st.title("Resource Distribution and Equity (RQ1)")
st.caption("How equitably are schools, classrooms and teachers distributed across provinces?")

# 1 provincial comparison
yr = st.selectbox("Year for the provincial comparison", ys, index=len(ys) - 1)
g = df[df.academic_year == yr].sort_values("total_enrollment")
f = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=["Schools", "Classrooms", "Teachers"], horizontal_spacing=0.03)
for i, (k, v) in enumerate([("Schools", "schools"), ("Classrooms", "classrooms"), ("Teachers", "total_teachers")], 1):
    f.add_trace(go.Bar(x=g[v], y=g.province_en, orientation="h", marker_color=NAVY, showlegend=False), row=1, col=i)
f.update_layout(title=f"Provincial comparison, {yr} (provinces sorted by students)")
block(style(f, 700), "Each bar is one province, sorted from most to fewest students.",
      f"The largest provinces ({', '.join(g.province_en.tail(3)[::-1])}) hold the most resources and the smallest ({', '.join(g.province_en.head(3))}) the least. "
      "Counts follow province size, so raw counts alone cannot show fairness.", "prov")

# 2 CV raw
cr = pd.DataFrame({k: df.groupby("academic_year")[v].apply(cv) for k, v in RES.items()})
f = px.line(cr, markers=True, color_discrete_map=PAL, title="CV of raw counts across provinces (%)")
f.update_traces(line_width=4, marker_size=9)
f.update_layout(xaxis_title="", yaxis_title="CV (%)")
c3 = max(S["cv_raw"][k] for k in ["Schools", "Classrooms", "Teachers"])
block(style(f), "CV (coefficient of variation) measures how unevenly a resource is spread across provinces; higher means more uneven.",
      f"In {last}, students have a CV of {S['cv_raw']['Students']:.0f}%, and teachers, classrooms and schools {S['cv_raw']['Teachers']:.0f}%, {S['cv_raw']['Classrooms']:.0f}% and {S['cv_raw']['Schools']:.0f}%. "
      + ("Resources are no more uneven than students, so most raw gaps reflect province size." if c3 <= S["cv_raw"]["Students"] + 1 else "Some resources are more uneven than students."), "cvraw")

# 3 CV per-student
cols = {"Students per school": "students_per_school", "Students per classroom": "students_per_classroom", "Students per teacher": "str_ratio",
        "Teachers per school": "teachers_per_school", "Classrooms per school": "classrooms_per_school"}
cp = pd.DataFrame({k: df.groupby("academic_year")[v].apply(cv) for k, v in cols.items()})
f = px.line(cp, markers=True, color_discrete_map=PER, title="CV of per-student and per-unit indicators (%)")
f.update_traces(line_width=4, marker_size=9)
f.update_layout(xaxis_title="", yaxis_title="CV (%)")
block(style(f), "The same CV after comparing resources with student numbers (the fairer test of equity).",
      f"In {last}, CV is {S['cv_per']['classroom']:.0f}% for students per classroom and {S['cv_per']['teacher']:.0f}% for students per teacher, "
      f"compared with {S['cv_raw']['Students']:.0f}% for raw student counts. Students per school varies most ({S['cv_per']['school']:.0f}%).", "cvper")

# 4 boxplots per student
f = make_subplots(rows=1, cols=2, subplot_titles=["Students per classroom", "Students per teacher"], shared_xaxes=False)
for i, (col, colr) in enumerate([("students_per_classroom", ORANGE), ("str_ratio", TEAL)], 1):
    for y in ys:
        f.add_trace(go.Box(y=df[df.academic_year == y][col], name=y, marker_color=colr, showlegend=False), row=1, col=i)
f.update_layout(title="Distribution of per-student indicators across provinces")
bl = df[df.academic_year == last]
block(style(f), "Each box covers the middle half of provinces; the line is the median and dots are outliers.",
      f"In {last} the median is {bl.students_per_classroom.median():.1f} students per classroom and {bl.str_ratio.median():.1f} per teacher. "
      f"Provinces range from {bl.str_ratio.min():.0f} to {bl.str_ratio.max():.0f} students per teacher.", "box")

# 5 parity bars
p = par.reset_index().sort_values("Average", ascending=False)
m = p.melt(id_vars="province", value_vars=["Schools", "Classrooms", "Teachers"], var_name="Resource", value_name="Parity")
f = px.bar(m, x="Parity", y="province", color="Resource", barmode="group", orientation="h", color_discrete_map=PAL,
           title="Parity index by province (average of selected years)", category_orders={"province": list(p.province)})
f.add_vline(x=1, line_dash="dash", line_color=NAVY)
f.update_layout(yaxis_title="", xaxis_title="Parity (1.00 = fair share)")
lo, hi = par.Average.idxmin(), par.Average.idxmax()
block(style(f, 950), "Parity = a province's share of a resource ÷ its share of students. The dashed line at 1.00 is a fair share.",
      f"{hi} has the highest average parity ({par.Average.max():.2f}) and {lo} the lowest ({par.Average.min():.2f}). "
      f"{(par.Status == 'Relatively high').sum()} provinces are relatively high, {(par.Status == 'Relatively low').sum()} relatively low and {(par.Status == 'Near fair share / mixed').sum()} near fair share or mixed.", "par")

# 6 teacher parity heatmap
P = []
for y, gg in df.groupby("academic_year"):
    P.append(pd.Series((gg.total_teachers / gg.total_teachers.sum() / (gg.total_enrollment / gg.total_enrollment.sum())).values, index=gg.province_en, name=y))
P = pd.concat(P, axis=1)
P = P.loc[P.mean(axis=1).sort_values().index]
f = px.imshow(P, text_auto=".2f", aspect="auto", color_continuous_scale=[ORANGE, "#f7f5ef", TEAL], color_continuous_midpoint=1,
              title="Teacher parity index by province and year")
f.update_layout(xaxis_title="", yaxis_title="", coloraxis_colorbar_title="Parity")
block(style(f, 800), "Teacher parity by province and year. Orange is below fair share, teal is above, white is 1.00.",
      f"Fewest teachers for their students: {P.index[0]} ({P.mean(axis=1).iloc[0]:.2f}) and {P.index[1]} ({P.mean(axis=1).iloc[1]:.2f}). "
      f"Most: {P.index[-1]} ({P.mean(axis=1).iloc[-1]:.2f}). Colours change little from year to year, so these gaps are persistent.", "heat")

# 7 growth index
t = df.groupby("academic_year")[list(RES.values())].sum()
t = (t / t.iloc[0] * 100).rename(columns={v: k for k, v in RES.items()})
f = px.line(t, markers=True, color_discrete_map=PAL, title=f"National totals indexed to {first} = 100")
f.update_traces(line_width=4, marker_size=9)
f.update_layout(xaxis_title="", yaxis_title="Index")
G = S["growth"]
block(style(f), f"National totals for each resource, indexed so that {first} = 100.",
      f"By {last}: classrooms {G['Classrooms']:+.1f}%, schools {G['Schools']:+.1f}%, students {G['Students']:+.1f}% and teachers {G['Teachers']:+.1f}%. "
      + ("Teacher supply has grown more slowly than enrollment." if G["Teachers"] < G["Students"] else "Teacher supply has kept pace with enrollment."), "growth")

cards(
    f"Resources broadly follow enrollment. Raw CV is {min(S['cv_raw'][k] for k in ['Schools','Classrooms','Teachers']):.0f}–{c3:.0f}% against {S['cv_raw']['Students']:.0f}% for students, but per-student gaps are only {S['cv_per']['classroom']:.0f}–{S['cv_per']['teacher']:.0f}%.",
    f"Equity depends on the resource. Teacher parity is lowest in {S['low_t'].index[0]} ({S['low_t'].iloc[0]:.2f}) and {S['low_t'].index[1]} ({S['low_t'].iloc[1]:.2f}); "
    f"Schools parity is lowest in {par.Schools.idxmin()} ({par.Schools.min():.2f}).",
    f"Review teacher allocation for {S['low_t'].index[0]} and {S['low_t'].index[1]}, and judge equity with per-student indicators rather than raw counts.",
)