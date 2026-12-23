import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from utils import NAVY, ORANGE, TEAL, GOLD, get_df, style, block, cards, summary, strength

df = get_df()
S = summary(df)
m = S["m"]
st.title("Resources vs Enrollment (RQ3)")
st.caption("What is the relationship between educational resources and student enrollment? (7-year province averages)")
lab = {"schools": "Schools", "classrooms": "Classrooms", "total_teachers": "Teachers", "total_enrollment": "Enrollment"}

# 1 correlation
cm = m[list(lab)].rename(columns=lab).corr()
f = px.imshow(cm, text_auto=".2f", zmin=min(0.5, float(cm.values.min())), zmax=1, color_continuous_scale=["#f7f5ef", TEAL, NAVY],
              title=f"Correlation between resources and enrollment ({len(m)} province averages)")
f.update_layout(coloraxis_colorbar_title="r")
C = S["corr"]
low = cm.drop(index="Enrollment", columns="Enrollment").stack().sort_values().index[0]
block(style(f, 520), "Pearson correlations between every pair. Darker means a stronger relationship.",
      f"With enrollment: classrooms r = {C['Classrooms']:.2f}, teachers r = {C['Teachers']:.2f}, schools r = {C['Schools']:.2f} (all {strength(min(C.values()))} or stronger). "
      f"The weakest pair among resources is {low[0].lower()} and {low[1].lower()} (r = {cm.loc[low[0], low[1]]:.2f}).", "corr")

# 2 scatter
f = make_subplots(rows=1, cols=3, subplot_titles=[f"{n} (R² = {S['r2'][n]:.2f})" for n in ["Schools", "Classrooms", "Teachers"]], horizontal_spacing=0.07)
for i, (n, c, col) in enumerate([("Schools", "schools", NAVY), ("Classrooms", "classrooms", ORANGE), ("Teachers", "total_teachers", TEAL)], 1):
    lr = stats.linregress(m[c], m.total_enrollment)
    xs = np.array([m[c].min(), m[c].max()])
    f.add_trace(go.Scatter(x=m[c], y=m.total_enrollment, mode="markers", text=m.index, marker=dict(color=col, size=10), showlegend=False,
                           hovertemplate="%{text}<br>%{x:,.0f} / %{y:,.0f}<extra></extra>"), row=1, col=i)
    f.add_trace(go.Scatter(x=xs, y=lr.intercept + lr.slope * xs, mode="lines", line=dict(color=GOLD, width=4), showlegend=False), row=1, col=i)
    f.update_xaxes(title_text=f"Average {n.lower()}", row=1, col=i)
f.update_yaxes(title_text="Average enrollment", row=1, col=1)
f.update_layout(title="Resources compared with enrollment by province")
res = {n: (m.total_enrollment - stats.linregress(m[c], m.total_enrollment).intercept - stats.linregress(m[c], m.total_enrollment).slope * m[c]).abs().idxmax()
       for n, c in [("Schools", "schools"), ("Teachers", "total_teachers")]}
block(style(f, 460), "Each dot is a province; the gold line is the simple linear regression of enrollment on that resource.",
      f"Best fit: {max(S['r2'], key=S['r2'].get).lower()} (R² = {max(S['r2'].values()):.2f}). The province furthest from the line is {res['Schools']} for schools and {res['Teachers']} for teachers.", "scat")

# 3 R2
r2 = sorted(S["r2"].items(), key=lambda kv: kv[1])
f = go.Figure(go.Bar(x=[v for _, v in r2], y=[k for k, _ in r2], orientation="h", marker_color=[{"Schools": NAVY, "Teachers": TEAL, "Classrooms": ORANGE}[k] for k, _ in r2],
                     text=[f"{v:.2f}" for _, v in r2], textposition="outside"))
f.update_layout(title="Simple regression: explanatory power by resource", xaxis_title="R²", xaxis_range=[0, 1.1])
block(style(f, 380), "R² is the share of the variation in enrollment that each resource explains.",
      f"Classrooms explain {S['r2']['Classrooms'] * 100:.0f}%, teachers {S['r2']['Teachers'] * 100:.0f}% and schools {S['r2']['Schools'] * 100:.0f}%. "
      "These are associations that largely reflect province size; they do not show that resources are adequate or that they cause enrollment.", "r2")

# 4 pressure
P = S["press"]
f = make_subplots(rows=1, cols=3, subplot_titles=["Students per school", "Students per classroom", "Students per teacher"], horizontal_spacing=0.14)
for i, k in enumerate(["school", "classroom", "teacher"], 1):
    s = P[k].head(10).iloc[::-1]
    f.add_trace(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=[ORANGE if j >= 5 else NAVY for j in range(len(s))],
                       text=[f"{v:.0f}" if v > 100 else f"{v:.1f}" for v in s.values], textposition="outside", showlegend=False), row=1, col=i)
    f.update_xaxes(range=[0, float(s.max()) * 1.2], row=1, col=i)
f.update_layout(title="Student demand per educational resource (top 10 provinces)")
common = set(P["school"].index[:5]) & set(P["classroom"].index[:5]) & set(P["teacher"].index[:5])
block(style(f, 520), "The ten provinces with the most students per unit. The five highest are in orange.",
      f"Highest: {P['school'].index[0]} for students per school ({P['school'].iloc[0]:.0f}) and {P['classroom'].index[0]} per classroom ({P['classroom'].iloc[0]:.1f}); "
      f"{P['teacher'].index[0]} per teacher ({P['teacher'].iloc[0]:.1f}). "
      + (f"{', '.join(sorted(common))} is in the top five on all three." if common else "No province is in the top five on all three."), "press")

cards(
    f"Resources and enrollment have {strength(min(C.values()))} relationships: r = {C['Classrooms']:.2f} for classrooms, {C['Teachers']:.2f} for teachers and {C['Schools']:.2f} for schools. Simple regression R² reaches {max(S['r2'].values()):.2f}.",
    f"Resources are planned around enrollment, but pressure points remain: {P['classroom'].index[0]} (space), {P['teacher'].index[0]} and {P['teacher'].index[1]} (teachers)"
    + (f", and {', '.join(sorted(common))} (all three)." if common else "."),
    f"Prioritise classrooms and schools in {P['classroom'].index[0]} and {P['classroom'].index[1]}, and teachers in {P['teacher'].index[0]} and {P['teacher'].index[1]}.",
)