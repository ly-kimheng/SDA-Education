import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from utils import NAVY, ORANGE, TEAL, get_df, style, block, cards, summary, holm_pairs

df = get_df()
S = summary(df)
ys, first, last = S["ys"], S["first"], S["last"]
w, m = S["w"], S["ratio_mean"]
A = S["anova"]
st.title("Student-to-Teacher Ratio (RQ2)")
st.caption("How has the student-to-teacher ratio changed across provinces?")

# 1 trend
f = go.Figure(go.Scatter(x=ys, y=m.values, mode="lines+markers+text", text=[f"{v:.1f}" for v in m], textposition="top center",
                         line=dict(color=NAVY, width=4), marker=dict(size=11)))
f.add_hline(y=float(m.iloc[0]), line_dash="dash", line_color=ORANGE)
f.update_layout(title="Average student-to-teacher ratio over time", yaxis_title="Students per teacher", xaxis_title="")
pk = m.idxmax()
block(style(f), f"The mean ratio across provinces for each year. The dashed line is the {first} level.",
      f"The ratio moved from {m.iloc[0]:.1f} to {m.iloc[-1]:.1f} ({m.iloc[-1] - m.iloc[0]:+.1f} students per teacher), with a peak of {m.max():.1f} in {pk}.", "trend")

# 2 distribution
f = px.box(df, x="academic_year", y="str_ratio", points="outliers", color_discrete_sequence=[TEAL], hover_name="province_en",
           title="Student-to-teacher ratio distribution by academic year")
f.update_layout(xaxis_title="", yaxis_title="Students per teacher")
o = df.loc[df.str_ratio.idxmax()]
rng = w[last].max() - w[last].min()
block(style(f), "Each box covers the middle half of provinces; the line is the median; dots are outliers.",
      f"The highest value is {o.province_en} in {o.academic_year} ({o.str_ratio:.1f}). In {last} provinces span {w[last].min():.0f} to {w[last].max():.0f} students per teacher "
      f"(a range of {rng:.0f}), compared with a change of {m.iloc[-1] - m.iloc[0]:+.1f} in the mean over time.", "dist")

# 3 CI
ci = stats.t.ppf(0.975, len(w) - 1) * w.std(ddof=1) / np.sqrt(len(w))
f = go.Figure(go.Scatter(x=ys, y=m.values, mode="lines+markers", line=dict(color=NAVY, width=4), marker=dict(size=11),
                         error_y=dict(type="data", array=ci.values, color=TEAL, thickness=3, width=8)))
f.update_layout(title="Mean student-to-teacher ratio with 95% confidence intervals", yaxis_title="Students per teacher", xaxis_title="")
block(style(f), "Dots are yearly means and bars are 95% confidence intervals.",
      f"Intervals are about ±{ci.mean():.1f} wide and overlap across years. "
      + (f"The repeated-measures ANOVA gives corrected p = {A['p_gg']:.3f} with an effect size of {A['ges']:.3f}, so a difference can be {'significant' if A['p_gg'] < .05 else 'not significant'} while still being small." if A else "Select at least 3 years for the ANOVA."), "ci")

# 4 QQ
if A:
    X = w.dropna().values
    res = (X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()).ravel()
    (q, r), _ = stats.probplot(res / res.std(), dist="norm")[0], None
    lim = [float(min(q.min(), r.min())), float(max(q.max(), r.max()))]
    f = go.Figure(go.Scatter(x=q, y=r, mode="markers", marker=dict(color=NAVY, size=8)))
    f.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=ORANGE, width=3)))
    f.update_layout(title="Q-Q plot of model residuals", xaxis_title="Theoretical quantiles", yaxis_title="Standardized residuals", showlegend=False)
    block(style(f), "Residuals plotted against a normal distribution. Points near the orange line mean the residuals are close to normal.",
          f"Shapiro–Wilk p = {A['shapiro_p']:.3f}, so normality is {'reasonable' if A['shapiro_p'] >= .05 else 'a slight departure that is acceptable here'}. "
          f"Sphericity correction factor ε = {A['eps']:.2f}, so the Greenhouse–Geisser corrected p-value is used.", "qq")

st.subheader("Repeated-measures ANOVA")
if A:
    x = st.columns(5)
    x[0].metric("F", f"{A['F']:.2f}", f"df = {A['df1']}, {A['df2']}", delta_color="off")
    x[1].metric("p (uncorrected)", f"{A['p']:.4f}")
    x[2].metric("p (Greenhouse–Geisser)", f"{A['p_gg']:.4f}")
    x[3].metric("Generalized η²", f"{A['ges']:.3f}")
    x[4].metric("Shapiro–Wilk p", f"{A['shapiro_p']:.3f}")
    with st.expander("Pairwise paired t-tests (Holm-adjusted)"):
        pw = holm_pairs(w)
        st.dataframe(pw.style.format({"Mean change (B-A)": "{:+.2f}", "p": "{:.4f}", "p (Holm)": "{:.4f}"}), hide_index=True)
else:
    st.info("Select at least 3 academic years to run the ANOVA.")

top = S["top_ratio"]
G = S["growth"]
cards(
    f"The mean ratio moved from {m.iloc[0]:.1f} to {m.iloc[-1]:.1f}. " + (f"Years {'differ' if A['p_gg'] < .05 else 'do not differ'} significantly (corrected p = {A['p_gg']:.3f}) with a {'very small' if A['ges'] < .01 else 'small to moderate'} effect ({A['ges']:.3f})." if A else ""),
    f"Teachers changed {G['Teachers']:+.1f}% while students changed {G['Students']:+.1f}%. The highest ratios in {last} are {top.index[0]} ({top.iloc[0]:.1f}), {top.index[1]} ({top.iloc[1]:.1f}) and {top.index[2]} ({top.iloc[2]:.1f}).",
    f"Keep teacher recruitment in step with enrollment and prioritise {top.index[0]}, {top.index[1]} and {top.index[2]}.",
)