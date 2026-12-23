from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

NAVY, ORANGE, TEAL, GOLD, SAND = "#17263a", "#a8451a", "#2f7a8c", "#d99b2b", "#e8e4d8"
RES = {"Schools": "schools", "Classrooms": "classrooms", "Teachers": "total_teachers", "Students": "total_enrollment"}
IND = {
    "Student-to-teacher ratio": "str_ratio",
    "Students per school": "students_per_school",
    "Students per classroom": "students_per_classroom",
    "Teachers per school": "teachers_per_school",
    "Classrooms per school": "classrooms_per_school",
}
NAMES = {"Siemreap": "Siem Reap", "Tboung Khmum": "Tbong Khmum"}

CSS = """<style>
div[data-testid="stMetric"]{background:#e8e4d8;padding:14px 18px;border-radius:10px}
.co{background:#e8e4d8;border-left:8px solid #17263a;padding:14px 18px;border-radius:6px;margin-bottom:12px;font-size:1.02rem;line-height:1.45}
.co.so{background:#17263a;color:#f7f5ef;border-left-color:#d99b2b}
.co b{display:block;color:#a8451a;text-transform:uppercase;font-size:.78rem;letter-spacing:.07em;margin-bottom:4px}
.co.so b{color:#d99b2b}
.c3{background:#e8e4d8;border-top:8px solid #17263a;padding:16px 20px;border-radius:6px;height:100%;line-height:1.45}
.c3 b{display:block;color:#a8451a;text-transform:uppercase;font-size:.8rem;letter-spacing:.07em;margin-bottom:6px}
</style>"""


def _data_path():
    here = Path(__file__).resolve().parent
    for p in (here / "data" / "cleaned_education_2015_2022.csv",
              here.parent / "data" / "processed" / "cleaned_education_2015_2022.csv"):
        if p.exists():
            return p
    st.error("cleaned_education_2015_2022.csv not found. Put it in dashboard/data/.")
    st.stop()


@st.cache_data
def load():
    df = pd.read_csv(_data_path())
    df["province_en"] = df["province_en"].replace(NAMES)
    df["str_ratio"] = df.total_enrollment / df.total_teachers
    df["students_per_school"] = df.total_enrollment / df.schools
    df["students_per_classroom"] = df.total_enrollment / df.classrooms
    df["teachers_per_school"] = df.total_teachers / df.schools
    df["classrooms_per_school"] = df.classrooms / df.schools
    return df.sort_values(["academic_year", "province_en"]).reset_index(drop=True)


def get_df():
    if "df" not in st.session_state:
        st.warning("Open the dashboard from app.py")
        st.stop()
    return st.session_state["df"]


def cv(x):
    return float(x.std(ddof=1) / x.mean() * 100)


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def parity_table(df):
    """Mean over years of (province share of resource / province share of enrollment)."""
    out = []
    for _, g in df.groupby("academic_year"):
        se = g.total_enrollment / g.total_enrollment.sum()
        p = pd.DataFrame({"province": g.province_en})
        for label in ("Schools", "Classrooms", "Teachers"):
            col = RES[label]
            p[label] = (g[col] / g[col].sum() / se).values
        out.append(p)
    par = pd.concat(out).groupby("province").mean()
    par["Average"] = par.mean(axis=1)

    def status(r):
        v = r[["Schools", "Classrooms", "Teachers"]]
        if (v < 0.9).sum() >= 2 and (v > 1.1).sum() == 0:
            return "Relatively low"
        if (v > 1.1).sum() >= 2 and (v < 0.9).sum() == 0:
            return "Relatively high"
        return "Near fair share / mixed"

    par["Status"] = par.apply(status, axis=1)
    return par.sort_values("Average")


def rm_anova(wide):
    """One-way repeated-measures ANOVA with Greenhouse-Geisser correction."""
    X = wide.dropna().values
    n, k = X.shape
    gm = X.mean()
    ss_subj = k * ((X.mean(1) - gm) ** 2).sum()
    ss_time = n * ((X.mean(0) - gm) ** 2).sum()
    ss_err = ((X - gm) ** 2).sum() - ss_subj - ss_time
    df1, df2 = k - 1, (n - 1) * (k - 1)
    F = (ss_time / df1) / (ss_err / df2)
    S = np.cov(X, rowvar=False)
    m, rm = S.mean(), S.mean(0)
    eps = (k ** 2 * (np.diag(S).mean() - m) ** 2) / ((k - 1) * ((S ** 2).sum() - 2 * k * (rm ** 2).sum() + k ** 2 * m ** 2))
    resid = (X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm).ravel()
    return dict(F=F, df1=df1, df2=df2, p=stats.f.sf(F, df1, df2), eps=eps,
                p_gg=stats.f.sf(F, df1 * eps, df2 * eps), ges=ss_time / (ss_time + ss_subj + ss_err),
                shapiro_p=stats.shapiro(resid).pvalue, n=n, k=k)


def holm_pairs(wide):
    cols, rows = list(wide.columns), []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            t = stats.ttest_rel(wide[cols[i]], wide[cols[j]])
            rows.append([cols[i], cols[j], float(wide[cols[j]].mean() - wide[cols[i]].mean()), t.pvalue])
    r = pd.DataFrame(rows, columns=["Year A", "Year B", "Mean change (B-A)", "p"])
    r = r.sort_values("p").reset_index(drop=True)
    m = len(r)
    adj = np.minimum(1, (m - np.arange(m)) * r.p.values)
    r["p (Holm)"] = np.maximum.accumulate(adj)
    r["Significant"] = r["p (Holm)"] < 0.05
    return r


PAL = {"Schools": NAVY, "Classrooms": ORANGE, "Teachers": TEAL, "Students": GOLD}
PER = {"Students per school": NAVY, "Students per classroom": ORANGE, "Students per teacher": TEAL,
       "Teachers per school": GOLD, "Classrooms per school": "#7a6a53"}


def style(f, h=480):
    f.update_layout(paper_bgcolor="#f7f5ef", plot_bgcolor="#f7f5ef", font=dict(size=15, color=NAVY), height=h,
                    margin=dict(t=50, b=40, l=10, r=10), legend_title_text="")
    f.update_xaxes(gridcolor="#ddd8c8", zeroline=False)
    f.update_yaxes(gridcolor="#ddd8c8", zeroline=False)
    return f


def block(fig, show, so, key):
    """Chart on the left, interpretation on the right."""
    a, b = st.columns([2, 1])
    a.plotly_chart(fig, key=key)
    b.markdown(f'<div class="co"><b>What it shows</b>{show}</div><div class="co so"><b>So what</b>{so}</div>',
               unsafe_allow_html=True)


def cards(finding, insight, rec):
    st.subheader("Key finding, insight and recommendation")
    c = st.columns(3)
    for col, (t, x) in zip(c, [("Key finding", finding), ("Key insight", insight), ("Recommendation", rec)]):
        col.markdown(f'<div class="c3"><b>{t}</b>{x}</div>', unsafe_allow_html=True)


def strength(r):
    r = abs(r)
    return "very strong" if r >= 0.9 else "strong" if r >= 0.7 else "moderate" if r >= 0.4 else "weak"


def summary(df):
    ys = sorted(df.academic_year.unique())
    first, last = ys[0], ys[-1]
    a, b = df[df.academic_year == first], df[df.academic_year == last]
    S = dict(ys=ys, first=first, last=last)
    S["growth"] = {k: (b[v].sum() / a[v].sum() - 1) * 100 for k, v in RES.items()}
    S["cv_raw"] = {k: cv(b[v]) for k, v in RES.items()}
    S["cv_per"] = {"classroom": cv(b.students_per_classroom), "teacher": cv(b.str_ratio), "school": cv(b.students_per_school)}
    par = parity_table(df)
    S["par"] = par
    S["low_t"] = par.Teachers.sort_values().head(2)
    w = df.pivot(index="province_en", columns="academic_year", values="str_ratio")
    S["w"] = w
    S["ratio_mean"] = w.mean()
    S["top_ratio"] = w[last].sort_values(ascending=False).head(3)
    S["anova"] = rm_anova(w) if len(ys) >= 3 else None
    m = df.groupby("province_en")[list(RES.values())].mean()
    S["m"] = m
    S["corr"] = {k: m[v].corr(m.total_enrollment) for k, v in RES.items() if k != "Students"}
    S["r2"] = {k: stats.linregress(m[v], m.total_enrollment).rvalue ** 2 for k, v in RES.items() if k != "Students"}
    S["press"] = {"school": (m.total_enrollment / m.schools).sort_values(ascending=False),
                  "classroom": (m.total_enrollment / m.classrooms).sort_values(ascending=False),
                  "teacher": (m.total_enrollment / m.total_teachers).sort_values(ascending=False)}
    return S