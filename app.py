
import io
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="AOP Planner Dashboard", layout="wide")

DEFAULT_FILE = Path(__file__).parent / "DAAOP.csv"
MONTH_FORMAT = "%b-%Y"


@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes | None = None, filename: str | None = None) -> Dict[str, pd.DataFrame]:
    source_name = filename or DEFAULT_FILE.name
    suffix = Path(source_name).suffix.lower()

    if file_bytes is not None:
        if suffix == ".csv":
            raw = pd.read_csv(io.BytesIO(file_bytes))
        else:
            raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0)
    else:
        raw = pd.read_csv(DEFAULT_FILE)

    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw[raw["Program Name"].notna()].copy()
    raw = raw[raw["Program Name"].astype(str).str.strip().ne("")].copy()

    id_cols = [
        "Sr. No.","Institute","Sales Vertical","Vertical Abv","Category","Cluster Code","Type",
        "Program Name","SFDC Code","SSD (T)","SED (T)","AO (T)","Fees","Inside sales Target",
        "#","Inside Sales SM","Inside Sales TL",
    ]
    summary_cols = [
        "TT Target","AOP Target","AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27",
    ]

    def is_month_col(col: str) -> bool:
        base = re.sub(r"\.(1|2)$", "", str(col))
        dt = pd.to_datetime(base, errors="coerce")
        return not pd.isna(dt)

    keep_cols = [c for c in raw.columns if c in id_cols + summary_cols or is_month_col(c)]
    raw = raw[keep_cols].copy()

    def classify_month_col(col: str) -> tuple[str, str]:
        col = str(col)
        if col.endswith(".1"):
            return col[:-2], "apps"
        if col.endswith(".2"):
            return col[:-2], "gsv"
        return col, "enrol"

    date_cols_enrol, date_cols_apps, date_cols_gsv = [], [], []
    for c in raw.columns:
        if is_month_col(c):
            _, block = classify_month_col(c)
            if block == "enrol":
                date_cols_enrol.append(c)
            elif block == "apps":
                date_cols_apps.append(c)
            else:
                date_cols_gsv.append(c)

    numeric_cols = [
        "Fees","Inside sales Target","TT Target","AOP Target","AOP GSV","A2E %",
        "TT App Target","AOP Apps","Total GSV Till March 27",
    ] + date_cols_enrol + date_cols_apps + date_cols_gsv

    for c in numeric_cols:
        if c in raw.columns:
            raw[c] = pd.to_numeric(raw[c], errors="coerce")

    for c in ["SSD (T)", "SED (T)", "AO (T)"]:
        if c in raw.columns:
            raw[c] = pd.to_datetime(raw[c], errors="coerce")

    def derive_base_program(row: pd.Series) -> str:
        code = str(row.get("SFDC Code", "")).strip()
        program = str(row.get("Program Name", "")).strip()
        if code and code.lower() != "nan":
            base = re.sub(r"([_-])\d{1,3}$", "", code)
            return base if base != code else code
        if program and program.lower() != "nan":
            tokens = program.split()
            if tokens and re.fullmatch(r"\d{1,3}(st|nd|rd|th)?", tokens[-1].lower()):
                return " ".join(tokens[:-1]).strip()
            return program
        return "Unknown"

    def derive_batch_number(row: pd.Series) -> str:
        code = str(row.get("SFDC Code", "")).strip()
        program = str(row.get("Program Name", "")).strip()
        m = re.search(r"([_-])(\d{1,3})$", code)
        if m:
            return m.group(2)
        tokens = program.split()
        if tokens:
            m2 = re.fullmatch(r"(\d{1,3})(st|nd|rd|th)?", tokens[-1].lower())
            if m2:
                return m2.group(1)
        return ""

    raw["Base Program"] = raw.apply(derive_base_program, axis=1)
    raw["Batch No"] = raw.apply(derive_batch_number, axis=1)

    batch_counts = raw.groupby("Base Program", as_index=False).agg(
        No_of_Batches=("SFDC Code", lambda s: pd.Series(s.astype(str).str.strip()).replace("nan", np.nan).nunique())
    )
    raw = raw.merge(batch_counts, on="Base Program", how="left")

    # date analysis
    raw["Sales Window Days"] = (raw["SED (T)"] - raw["SSD (T)"]).dt.days + 1
    raw["Sales Window Days"] = raw["Sales Window Days"].where(raw["Sales Window Days"] > 0)
    raw["SSD to AO Gap"] = (raw["AO (T)"] - raw["SSD (T)"]).dt.days
    raw["SED to AO Gap"] = (raw["AO (T)"] - raw["SED (T)"]).dt.days
    raw["Likely Enrollments per Day"] = np.where(
        raw["Sales Window Days"] > 0, raw["AOP Target"] / raw["Sales Window Days"], np.nan
    )
    raw["Likely Applications per Day"] = np.where(
        raw["Sales Window Days"] > 0, raw["AOP Apps"] / raw["Sales Window Days"], np.nan
    )
    raw["Likely GSV per Day"] = np.where(
        raw["Sales Window Days"] > 0, raw["AOP GSV"] / raw["Sales Window Days"], np.nan
    )
    raw["Target Intensity"] = np.select(
        [
            raw["Likely Enrollments per Day"] >= 2,
            raw["Likely Enrollments per Day"] >= 1,
            raw["Likely Enrollments per Day"] >= 0.5,
        ],
        ["Very High", "High", "Medium"],
        default="Low",
    )

    def melt_block(cols: List[str], value_name: str) -> pd.DataFrame:
        idv = [c for c in id_cols + summary_cols + ["Base Program", "Batch No", "No_of_Batches"] if c in raw.columns]
        df2 = raw[idv + cols].copy()
        long_df = df2.melt(id_vars=idv, value_vars=cols, var_name="MonthRaw", value_name=value_name)
        long_df["MonthBase"] = long_df["MonthRaw"].astype(str).str.replace(r"\.(1|2)$", "", regex=True)
        long_df["Month"] = pd.to_datetime(long_df["MonthBase"], errors="coerce")
        long_df[value_name] = pd.to_numeric(long_df[value_name], errors="coerce").fillna(0)
        return long_df.drop(columns=["MonthRaw", "MonthBase"])

    enrol_long = melt_block(date_cols_enrol, "Enrollments")
    apps_long = melt_block(date_cols_apps, "Applications")
    gsv_long = melt_block(date_cols_gsv, "GSV_Cr")

    join_keys = ["Program Name", "SFDC Code", "Base Program", "Batch No", "No_of_Batches", "Month"]
    combined = enrol_long.merge(
        apps_long[join_keys + ["Applications"]], on=join_keys, how="left"
    ).merge(
        gsv_long[join_keys + ["GSV_Cr"]], on=join_keys, how="left"
    )
    combined["Applications"] = combined["Applications"].fillna(0)
    combined["GSV_Cr"] = combined["GSV_Cr"].fillna(0)
    combined = combined[combined["Month"].notna()].copy()
    combined["MonthLabel"] = combined["Month"].dt.strftime(MONTH_FORMAT)

    return {"raw": raw, "combined": combined, "source_name": source_name}


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters / Drawer")
    institute = st.sidebar.multiselect("Institute", sorted(df["Institute"].dropna().astype(str).unique().tolist()))
    category = st.sidebar.multiselect("Category", sorted(df["Category"].dropna().astype(str).unique().tolist()))
    vertical = st.sidebar.multiselect("Sales Vertical", sorted(df["Sales Vertical"].dropna().astype(str).unique().tolist()))
    sm = st.sidebar.multiselect("Inside Sales SM", sorted(df["Inside Sales SM"].dropna().astype(str).unique().tolist()))
    tl = st.sidebar.multiselect("Inside Sales TL", sorted(df["Inside Sales TL"].dropna().astype(str).unique().tolist()))
    base_program = st.sidebar.multiselect("Base Program", sorted(df["Base Program"].dropna().astype(str).unique().tolist()))

    min_month = df["Month"].min()
    max_month = df["Month"].max()
    month_range = st.sidebar.slider(
        "Month Range",
        min_value=min_month.to_pydatetime(),
        max_value=max_month.to_pydatetime(),
        value=(min_month.to_pydatetime(), max_month.to_pydatetime()),
        format="MMM YYYY",
    )

    filtered = df.copy()
    if institute:
        filtered = filtered[filtered["Institute"].isin(institute)]
    if category:
        filtered = filtered[filtered["Category"].isin(category)]
    if vertical:
        filtered = filtered[filtered["Sales Vertical"].isin(vertical)]
    if sm:
        filtered = filtered[filtered["Inside Sales SM"].isin(sm)]
    if tl:
        filtered = filtered[filtered["Inside Sales TL"].isin(tl)]
    if base_program:
        filtered = filtered[filtered["Base Program"].isin(base_program)]

    start_month, end_month = pd.to_datetime(month_range[0]), pd.to_datetime(month_range[1])
    filtered = filtered[(filtered["Month"] >= start_month) & (filtered["Month"] <= end_month)]

    st.sidebar.caption(f"Filtered rows: {len(filtered):,}")
    st.sidebar.caption(f"Base programs: {filtered['Base Program'].astype(str).nunique():,}")
    st.sidebar.caption(f"Batches: {filtered['SFDC Code'].astype(str).nunique():,}")
    return filtered


def format_int(x):
    return f"{x:,.0f}"


def format_cr(x):
    return f"₹ {x:,.2f} Cr"


def safe_first(series: pd.Series):
    s = series.dropna()
    return s.iloc[0] if not s.empty else np.nan


def build_summary(filtered: pd.DataFrame, raw: pd.DataFrame, view_mode: str, family_choice: str | None = None):
    if view_mode == "Overall":
        summary = (
            filtered.groupby(
                ["Institute","Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
                as_index=False,
            )[["Enrollments","Applications","GSV_Cr"]].sum()
        )
        meta = raw[[
            "Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Fees","Inside sales Target","TT Target","AOP Target",
            "AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27","SSD (T)","SED (T)","AO (T)",
        ]].drop_duplicates(subset=["Program Name","SFDC Code"])
        summary = summary.merge(meta, on=["Program Name","SFDC Code","Base Program","Batch No","No_of_Batches"], how="left")
        label = "Program Summary"
    elif view_mode == "Unique Program":
        summary = (
            filtered.groupby(
                ["Base Program","No_of_Batches","Institute","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
                as_index=False,
            )[["Enrollments","Applications","GSV_Cr"]].sum()
        )
        meta = (
            raw.groupby(["Base Program","No_of_Batches"], as_index=False)
            .agg(
                Fees=("Fees", "mean"),
                **{
                    "Inside sales Target": ("Inside sales Target", "sum"),
                    "TT Target": ("TT Target", "sum"),
                    "AOP Target": ("AOP Target", "sum"),
                    "AOP GSV": ("AOP GSV", "sum"),
                    "TT App Target": ("TT App Target", "sum"),
                    "AOP Apps": ("AOP Apps", "sum"),
                    "Total GSV Till March 27": ("Total GSV Till March 27", "sum"),
                    "SSD (T)": ("SSD (T)", "min"),
                    "SED (T)": ("SED (T)", "max"),
                    "AO (T)": ("AO (T)", "max"),
                    "Program Name": ("Program Name", safe_first),
                },
            )
        )
        summary = summary.merge(meta, on=["Base Program","No_of_Batches"], how="left")
        summary["A2E %"] = np.where(summary["Applications"] > 0, summary["Enrollments"] / summary["Applications"], np.nan)
        label = "Unique Program Summary"
    else:
        family_options = sorted(filtered["Base Program"].dropna().astype(str).unique().tolist())
        chosen_family = family_choice or (family_options[0] if family_options else None)
        family_filtered = filtered[filtered["Base Program"].astype(str) == str(chosen_family)].copy()
        summary = (
            family_filtered.groupby(
                ["Institute","Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
                as_index=False,
            )[["Enrollments","Applications","GSV_Cr"]].sum()
        )
        meta = raw[[
            "Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Fees","Inside sales Target","TT Target","AOP Target",
            "AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27","SSD (T)","SED (T)","AO (T)",
        ]].drop_duplicates(subset=["Program Name","SFDC Code"])
        summary = summary.merge(meta, on=["Program Name","SFDC Code","Base Program","Batch No","No_of_Batches"], how="left")
        label = f"Program Family Summary: {chosen_family}"

    return summary.sort_values(["GSV_Cr","Enrollments"], ascending=[False, False]), label


st.title("AOP Planner Dashboard")
uploaded = st.file_uploader("Upload AOP file", type=["csv", "xlsx"])
book = load_data(uploaded.getvalue(), uploaded.name) if uploaded is not None else load_data()
combined = book["combined"].copy()
raw = book["raw"].copy()
source_name = book["source_name"]
filtered = apply_filters(combined)
filtered_raw = raw[raw["SFDC Code"].isin(filtered["SFDC Code"].dropna().unique())].copy()

st.caption(f"Source: {source_name}")

tab1, tab2, tab3 = st.tabs(["Summary", "Inside Sales SM", "Prog. Dates Analysis"])

with tab1:
    st.subheader("Pill 1: Summary")
    view_mode = st.radio("Program View", ["Overall", "Unique Program", "Program Family"], horizontal=True)
    family_choice = None
    if view_mode == "Program Family":
        family_options = sorted(filtered["Base Program"].dropna().astype(str).unique().tolist())
        if family_options:
            family_choice = st.selectbox("Choose Base Program Family", family_options)
        else:
            st.warning("No program family available under selected filters.")

    display_scope = filtered.copy()
    if view_mode == "Program Family" and family_choice:
        display_scope = display_scope[display_scope["Base Program"].astype(str) == family_choice].copy()

    program_count = display_scope["SFDC Code"].astype(str).nunique() if view_mode != "Unique Program" else display_scope["Base Program"].astype(str).nunique()
    unique_count = display_scope["Base Program"].astype(str).nunique()
    batch_count = display_scope["SFDC Code"].astype(str).nunique()
    total_batch_families = display_scope[["Base Program","No_of_Batches"]].drop_duplicates()["No_of_Batches"].sum()

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Programs", format_int(program_count))
    k2.metric("Base Programs", format_int(unique_count))
    k3.metric("Batches", format_int(batch_count))
    k4.metric("Enrollments", format_int(display_scope["Enrollments"].sum()))
    k5.metric("Applications", format_int(display_scope["Applications"].sum()))
    conv = (display_scope["Enrollments"].sum() / display_scope["Applications"].sum()) if display_scope["Applications"].sum() else np.nan
    k6.metric("Actual A2E", "-" if pd.isna(conv) else f"{conv:.1%}")

    g1, g2, g3 = st.columns(3)
    with g1:
        st.metric("GSV", format_cr(display_scope["GSV_Cr"].sum()))
    with g2:
        avg_fee = raw[raw["SFDC Code"].isin(display_scope["SFDC Code"].dropna().unique())]["Fees"].mean()
        st.metric("Avg Fees", "-" if pd.isna(avg_fee) else f"₹ {avg_fee:,.0f}")
    with g3:
        st.metric("Total Batch Count", format_int(total_batch_families))

    monthly = display_scope.groupby("Month", as_index=False)[["Enrollments","Applications","GSV_Cr"]].sum().sort_values("Month")
    monthly["MonthLabel"] = monthly["Month"].dt.strftime(MONTH_FORMAT)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.bar(monthly, x="MonthLabel", y="Enrollments", title="Monthly Enrollment Target"), use_container_width=True)
    with c2:
        st.plotly_chart(px.line(monthly, x="MonthLabel", y="Applications", markers=True, title="Monthly Application Requirement"), use_container_width=True)
    st.plotly_chart(px.area(monthly, x="MonthLabel", y="GSV_Cr", title="Monthly GSV (Cr)"), use_container_width=True)

    if view_mode == "Unique Program":
        st.subheader("Base Program-wise View")
        inst = display_scope.groupby(["Base Program","No_of_Batches"], as_index=False)[["Enrollments","Applications","GSV_Cr"]].sum().sort_values("GSV_Cr", ascending=False)
        left, right = st.columns(2)
        with left:
            st.plotly_chart(px.bar(inst.head(15), x="Base Program", y="GSV_Cr", hover_data=["No_of_Batches"], title="Top Base Programs by GSV"), use_container_width=True)
        with right:
            st.plotly_chart(px.bar(inst.head(15), x="Base Program", y="No_of_Batches", title="No. of Batches by Base Program"), use_container_width=True)
    else:
        st.subheader("Institute-wise View")
        inst = display_scope.groupby("Institute", as_index=False)[["Enrollments","Applications","GSV_Cr"]].sum().sort_values("GSV_Cr", ascending=False)
        left, right = st.columns(2)
        with left:
            st.plotly_chart(px.bar(inst.head(15), x="Institute", y="GSV_Cr", title="Top Institutes by GSV"), use_container_width=True)
        with right:
            st.plotly_chart(px.pie(inst, names="Institute", values="Enrollments", title="Enrollment Share by Institute"), use_container_width=True)

    summary, summary_label = build_summary(filtered, raw, view_mode, family_choice)
    st.subheader(summary_label)
    search = st.text_input("Search Program / Base Program / SFDC Code")
    if search:
        mask = pd.Series(False, index=summary.index)
        for col in [c for c in ["Program Name","Base Program","SFDC Code"] if c in summary.columns]:
            mask = mask | summary[col].astype(str).str.contains(search, case=False, na=False)
        summary = summary[mask]
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.subheader("Batch Count Finder")
    finder = raw[["Base Program","No_of_Batches"]].drop_duplicates().sort_values(["No_of_Batches","Base Program"], ascending=[False, True])
    base_pick = st.selectbox("Choose a base program to see total batches", finder["Base Program"].astype(str).tolist())
    picked = finder[finder["Base Program"].astype(str) == str(base_pick)].head(1)
    if not picked.empty:
        st.success(f"{base_pick} has {int(picked['No_of_Batches'].iloc[0])} batch(es).")
        linked = raw[raw["Base Program"].astype(str) == str(base_pick)][["Program Name","SFDC Code","Batch No"]].drop_duplicates()
        st.dataframe(linked, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Pill 2: Inside Sales SM Wise Report")
    sm_summary = filtered.groupby("Inside Sales SM", as_index=False).agg(
        Programs=("Base Program", "nunique"),
        Batches=("SFDC Code", "nunique"),
        Institutes=("Institute", "nunique"),
        Categories=("Category", "nunique"),
        Enrollments=("Enrollments", "sum"),
        Applications=("Applications", "sum"),
        GSV_Cr=("GSV_Cr", "sum"),
    )
    sm_target = filtered_raw.groupby("Inside Sales SM", as_index=False).agg(
        AOP_Target=("AOP Target", "sum"),
        AOP_Apps=("AOP Apps", "sum"),
        AOP_GSV=("AOP GSV", "sum"),
        Avg_Fees=("Fees", "mean"),
    )
    sm_report = sm_summary.merge(sm_target, on="Inside Sales SM", how="left")
    sm_report["Actual A2E"] = np.where(sm_report["Applications"] > 0, sm_report["Enrollments"] / sm_report["Applications"], np.nan)
    sm_report["Planned A2E"] = np.where(sm_report["AOP_Apps"] > 0, sm_report["AOP_Target"] / sm_report["AOP_Apps"], np.nan)
    sm_report["GSV per Batch"] = np.where(sm_report["Batches"] > 0, sm_report["GSV_Cr"] / sm_report["Batches"], np.nan)
    sm_report["Enrollments per Batch"] = np.where(sm_report["Batches"] > 0, sm_report["Enrollments"] / sm_report["Batches"], np.nan)
    sm_report = sm_report.sort_values("GSV_Cr", ascending=False)

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Total SMs", format_int(sm_report["Inside Sales SM"].astype(str).nunique()))
    s2.metric("Programs Covered", format_int(sm_report["Programs"].sum()))
    s3.metric("Batches Covered", format_int(sm_report["Batches"].sum()))
    s4.metric("Enrollments", format_int(sm_report["Enrollments"].sum()))
    s5.metric("GSV", format_cr(sm_report["GSV_Cr"].sum()))
    st.markdown("### SM-wise performance snapshot")
    st.dataframe(sm_report, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.bar(sm_report.head(15), x="Inside Sales SM", y="GSV_Cr", title="Top SMs by GSV"), use_container_width=True)
    with c2:
        st.plotly_chart(px.bar(sm_report.head(15), x="Inside Sales SM", y="Enrollments", title="Top SMs by Enrollments"), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(px.bar(sm_report.sort_values("Actual A2E", ascending=False), x="Inside Sales SM", y="Actual A2E", title="Actual A2E by SM"), use_container_width=True)
    with c4:
        st.plotly_chart(px.bar(sm_report.sort_values("GSV per Batch", ascending=False), x="Inside Sales SM", y="GSV per Batch", title="GSV per Batch by SM"), use_container_width=True)

    st.markdown("### Insight cards")
    if not sm_report.empty:
        top_gsv = sm_report.iloc[0]
        top_enr = sm_report.sort_values("Enrollments", ascending=False).iloc[0]
        top_a2e = sm_report.dropna(subset=["Actual A2E"]).sort_values("Actual A2E", ascending=False).iloc[0] if sm_report["Actual A2E"].notna().any() else None
        low_a2e = sm_report.dropna(subset=["Actual A2E"]).sort_values("Actual A2E", ascending=True).iloc[0] if sm_report["Actual A2E"].notna().any() else None
        i1, i2 = st.columns(2)
        with i1:
            st.info(f"Highest GSV owner: **{top_gsv['Inside Sales SM']}** with **{top_gsv['GSV_Cr']:.2f} Cr** across **{int(top_gsv['Batches'])}** batches.")
            st.info(f"Highest enrollment owner: **{top_enr['Inside Sales SM']}** with **{int(top_enr['Enrollments'])}** enrollments.")
        with i2:
            if top_a2e is not None:
                st.success(f"Best actual A2E: **{top_a2e['Inside Sales SM']}** at **{top_a2e['Actual A2E']:.1%}**.")
            if low_a2e is not None:
                st.warning(f"Lowest actual A2E: **{low_a2e['Inside Sales SM']}** at **{low_a2e['Actual A2E']:.1%}**. This needs funnel-quality review.")

    st.markdown("### Detailed SM deep dive")
    sm_options = sorted(sm_report["Inside Sales SM"].dropna().astype(str).tolist())
    if sm_options:
        selected_sm = st.selectbox("Choose Inside Sales SM", sm_options)
        sm_scope = filtered[filtered["Inside Sales SM"].astype(str) == selected_sm].copy()
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Base Programs", format_int(sm_scope["Base Program"].astype(str).nunique()))
        d2.metric("Batches", format_int(sm_scope["SFDC Code"].astype(str).nunique()))
        d3.metric("Institutes", format_int(sm_scope["Institute"].astype(str).nunique()))
        d4.metric("Categories", format_int(sm_scope["Category"].astype(str).nunique()))

        by_program = sm_scope.groupby(["Base Program","Institute","Category"], as_index=False).agg(
            Batches=("SFDC Code","nunique"),
            Enrollments=("Enrollments","sum"),
            Applications=("Applications","sum"),
            GSV_Cr=("GSV_Cr","sum"),
        ).sort_values("GSV_Cr", ascending=False)
        by_program["Actual A2E"] = np.where(by_program["Applications"] > 0, by_program["Enrollments"] / by_program["Applications"], np.nan)
        by_month = sm_scope.groupby("Month", as_index=False)[["Enrollments","Applications","GSV_Cr"]].sum().sort_values("Month")
        by_month["MonthLabel"] = by_month["Month"].dt.strftime(MONTH_FORMAT)

        p1, p2 = st.columns(2)
        with p1:
            st.plotly_chart(px.bar(by_program.head(15), x="Base Program", y="GSV_Cr", title=f"GSV by Program - {selected_sm}"), use_container_width=True)
        with p2:
            st.plotly_chart(px.bar(by_program.head(15), x="Base Program", y="Batches", title=f"Batch Count by Program - {selected_sm}"), use_container_width=True)
        p3, p4 = st.columns(2)
        with p3:
            st.plotly_chart(px.line(by_month, x="MonthLabel", y="Enrollments", markers=True, title=f"Monthly Enrollments - {selected_sm}"), use_container_width=True)
        with p4:
            st.plotly_chart(px.line(by_month, x="MonthLabel", y="GSV_Cr", markers=True, title=f"Monthly GSV - {selected_sm}"), use_container_width=True)

        st.markdown("#### Program-level analysis")
        st.dataframe(by_program, use_container_width=True, hide_index=True)
        mix1, mix2 = st.columns(2)
        with mix1:
            cat_mix = sm_scope.groupby("Category", as_index=False)["GSV_Cr"].sum().sort_values("GSV_Cr", ascending=False)
            st.plotly_chart(px.pie(cat_mix, names="Category", values="GSV_Cr", title=f"Category Mix - {selected_sm}"), use_container_width=True)
        with mix2:
            inst_mix = sm_scope.groupby("Institute", as_index=False)["GSV_Cr"].sum().sort_values("GSV_Cr", ascending=False).head(10)
            st.plotly_chart(px.bar(inst_mix, x="Institute", y="GSV_Cr", title=f"Top Institutes - {selected_sm}"), use_container_width=True)

        if not by_program.empty:
            top_program = by_program.iloc[0]
            top_batch_density = by_program.sort_values("Batches", ascending=False).iloc[0]
            st.info(f"**{selected_sm}** is most exposed to **{top_program['Base Program']}**, contributing **{top_program['GSV_Cr']:.2f} Cr** and **{int(top_program['Enrollments'])}** enrollments.")
            st.info(f"Highest batch concentration for **{selected_sm}** is **{top_batch_density['Base Program']}** with **{int(top_batch_density['Batches'])}** batches.")

    st.download_button("Download SM report as CSV", data=sm_report.to_csv(index=False).encode("utf-8"), file_name="inside_sales_sm_report.csv", mime="text/csv")

with tab3:
    st.subheader("Pill 3: Prog. Dates Analysis")
    prog_dates = filtered_raw.copy()
    prog_dates = prog_dates[prog_dates["SSD (T)"].notna() | prog_dates["SED (T)"].notna() | prog_dates["AO (T)"].notna()].copy()

    a1, a2, a3, a4, a5, a6 = st.columns(6)
    a1.metric("Programs in Scope", format_int(prog_dates["Base Program"].nunique()))
    a2.metric("Batches in Scope", format_int(prog_dates["SFDC Code"].nunique()))
    a3.metric("Avg Sales Window", "-" if prog_dates["Sales Window Days"].dropna().empty else f"{prog_dates['Sales Window Days'].mean():.1f} days")
    a4.metric("Avg Enroll / Day", "-" if prog_dates["Likely Enrollments per Day"].dropna().empty else f"{prog_dates['Likely Enrollments per Day'].mean():.2f}")
    a5.metric("Avg Apps / Day", "-" if prog_dates["Likely Applications per Day"].dropna().empty else f"{prog_dates['Likely Applications per Day'].mean():.2f}")
    a6.metric("Avg SSD→AO Gap", "-" if prog_dates["SSD to AO Gap"].dropna().empty else f"{prog_dates['SSD to AO Gap'].mean():.1f} days")

    st.markdown("### Timeline / effort visibility")
    gantt_view = prog_dates[[
        "Institute","Program Name","SFDC Code","Base Program","Inside Sales SM","Inside Sales TL",
        "SSD (T)","SED (T)","AO (T)","AOP Target","AOP Apps","AOP GSV","Sales Window Days",
        "Likely Enrollments per Day","Likely Applications per Day","Likely GSV per Day","Target Intensity"
    ]].copy()

    timeline_choice = st.radio("Timeline grouping", ["Program", "Institute", "Inside Sales SM"], horizontal=True)

    if timeline_choice == "Program":
        gantt_view["Timeline Label"] = gantt_view["SFDC Code"].astype(str)
    elif timeline_choice == "Institute":
        gantt_view["Timeline Label"] = gantt_view["Institute"].astype(str) + " | " + gantt_view["SFDC Code"].astype(str)
    else:
        gantt_view["Timeline Label"] = gantt_view["Inside Sales SM"].astype(str) + " | " + gantt_view["SFDC Code"].astype(str)

    gantt_view = gantt_view[gantt_view["SSD (T)"].notna() & gantt_view["SED (T)"].notna()].copy()
    gantt_view = gantt_view.sort_values(["SSD (T)", "Likely Enrollments per Day"], ascending=[True, False])

    if not gantt_view.empty:
        fig = px.timeline(
            gantt_view,
            x_start="SSD (T)",
            x_end="SED (T)",
            y="Timeline Label",
            color="Target Intensity",
            hover_data=[
                "Institute","Base Program","Inside Sales SM","Inside Sales TL",
                "AOP Target","AOP Apps","Sales Window Days","Likely Enrollments per Day"
            ],
            title="Sales Window Timeline (SSD to SED)"
        )
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No valid SSD and SED dates available for timeline.")

    st.markdown("### Daily effort analysis")
    d1, d2 = st.columns(2)
    with d1:
        intense = prog_dates.sort_values("Likely Enrollments per Day", ascending=False).head(20)
        st.plotly_chart(
            px.bar(
                intense,
                x="SFDC Code",
                y="Likely Enrollments per Day",
                color="Target Intensity",
                hover_data=["Institute","Inside Sales SM","Sales Window Days","AOP Target"],
                title="Top Programs by Likely Enrollment per Day"
            ),
            use_container_width=True
        )
    with d2:
        apps_intense = prog_dates.sort_values("Likely Applications per Day", ascending=False).head(20)
        st.plotly_chart(
            px.bar(
                apps_intense,
                x="SFDC Code",
                y="Likely Applications per Day",
                color="Target Intensity",
                hover_data=["Institute","Inside Sales SM","Sales Window Days","AOP Apps"],
                title="Top Programs by Likely Applications per Day"
            ),
            use_container_width=True
        )

    st.markdown("### Team packing / overlap visibility")
    overlap_grain = st.selectbox("Overlap view", ["Inside Sales SM", "Institute", "Inside Sales TL"])
    packed = prog_dates[prog_dates["SSD (T)"].notna() & prog_dates["SED (T)"].notna()].copy()
    packed["Start Month"] = packed["SSD (T)"].dt.to_period("M").dt.to_timestamp()
    overlap_summary = packed.groupby([overlap_grain, "Start Month"], as_index=False).agg(
        Active_Batches=("SFDC Code", "nunique"),
        AOP_Target=("AOP Target", "sum"),
        AOP_Apps=("AOP Apps", "sum"),
        Avg_Enroll_per_Day=("Likely Enrollments per Day", "mean"),
    )
    overlap_summary["MonthLabel"] = overlap_summary["Start Month"].dt.strftime(MONTH_FORMAT)

    o1, o2 = st.columns(2)
    with o1:
        st.plotly_chart(
            px.bar(
                overlap_summary,
                x="MonthLabel",
                y="Active_Batches",
                color=overlap_grain,
                title=f"Monthly Active Batch Starts by {overlap_grain}"
            ),
            use_container_width=True
        )
    with o2:
        st.plotly_chart(
            px.line(
                overlap_summary,
                x="MonthLabel",
                y="AOP_Target",
                color=overlap_grain,
                markers=True,
                title=f"Monthly AOP Target Load by {overlap_grain}"
            ),
            use_container_width=True
        )

    st.markdown("### Institute-wise date analysis")
    inst_date = prog_dates.groupby("Institute", as_index=False).agg(
        Programs=("Base Program","nunique"),
        Batches=("SFDC Code","nunique"),
        AOP_Target=("AOP Target","sum"),
        AOP_Apps=("AOP Apps","sum"),
        AOP_GSV=("AOP GSV","sum"),
        Avg_Sales_Window=("Sales Window Days","mean"),
        Avg_Enroll_per_Day=("Likely Enrollments per Day","mean"),
        Avg_Apps_per_Day=("Likely Applications per Day","mean"),
    ).sort_values("AOP_GSV", ascending=False)
    i1, i2 = st.columns(2)
    with i1:
        st.plotly_chart(px.bar(inst_date.head(15), x="Institute", y="AOP_GSV", title="Institute-wise AOP GSV"), use_container_width=True)
    with i2:
        st.plotly_chart(px.bar(inst_date.head(15), x="Institute", y="Avg_Enroll_per_Day", title="Institute-wise Avg Enrollments per Day"), use_container_width=True)
    st.dataframe(inst_date, use_container_width=True, hide_index=True)

    st.markdown("### Program-wise date analysis")
    prog_date_summary = prog_dates.groupby(
        ["Base Program","Institute","Inside Sales SM","Inside Sales TL"], as_index=False
    ).agg(
        Batches=("SFDC Code","nunique"),
        AOP_Target=("AOP Target","sum"),
        AOP_Apps=("AOP Apps","sum"),
        AOP_GSV=("AOP GSV","sum"),
        Min_SSD=("SSD (T)","min"),
        Max_SED=("SED (T)","max"),
        Max_AO=("AO (T)","max"),
        Avg_Sales_Window=("Sales Window Days","mean"),
        Avg_Enroll_per_Day=("Likely Enrollments per Day","mean"),
        Avg_Apps_per_Day=("Likely Applications per Day","mean"),
    ).sort_values(["Avg_Enroll_per_Day","AOP_GSV"], ascending=[False, False])

    prog_focus = st.selectbox("Choose Base Program for detailed date view", sorted(prog_date_summary["Base Program"].astype(str).unique().tolist()))
    prog_focus_scope = prog_dates[prog_dates["Base Program"].astype(str) == prog_focus].copy().sort_values("SSD (T)")

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(
            px.timeline(
                prog_focus_scope,
                x_start="SSD (T)",
                x_end="SED (T)",
                y="SFDC Code",
                color="Inside Sales SM",
                hover_data=["Institute","AOP_Target","Likely Enrollments per Day","AO (T)"],
                title=f"Batch Timeline - {prog_focus}"
            ).update_yaxes(autorange="reversed"),
            use_container_width=True
        )
    with p2:
        st.plotly_chart(
            px.bar(
                prog_focus_scope,
                x="SFDC Code",
                y="Likely Enrollments per Day",
                color="Inside Sales SM",
                title=f"Likely Enrollments per Day - {prog_focus}"
            ),
            use_container_width=True
        )

    st.dataframe(prog_focus_scope[[
        "Institute","Program Name","SFDC Code","Inside Sales SM","Inside Sales TL",
        "SSD (T)","SED (T)","AO (T)","Sales Window Days","AOP Target","AOP Apps","AOP GSV",
        "Likely Enrollments per Day","Likely Applications per Day","Likely GSV per Day","Target Intensity"
    ]], use_container_width=True, hide_index=True)

    st.markdown("### Auto insights")
    if not prog_dates.empty:
        tightest = prog_dates.dropna(subset=["Likely Enrollments per Day"]).sort_values("Likely Enrollments per Day", ascending=False).head(1)
        longest = prog_dates.dropna(subset=["Sales Window Days"]).sort_values("Sales Window Days", ascending=False).head(1)
        shortest = prog_dates.dropna(subset=["Sales Window Days"]).sort_values("Sales Window Days", ascending=True).head(1)
        delayed = prog_dates.dropna(subset=["SSD to AO Gap"]).sort_values("SSD to AO Gap", ascending=False).head(1)

        c1, c2 = st.columns(2)
        with c1:
            if not tightest.empty:
                r = tightest.iloc[0]
                st.warning(
                    f"Highest daily enrollment pressure is on **{r['SFDC Code']}** "
                    f"with **{r['Likely Enrollments per Day']:.2f} enrollments/day** "
                    f"over a **{int(r['Sales Window Days'])}-day** sales window."
                )
            if not shortest.empty:
                r = shortest.iloc[0]
                st.info(
                    f"Shortest sales window is **{r['SFDC Code']}** at **{int(r['Sales Window Days'])} days**, "
                    f"which may need sharper team focus."
                )
        with c2:
            if not longest.empty:
                r = longest.iloc[0]
                st.success(
                    f"Longest sales window is **{r['SFDC Code']}** at **{int(r['Sales Window Days'])} days**, "
                    f"giving better distribution of effort."
                )
            if not delayed.empty:
                r = delayed.iloc[0]
                st.info(
                    f"Largest SSD to AO gap is **{r['SFDC Code']}** at **{int(r['SSD to AO Gap'])} days**. "
                    f"This can help plan follow-up runway after sales start."
                )

    st.download_button(
        "Download Program Dates Analysis CSV",
        data=prog_dates.to_csv(index=False).encode("utf-8"),
        file_name="program_dates_analysis.csv",
        mime="text/csv"
    )

st.markdown("---")
st.markdown("Current build keeps all earlier features and adds Pill 3: Prog. Dates Analysis with SSD (T), SED (T), AO (T), Gantt-style visibility, overlap view, and likely per-day effort analysis.")
