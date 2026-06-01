# -*- coding: utf-8 -*-
"""
Customer Satisfaction Quality Dashboard
航空旅客滿意度改善計畫 — TQM / DMAIC 期末專題儀表板

說明：
    本程式由 Service Quality Team 視角，監控整體旅客滿意度、追蹤關鍵 CTQ、
    聚焦主要改善項目(Online Boarding)、指派改善行動並支援 PDCA 持續改善。

    缺失值處理沿用簡報(PDF)的方式：
      1. 合併 train + test
      2. 移除 ID 欄
      3. 直接刪除 Arrival Delay 缺失的列(非中位數補值)
      4. 14 個評分欄的 0 視為缺失，轉成 NaN
    以上處理可重現簡報數字：Total=129,487、Valid(complete)=119,204、
    Satisfaction=43.45%、Service Recovery(arr delay>0)=38.38%。

執行方式：
    streamlit run dashboard.py
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# 全域常數
# =============================================================================

st.set_page_config(
    page_title="Customer Satisfaction Quality Dashboard",
    layout="wide",
)

# 需移除的 ID 欄
ID_COLS = ["Unnamed: 0", "id", "ID"]

# 14 個服務評分欄(1–5 分；0 視為缺失)
RATING_COLS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]

# 主要改善項目
PRIMARY_FOCUS = "Online boarding"

# 複合 CTQ 採用的 6 個關鍵項目
KEY_CTQ = [
    "Online boarding",
    "Inflight entertainment",
    "Leg room service",
    "Inflight wifi service",
    "Seat comfort",
    "On-board service",
]

# 延誤欄位
DELAY_COLS = ["Departure Delay in Minutes", "Arrival Delay in Minutes"]

# 分數類目標(各 CTQ 目標 4.0)
SCORE_TARGET = 4.0

# 燈號容差：分數類 0.3、比率類 5 個百分點
SCORE_TOL = 0.3
RATE_TOL = 5.0

# 服務項目 → 負責團隊
TEAM_MAPPING = {
    "Online boarding": "Digital Service Team / Ground Operation Team",
    "Inflight entertainment": "Inflight Product Team",
    "Leg room service": "Inflight Product Team / Product Planning Team",
    "Inflight wifi service": "Inflight Product Team / IT Vendor",
    "Seat comfort": "Inflight Product Team / Cabin Service Team",
    "On-board service": "Cabin Service Team",
    "Cleanliness": "Cabin Service Team / Cleaning Team",
    "Baggage handling": "Ground Operation Team / Baggage Service Team",
    "Checkin service": "Ground Operation Team",
    "Ease of Online booking": "Digital Service Team",
    "Departure/Arrival time convenient": "Ground Operation Team",
    "Gate location": "Ground Operation Team",
    "Food and drink": "Inflight Product Team",
    "Inflight service": "Cabin Service Team",
}

# 服務項目 → 建議行動
ACTION_MAPPING = {
    "Online boarding": "Review app interface, boarding pass access, gate update accuracy, and boarding instructions.",
    "Inflight entertainment": "Review entertainment system reliability, content availability, and device failure records.",
    "Leg room service": "Conduct stratification by class and route; review long-term seat configuration.",
    "Inflight wifi service": "Review Wi-Fi vendor performance, disconnection logs, and technical issue reports.",
    "Seat comfort": "Inspect seat condition, maintenance records, and route-specific complaints.",
    "On-board service": "Conduct SOP audit, crew retraining, and passenger feedback review.",
    "Cleanliness": "Use cleaning check sheets and audit cabin cleaning process.",
    "Baggage handling": "Review baggage tracking, response time, and complaint handling process.",
}

STATUS_OPTIONS = ["Not Started", "In Progress", "Completed", "Need Re-analysis"]
SOP_OPTIONS = ["No", "In Progress", "Yes"]


# =============================================================================
# 資料載入與前處理
# =============================================================================

@st.cache_data(show_spinner=False)
def load_data(file_bytes_list, local_fallback=True):
    """讀取 1~2 個 CSV(以 bytes 傳入以利快取)；若皆無則嘗試讀取本地 train.csv / test.csv。

    回傳：合併後的原始 DataFrame，以及資料來源說明字串。
    """
    frames = []
    sources = []

    # 來源 1：使用者上傳的檔案
    for name, content in file_bytes_list:
        try:
            frames.append(pd.read_csv(pd.io.common.BytesIO(content)))
            sources.append(name)
        except Exception as e:  # 單一檔案失敗不影響整體
            st.warning(f"Failed to read {name}: {e}")

    # 來源 2：本地後備檔案
    if not frames and local_fallback:
        for name in ["train.csv", "test.csv"]:
            if os.path.exists(name):
                frames.append(pd.read_csv(name))
                sources.append(name)

    if not frames:
        return None, ""

    df = pd.concat(frames, ignore_index=True)
    return df, ", ".join(sources)


@st.cache_data(show_spinner=False)
def preprocess_data(df):
    """資料清理(沿用簡報口徑)。回傳處理後的 DataFrame。"""
    df = df.copy()

    # 1. 移除 ID 欄
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns], errors="ignore")

    # 2. 直接刪除 Arrival Delay 缺失的列(簡報採此法，不做中位數補值)
    if "Arrival Delay in Minutes" in df.columns:
        df = df.dropna(subset=["Arrival Delay in Minutes"])

    # 3. 評分欄 0 → NaN(0 代表 not applicable / 未填)
    for c in RATING_COLS:
        if c in df.columns:
            df[c] = df[c].replace(0, np.nan)

    # 4. 建立二元滿意 / 缺陷變數
    if "satisfaction" in df.columns:
        df["sat_bin"] = (df["satisfaction"] == "satisfied").astype(int)
        df["defect"] = (df["satisfaction"] == "neutral or dissatisfied").astype(int)

    df = df.reset_index(drop=True)

    # 5. 衍生分組欄(供側邊欄篩選)
    if "Age" in df.columns:
        df["Age Group"] = pd.cut(
            df["Age"],
            bins=[-np.inf, 18, 30, 45, 60, np.inf],
            labels=["0-18", "19-30", "31-45", "46-60", "61+"],
        )
    if "Flight Distance" in df.columns:
        df["Flight Distance Group"] = pd.cut(
            df["Flight Distance"],
            bins=[-np.inf, 1000, 3000, np.inf],
            labels=["Short-haul (<=1000)", "Medium-haul (1001-3000)", "Long-haul (>3000)"],
        )
    if "Arrival Delay in Minutes" in df.columns:
        df["Delay Group"] = pd.cut(
            df["Arrival Delay in Minutes"],
            bins=[-np.inf, 0, 15, 60, np.inf],
            labels=["No Delay", "Minor Delay (1-15)", "Moderate Delay (16-60)", "Long Delay (>60)"],
        )

    # 6. 複合 CTQ：6 項逐列 nanmean
    key_present = [c for c in KEY_CTQ if c in df.columns]
    if key_present:
        df["Key Service Quality Score"] = df[key_present].mean(axis=1)

    return df


def available_ratings(df):
    """回傳資料中實際存在的評分欄。"""
    return [c for c in RATING_COLS if c in df.columns]


def has_delay_cols(df):
    return all(c in df.columns for c in DELAY_COLS)


# =============================================================================
# 側邊欄篩選
# =============================================================================

def apply_filters(df):
    """依側邊欄選項過濾資料；回傳過濾後 DataFrame。"""
    st.sidebar.header("🔎 Filters")

    filtered = df.copy()

    # 類別型篩選器(以 multiselect 呈現，預設全選)
    cat_filters = [
        ("Class", "Class"),
        ("Type of Travel", "Type of Travel"),
        ("Customer Type", "Customer Type"),
        ("Gender", "Gender"),
        ("Age Group", "Age Group"),
        ("Flight Distance Group", "Flight Distance Group"),
        ("Delay Group", "Delay Group"),
    ]

    for label, col in cat_filters:
        if col not in df.columns:
            continue
        # 取得選項(依類別順序，去除 NaN)
        if str(df[col].dtype) == "category":
            opts = [o for o in df[col].cat.categories if o in df[col].unique()]
        else:
            opts = sorted([o for o in df[col].dropna().unique()])
        selected = st.sidebar.multiselect(label, options=opts, default=opts)
        if selected:
            filtered = filtered[filtered[col].isin(selected)]

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Filtered passengers: **{len(filtered):,}** / {len(df):,}"
    )
    return filtered


# =============================================================================
# KPI 計算
# =============================================================================

def safe_rate(numer, denom):
    """避免除以 0 的比率計算(回傳百分比)。"""
    return (numer / denom * 100) if denom else np.nan


def calculate_kpis(df):
    """計算主要 KPI；回傳 dict。所有比率皆有除零保護。"""
    k = {}
    total = len(df)
    k["total"] = total

    if "sat_bin" in df.columns:
        sat = int(df["sat_bin"].sum())
        k["satisfaction_rate"] = safe_rate(sat, total)
        k["dissatisfaction_rate"] = safe_rate(total - sat, total)
    else:
        k["satisfaction_rate"] = k["dissatisfaction_rate"] = np.nan

    # Service Recovery：延誤旅客(arrival delay > 0)中滿意者比例
    if has_delay_cols(df) and "sat_bin" in df.columns:
        delayed = df[df["Arrival Delay in Minutes"] > 0]
        k["delayed_n"] = len(delayed)
        k["service_recovery"] = safe_rate(int(delayed["sat_bin"].sum()), len(delayed))
    else:
        k["delayed_n"] = 0
        k["service_recovery"] = np.nan

    # 複合 Key Service Quality Score
    if "Key Service Quality Score" in df.columns:
        k["key_quality"] = df["Key Service Quality Score"].mean()
    else:
        k["key_quality"] = np.nan

    # 延誤統計
    if has_delay_cols(df):
        k["avg_arr_delay"] = df["Arrival Delay in Minutes"].mean()
        k["avg_dep_delay"] = df["Departure Delay in Minutes"].mean()
        long_delay = (
            (df["Arrival Delay in Minutes"] > 30) | (df["Departure Delay in Minutes"] > 30)
        )
        k["long_delay_rate"] = safe_rate(int(long_delay.sum()), len(df))

    # 各關鍵 CTQ 平均
    for c in KEY_CTQ:
        if c in df.columns:
            k[c] = df[c].mean()
    return k


def status_color(value, target, higher_is_better=True, tol=SCORE_TOL):
    """依與目標的差距回傳燈號顏色(green / orange / red)。"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "gray"
    if higher_is_better:
        if value >= target:
            return "green"
        elif value >= target - tol:
            return "orange"
        return "red"
    else:  # 越低越好(如不滿意率)
        if value <= target:
            return "green"
        elif value <= target + tol:
            return "orange"
        return "red"


def kpi_card(col, label, value, target=None, higher_is_better=True,
             tol=SCORE_TOL, unit="", fmt="{:.2f}"):
    """以彩色狀態條呈現 KPI 卡片。"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        disp = "N/A"
        color = "gray"
    else:
        disp = fmt.format(value) + unit
        color = (
            status_color(value, target, higher_is_better, tol)
            if target is not None else "#4b5563"
        )
    target_txt = ""
    if target is not None:
        target_txt = f"<div style='font-size:0.75rem;color:#6b7280;'>Target: {fmt.format(target)}{unit}</div>"
    col.markdown(
        f"""
        <div style='border:1px solid #e5e7eb;border-left:6px solid {color};
                    border-radius:8px;padding:0.7rem 0.9rem;background:#ffffff;'>
            <div style='font-size:0.8rem;color:#374151;'>{label}</div>
            <div style='font-size:1.6rem;font-weight:700;color:{color};'>{disp}</div>
            {target_txt}
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 圖表函式
# =============================================================================

def rate_by_segment(df, seg_col):
    """計算各區隔的滿意率(%)，回傳 DataFrame[seg_col, Satisfaction Rate]。"""
    g = (
        df.groupby(seg_col, observed=True)["sat_bin"]
        .mean()
        .mul(100)
        .reset_index(name="Satisfaction Rate")
    )
    return g


def plot_p_chart(df, n_periods=12):
    """以偽期間繪製不滿意率 P 管制圖(示範用)。"""
    if "defect" not in df.columns or len(df) < n_periods:
        return None
    # 依現有列順序切成等分批
    idx = np.array_split(np.arange(len(df)), n_periods)
    rates, sizes = [], []
    for part in idx:
        sub = df.iloc[part]
        sizes.append(len(sub))
        rates.append(sub["defect"].mean())
    n = int(np.mean(sizes))
    p_bar = df["defect"].mean()
    se = np.sqrt(p_bar * (1 - p_bar) / n) if n else 0
    ucl = p_bar + 3 * se
    lcl = max(p_bar - 3 * se, 0)

    periods = list(range(1, n_periods + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=periods, y=[r * 100 for r in rates],
                             mode="lines+markers", name="Dissatisfaction Rate"))
    fig.add_hline(y=p_bar * 100, line_dash="solid", line_color="green",
                  annotation_text="Center (p̄)")
    fig.add_hline(y=ucl * 100, line_dash="dash", line_color="red",
                  annotation_text="UCL")
    fig.add_hline(y=lcl * 100, line_dash="dash", line_color="red",
                  annotation_text="LCL")
    fig.update_layout(
        title="P-chart: Pseudo-period dissatisfaction rate (for demonstration)",
        xaxis_title="Pseudo period", yaxis_title="Dissatisfaction Rate (%)",
        height=400,
    )
    return fig


def plot_pareto(df, scope="All passengers"):
    """低分(<=2)計數 Pareto 圖。scope 可為 'All passengers' 或 'Dissatisfied only'。"""
    cols = available_ratings(df)
    if not cols:
        return None, None
    sub = df if scope == "All passengers" else df[df["defect"] == 1]
    counts = {c: int((sub[c] <= 2).sum()) for c in cols}
    pareto = (
        pd.DataFrame({"CTQ": list(counts.keys()), "Low-score count": list(counts.values())})
        .sort_values("Low-score count", ascending=False)
        .reset_index(drop=True)
    )
    total = pareto["Low-score count"].sum()
    pareto["Cumulative %"] = (
        pareto["Low-score count"].cumsum() / total * 100 if total else 0
    )

    fig = go.Figure()
    fig.add_trace(go.Bar(x=pareto["CTQ"], y=pareto["Low-score count"],
                         name="Low-score count", marker_color="#1f77b4"))
    fig.add_trace(go.Scatter(x=pareto["CTQ"], y=pareto["Cumulative %"],
                             name="Cumulative %", yaxis="y2",
                             mode="lines+markers", line=dict(color="#ff7f0e")))
    fig.add_hline(y=80, line_dash="dash", line_color="gray", yref="y2",
                  annotation_text="80%")
    fig.update_layout(
        title=f"Pareto of Low-score (<=2) Service Items — {scope}",
        yaxis=dict(title="Low-score count"),
        yaxis2=dict(title="Cumulative %", overlaying="y", side="right", range=[0, 105]),
        height=450, xaxis_tickangle=-40, legend=dict(orientation="h"),
    )
    return fig, pareto


def plot_score_gap(df):
    """滿意 vs 不滿意 平均分差距圖(與簡報 Pareto Gap 一致)。"""
    cols = available_ratings(df)
    if not cols or "sat_bin" not in df.columns:
        return None, None
    sat = df[df["sat_bin"] == 1]
    dis = df[df["sat_bin"] == 0]
    rows = []
    for c in cols:
        gap = sat[c].mean() - dis[c].mean()
        rows.append({"CTQ": c, "Score gap": gap})
    gap_df = pd.DataFrame(rows).sort_values("Score gap", ascending=True)
    fig = px.bar(gap_df, x="Score gap", y="CTQ", orientation="h",
                 title="Satisfied − Dissatisfied Mean Score Gap (larger = stronger driver)",
                 color="Score gap", color_continuous_scale="RdBu")
    fig.update_layout(height=500)
    return fig, gap_df.sort_values("Score gap", ascending=False)


def plot_ctq_scores(df):
    """各關鍵 CTQ 平均分長條圖，含 4.0 目標線。"""
    rows = []
    for c in KEY_CTQ + ["Key Service Quality Score"]:
        if c in df.columns:
            rows.append({"CTQ": c, "Average score": df[c].mean()})
    if not rows:
        return None
    sdf = pd.DataFrame(rows).sort_values("Average score")
    fig = px.bar(sdf, x="Average score", y="CTQ", orientation="h",
                 title="CTQ Average Scores", color="Average score",
                 color_continuous_scale="Blues", range_x=[1, 5])
    fig.add_vline(x=SCORE_TARGET, line_dash="dash", line_color="red",
                  annotation_text="Target 4.0")
    fig.update_layout(height=420)
    return fig


def plot_online_boarding_analysis(df):
    """回傳 Online Boarding 相關圖表 dict。"""
    out = {}
    col = PRIMARY_FOCUS
    if col not in df.columns:
        return out

    # 1. 分數分布
    dist = df[col].dropna().value_counts().sort_index().reset_index()
    dist.columns = ["Score", "Count"]
    out["dist"] = px.bar(dist, x="Score", y="Count",
                         title="Online Boarding Score Distribution")

    # 2. 各分數的滿意率
    if "sat_bin" in df.columns:
        sr = (df.dropna(subset=[col]).groupby(col)["sat_bin"].mean()
              .mul(100).reset_index(name="Satisfaction Rate"))
        out["sat_by_score"] = px.line(sr, x=col, y="Satisfaction Rate", markers=True,
                                      title="Satisfaction Rate by Online Boarding Score")

    # 3. 各艙等平均
    if "Class" in df.columns:
        cc = df.groupby("Class", observed=True)[col].mean().reset_index()
        out["by_class"] = px.bar(cc, x="Class", y=col,
                                 title="Online Boarding Score by Class", range_y=[1, 5])

    # 4. 各旅行型態平均
    if "Type of Travel" in df.columns:
        tt = df.groupby("Type of Travel", observed=True)[col].mean().reset_index()
        out["by_travel"] = px.bar(tt, x="Type of Travel", y=col,
                                  title="Online Boarding Score by Type of Travel", range_y=[1, 5])
    return out


# =============================================================================
# 靜態表格（Control Plan / PDCA / 反應規則）
# =============================================================================

def create_control_plan():
    """正式管制計畫(Formal Control Plan)。"""
    return pd.DataFrame([
        {"Level": "Program Outcome", "Control Item": "Overall Customer Satisfaction",
         "Metric": "Satisfaction Rate / Dissatisfaction Rate",
         "Monitoring Method": "Customer Satisfaction Dashboard, P-chart", "Frequency": "Monthly",
         "Accountable Unit": "Service Quality Team", "Execution / Supporting Unit": "All related teams",
         "Reaction Plan": "If dissatisfaction rate exceeds UCL or satisfaction rate drops for two periods, review top low-score CTQs and launch cross-functional corrective actions."},
        {"Level": "Primary Improvement Focus", "Control Item": "Online Boarding",
         "Metric": "Online Boarding Score",
         "Monitoring Method": "CTQ Dashboard, Trend Chart, Online Boarding Issue Check Sheet", "Frequency": "Monthly",
         "Accountable Unit": "Service Quality Team", "Execution / Supporting Unit": "Digital Service Team, Ground Operation Team",
         "Reaction Plan": "If score < 4.0 or decreases for two consecutive periods, review app interface, boarding pass access, boarding instruction clarity, gate update accuracy, and system error logs."},
        {"Level": "Supporting CTQ", "Control Item": "Inflight Entertainment",
         "Metric": "Inflight Entertainment Score",
         "Monitoring Method": "Survey Trend Chart, Passenger Feedback Report", "Frequency": "Monthly",
         "Accountable Unit": "Service Quality Team", "Execution / Supporting Unit": "Inflight Product Team",
         "Reaction Plan": "If score < 4.0, review content availability, system reliability, and device failure records."},
        {"Level": "Supporting CTQ", "Control Item": "Leg Room",
         "Metric": "Leg Room Score",
         "Monitoring Method": "Trend Chart by Class / Route / Flight Distance", "Frequency": "Quarterly",
         "Accountable Unit": "Service Quality Team", "Execution / Supporting Unit": "Inflight Product Team, Product Planning Team",
         "Reaction Plan": "If score remains below target in specific segments, conduct stratification and evaluate long-term cabin or seat assignment improvement."},
        {"Level": "Supporting CTQ", "Control Item": "Inflight Wifi",
         "Metric": "Inflight Wifi Score / Wifi Issue Rate",
         "Monitoring Method": "Survey Trend Chart, Wi-Fi System Log", "Frequency": "Monthly",
         "Accountable Unit": "Service Quality Team", "Execution / Supporting Unit": "Inflight Product Team, IT Vendor",
         "Reaction Plan": "If score < 4.0 or disconnection complaints increase, review vendor performance and technical failure logs."},
        {"Level": "Supporting CTQ", "Control Item": "Seat Comfort",
         "Metric": "Seat Comfort Score",
         "Monitoring Method": "Survey Trend Chart, Seat Condition Check Sheet", "Frequency": "Monthly / Quarterly",
         "Accountable Unit": "Service Quality Team", "Execution / Supporting Unit": "Inflight Product Team, Cabin Service Team",
         "Reaction Plan": "If score drops, inspect seat condition, maintenance records, and comfort-related complaints."},
        {"Level": "Supporting CTQ", "Control Item": "On-Board Service",
         "Metric": "On-Board Service Score",
         "Monitoring Method": "SOP Audit, Passenger Feedback, Monitoring Chart", "Frequency": "Monthly",
         "Accountable Unit": "Service Quality Team", "Execution / Supporting Unit": "Cabin Service Team",
         "Reaction Plan": "If score drops, conduct service SOP audit, crew retraining, and service process review."},
        {"Level": "Recovery CTQ", "Control Item": "Service Recovery for Delayed Passengers",
         "Metric": "Service Recovery Responsiveness",
         "Monitoring Method": "Delay Passenger Survey, Delay Recovery Check Sheet, System Log", "Frequency": "Each delayed flight / Monthly",
         "Accountable Unit": "Service Quality Team", "Execution / Supporting Unit": "Ground Operation Team",
         "Reaction Plan": "If recovery rate is below target, review delay notification timing, message content, and service recovery SOP."},
        {"Level": "Monthly Review", "Control Item": "Monthly Low-Score Drivers",
         "Metric": "Top 5 Low-Score Service Items",
         "Monitoring Method": "Monthly Pareto Chart", "Frequency": "Monthly",
         "Accountable Unit": "Service Quality Team", "Execution / Supporting Unit": "Related functional team based on issue",
         "Reaction Plan": "If a service item remains in the top 3 for two consecutive periods, assign a corrective action project to the responsible functional team."},
    ])


def create_pdca_table():
    """改善行動追蹤表預設列。"""
    return pd.DataFrame([
        {"Triggered Issue": "Online Boarding Score below 4.0", "CTQ": "Online boarding",
         "Assigned Team": TEAM_MAPPING["Online boarding"],
         "Corrective Action": ACTION_MAPPING["Online boarding"],
         "Due Date": "", "Status": "Not Started", "Effectiveness Check": "", "SOP Updated": "No"},
        {"Triggered Issue": "Online Boarding remains top low-score driver", "CTQ": "Online boarding",
         "Assigned Team": TEAM_MAPPING["Online boarding"],
         "Corrective Action": "Conduct 5 Whys on online boarding low-score root causes.",
         "Due Date": "", "Status": "Not Started", "Effectiveness Check": "", "SOP Updated": "No"},
        {"Triggered Issue": "Inflight Wifi Score below 4.0", "CTQ": "Inflight wifi service",
         "Assigned Team": TEAM_MAPPING["Inflight wifi service"],
         "Corrective Action": ACTION_MAPPING["Inflight wifi service"],
         "Due Date": "", "Status": "Not Started", "Effectiveness Check": "", "SOP Updated": "No"},
        {"Triggered Issue": "On-Board Service Score drops", "CTQ": "On-board service",
         "Assigned Team": TEAM_MAPPING["On-board service"],
         "Corrective Action": ACTION_MAPPING["On-board service"],
         "Due Date": "", "Status": "Not Started", "Effectiveness Check": "", "SOP Updated": "No"},
        {"Triggered Issue": "Service Recovery Responsiveness below target", "CTQ": "Delay handling",
         "Assigned Team": "Ground Operation Team",
         "Corrective Action": "Review delay communication and service recovery SOP.",
         "Due Date": "", "Status": "Not Started", "Effectiveness Check": "", "SOP Updated": "No"},
        {"Triggered Issue": "Dissatisfaction Rate exceeds UCL", "CTQ": "Overall",
         "Assigned Team": "Service Quality Team",
         "Corrective Action": "Review Pareto chart and open corrective action for top driver.",
         "Due Date": "", "Status": "Not Started", "Effectiveness Check": "", "SOP Updated": "No"},
    ])


def reaction_rules():
    return pd.DataFrame([
        ["Dissatisfaction Rate exceeds UCL", "Service Quality Team", "Related team based on top low-score CTQ", "Review Pareto chart and open corrective action"],
        ["Online Boarding Score < 4.0", "Service Quality Team", "Digital Service Team / Ground Operation Team", "Review app interface, QR code access, gate update, and boarding instructions"],
        ["Online Boarding Score drops for 2 consecutive periods", "Service Quality Team", "Digital Service Team / Ground Operation Team", "Conduct 5 Whys and update Online Boarding SOP"],
        ["Inflight Wifi Score < 4.0", "Service Quality Team", "Inflight Product Team / IT Vendor", "Review Wi-Fi system logs and vendor performance"],
        ["On-Board Service Score drops", "Service Quality Team", "Cabin Service Team", "Conduct SOP audit and crew retraining"],
        ["Service Recovery Responsiveness below target", "Service Quality Team", "Ground Operation Team", "Review delay communication and service recovery SOP"],
        ["Corrective action overdue", "Service Quality Team", "Assigned team", "Escalate in monthly CTQ review meeting"],
    ], columns=["Trigger", "Responsible Program Owner", "Execution Team", "Reaction"])


# =============================================================================
# 主程式
# =============================================================================

def main():
    st.title("Customer Satisfaction Quality Dashboard")
    st.caption(
        "Airline Passenger Satisfaction Improvement Program — Service Quality Team (TQM / DMAIC)"
    )

    # ---- 資料上傳 ----
    st.sidebar.header("📁 Data")
    uploads = st.sidebar.file_uploader(
        "Upload train.csv and/or test.csv", type=["csv"], accept_multiple_files=True
    )
    file_bytes = [(f.name, f.getvalue()) for f in uploads] if uploads else []

    raw, source = load_data(file_bytes)
    if raw is None:
        st.info(
            "Please upload `train.csv` and/or `test.csv` in the sidebar "
            "(or place them next to this script)."
        )
        st.stop()

    # ---- 欄位檢查 ----
    expected = set(RATING_COLS + ["satisfaction", "Class", "Type of Travel"])
    missing = [c for c in expected if c not in raw.columns]
    if missing:
        st.warning("Missing expected columns (handled gracefully): " + ", ".join(missing))

    # ---- 前處理 ----
    df_all = preprocess_data(raw)            # 全資料(baseline)
    base_kpis = calculate_kpis(df_all)       # baseline KPI(未篩選)
    df = apply_filters(df_all)               # 套用側邊欄篩選

    if df.empty:
        st.error("No data after filtering. Please relax the filters in the sidebar.")
        st.stop()

    k = calculate_kpis(df)

    # ---- 目標(baseline 為未篩選全資料) ----
    targets = {
        "satisfaction_rate": base_kpis["satisfaction_rate"] + 10,
        "dissatisfaction_rate": base_kpis["dissatisfaction_rate"] - 10,
        "service_recovery": (base_kpis["service_recovery"] + 10)
        if not np.isnan(base_kpis["service_recovery"]) else np.nan,
        "key_quality": SCORE_TARGET,
    }

    st.caption(
        f"Data source: {source}  |  Total (after preprocessing): "
        f"{base_kpis['total']:,}  |  Filtered: {k['total']:,}"
    )

    tabs = st.tabs([
        "1. Program Overview",
        "2. Online Boarding Focus",
        "3. Supporting CTQs",
        "4. Pareto & Low-Score Drivers",
        "5. PDCA Tracking",
        "6. Control Plan",
    ])

    # =========================================================================
    # Section 1 — Program Outcome Overview
    # =========================================================================
    with tabs[0]:
        st.subheader("Program Outcome Overview")
        c = st.columns(5)
        kpi_card(c[0], "Total Valid Passengers", k["total"], fmt="{:,.0f}")
        kpi_card(c[1], "Satisfaction Rate", k["satisfaction_rate"],
                 targets["satisfaction_rate"], True, RATE_TOL, "%", "{:.2f}")
        kpi_card(c[2], "Dissatisfaction Rate", k["dissatisfaction_rate"],
                 targets["dissatisfaction_rate"], False, RATE_TOL, "%", "{:.2f}")
        kpi_card(c[3], "Service Recovery", k["service_recovery"],
                 targets["service_recovery"], True, RATE_TOL, "%", "{:.2f}")
        kpi_card(c[4], "Key Service Quality Score", k["key_quality"],
                 targets["key_quality"], True, SCORE_TOL, "", "{:.2f}")

        if not has_delay_cols(df):
            st.warning("Delay columns missing — Service Recovery metric is hidden.")

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            if "satisfaction" in df.columns:
                vc = df["satisfaction"].value_counts().reset_index()
                vc.columns = ["satisfaction", "count"]
                st.plotly_chart(
                    px.bar(vc, x="satisfaction", y="count",
                           title="Satisfaction Distribution"),
                    use_container_width=True)
        with col2:
            if "Class" in df.columns:
                st.plotly_chart(
                    px.bar(rate_by_segment(df, "Class"), x="Class",
                           y="Satisfaction Rate", title="Satisfaction Rate by Class",
                           range_y=[0, 100]),
                    use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            if "Type of Travel" in df.columns:
                st.plotly_chart(
                    px.bar(rate_by_segment(df, "Type of Travel"), x="Type of Travel",
                           y="Satisfaction Rate", title="Satisfaction Rate by Type of Travel",
                           range_y=[0, 100]),
                    use_container_width=True)
        with col4:
            fig_p = plot_p_chart(df)
            if fig_p is not None:
                st.plotly_chart(fig_p, use_container_width=True)

        if has_delay_cols(df):
            st.markdown("**Delay metrics**")
            d = st.columns(3)
            kpi_card(d[0], "Avg Arrival Delay (min)", k.get("avg_arr_delay"), fmt="{:.1f}")
            kpi_card(d[1], "Avg Departure Delay (min)", k.get("avg_dep_delay"), fmt="{:.1f}")
            kpi_card(d[2], "Long Delay Rate (>30 min)", k.get("long_delay_rate"),
                     unit="%", fmt="{:.2f}")

    # =========================================================================
    # Section 2 — Online Boarding Focus
    # =========================================================================
    with tabs[1]:
        st.subheader("Primary Improvement Focus — Online Boarding")
        if PRIMARY_FOCUS not in df.columns:
            st.warning("`Online boarding` column missing.")
        else:
            ob = df[PRIMARY_FOCUS]
            ob_mean = ob.mean()
            low_rate = safe_rate(int((ob <= 2).sum()), int(ob.notna().sum()))
            sr_high = safe_rate(int(df.loc[ob >= 4, "sat_bin"].sum()),
                                int((ob >= 4).sum())) if "sat_bin" in df else np.nan
            sr_low = safe_rate(int(df.loc[ob <= 2, "sat_bin"].sum()),
                               int((ob <= 2).sum())) if "sat_bin" in df else np.nan

            c = st.columns(5)
            kpi_card(c[0], "Online Boarding Score", ob_mean, SCORE_TARGET, True, SCORE_TOL)
            kpi_card(c[1], "Target Gap (4.0 − score)", SCORE_TARGET - ob_mean
                     if not np.isnan(ob_mean) else np.nan, fmt="{:.2f}")
            kpi_card(c[2], "Low-Score Rate (<=2)", low_rate, unit="%", fmt="{:.2f}")
            kpi_card(c[3], "Sat Rate | OB >= 4", sr_high, unit="%", fmt="{:.2f}")
            kpi_card(c[4], "Sat Rate | OB <= 2", sr_low, unit="%", fmt="{:.2f}")

            charts = plot_online_boarding_analysis(df)
            cc = st.columns(2)
            if "dist" in charts:
                cc[0].plotly_chart(charts["dist"], use_container_width=True)
            if "sat_by_score" in charts:
                cc[1].plotly_chart(charts["sat_by_score"], use_container_width=True)
            cc2 = st.columns(2)
            if "by_class" in charts:
                cc2[0].plotly_chart(charts["by_class"], use_container_width=True)
            if "by_travel" in charts:
                cc2[1].plotly_chart(charts["by_travel"], use_container_width=True)

            # 低分率分群(可選分群變數)
            seg_options = [s for s in ["Class", "Type of Travel", "Customer Type"]
                           if s in df.columns]
            if seg_options:
                seg = st.selectbox("Online Boarding low-score rate by segment", seg_options)
                tmp = df.dropna(subset=[PRIMARY_FOCUS]).copy()
                tmp["low"] = (tmp[PRIMARY_FOCUS] <= 2).astype(int)
                seg_df = (tmp.groupby(seg, observed=True)["low"].mean()
                          .mul(100).reset_index(name="Low-score Rate"))
                st.plotly_chart(
                    px.bar(seg_df, x=seg, y="Low-score Rate",
                           title=f"Online Boarding Low-score Rate by {seg}"),
                    use_container_width=True)

        # 議題分類模板(占位)
        st.markdown("##### Online Boarding Issue Breakdown Template")
        st.dataframe(pd.DataFrame([
            ["App usability problem", "App crash / slow loading at check-in", "Digital Service Team", "Review app stability and UI flow"],
            ["QR code / boarding pass problem", "QR code not scanning at gate", "Digital Service Team / Ground Operation Team", "Audit boarding pass generation & scanner"],
            ["Boarding instruction unclear", "Passenger unsure of boarding group", "Ground Operation Team", "Clarify boarding instructions & signage"],
            ["Gate update delay", "Gate change not pushed in time", "Ground Operation Team", "Improve gate update notification timing"],
            ["System error", "Boarding system downtime", "Digital Service Team", "Review system error logs & failover"],
        ], columns=["Issue Type", "Example", "Responsible Team", "Suggested Reaction"]),
            use_container_width=True, hide_index=True)

    # =========================================================================
    # Section 3 — Supporting CTQs
    # =========================================================================
    with tabs[2]:
        st.subheader("Supporting CTQ Monitoring")
        cards = st.columns(6)
        for i, c in enumerate(KEY_CTQ + ["Key Service Quality Score"]):
            if c in df.columns and i < 6:
                kpi_card(cards[i], c, df[c].mean(), SCORE_TARGET, True, SCORE_TOL)
        # 第 6 張放複合分數
        if "Key Service Quality Score" in df.columns:
            kpi_card(cards[5], "Key Service Quality Score",
                     df["Key Service Quality Score"].mean(), SCORE_TARGET, True, SCORE_TOL)

        fig = plot_ctq_scores(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

        rcols = [c for c in KEY_CTQ if c in df.columns]
        # 各艙等 / 旅行型態 CTQ 分數
        if "Class" in df.columns and rcols:
            melt = df.groupby("Class", observed=True)[rcols].mean().reset_index()
            m = melt.melt(id_vars="Class", var_name="CTQ", value_name="Score")
            st.plotly_chart(
                px.bar(m, x="CTQ", y="Score", color="Class", barmode="group",
                       title="CTQ Score by Class", range_y=[1, 5]),
                use_container_width=True)
        if "Type of Travel" in df.columns and rcols:
            melt = df.groupby("Type of Travel", observed=True)[rcols].mean().reset_index()
            m = melt.melt(id_vars="Type of Travel", var_name="CTQ", value_name="Score")
            st.plotly_chart(
                px.bar(m, x="CTQ", y="Score", color="Type of Travel", barmode="group",
                       title="CTQ Score by Type of Travel", range_y=[1, 5]),
                use_container_width=True)

        # 熱力圖(CTQ x Class)
        if "Class" in df.columns and rcols:
            heat = df.groupby("Class", observed=True)[rcols].mean().T
            st.plotly_chart(
                px.imshow(heat, text_auto=".2f", aspect="auto", color_continuous_scale="Blues",
                          title="Heatmap of CTQ Scores by Class"),
                use_container_width=True)

        # 相關矩陣
        if rcols:
            corr = df[rcols].corr()
            st.plotly_chart(
                px.imshow(corr, text_auto=".2f", aspect="auto",
                          color_continuous_scale="RdBu", zmin=-1, zmax=1,
                          title="Correlation Heatmap — Key CTQ Items"),
                use_container_width=True)

    # =========================================================================
    # Section 4 — Pareto & Low-Score Drivers
    # =========================================================================
    with tabs[3]:
        st.subheader("Low-Score Driver and Pareto Analysis")
        scope = st.radio("Low-score scope", ["All passengers", "Dissatisfied only"],
                         horizontal=True)
        fig_p, pareto = plot_pareto(df, scope)
        if fig_p:
            st.plotly_chart(fig_p, use_container_width=True)

        if pareto is not None and not pareto.empty:
            top5 = pareto.head(5).copy()
            total_valid = {c: int(df[c].notna().sum()) for c in available_ratings(df)}
            top5["Low-score rate (%)"] = top5.apply(
                lambda r: round(r["Low-score count"] / total_valid.get(r["CTQ"], np.nan) * 100, 2)
                if total_valid.get(r["CTQ"]) else np.nan, axis=1)
            top5["Related team"] = top5["CTQ"].map(TEAM_MAPPING)
            top5["Suggested action"] = top5["CTQ"].map(ACTION_MAPPING).fillna("")
            st.markdown("##### Top 5 Low-Score CTQ Items")
            st.dataframe(top5, use_container_width=True, hide_index=True)

        fig_gap, gap_df = plot_score_gap(df)
        if fig_gap:
            st.plotly_chart(fig_gap, use_container_width=True)

        # 羅吉斯迴歸重要性(占位，可選計算)
        st.markdown("##### Logistic Regression Importance")
        st.caption("Placeholder ranking from prior analysis; editable. "
                   "Optionally compute from the filtered data below.")
        default_rank = pd.DataFrame({
            "CTQ": ["Online boarding", "Inflight wifi service", "Leg room service",
                    "On-board service", "Inflight entertainment", "Seat comfort"],
            "Standardized coefficient (β)": [1.27, 0.79, 0.52, 0.46, 0.45, 0.22],
        })
        st.dataframe(default_rank, use_container_width=True, hide_index=True)

        if st.button("Compute logistic regression on filtered data (optional)"):
            try:
                from sklearn.linear_model import LogisticRegression
                from sklearn.preprocessing import StandardScaler
                rcols = [c for c in RATING_COLS if c in df.columns]
                model_df = df.dropna(subset=rcols + ["sat_bin"])
                if len(model_df) > 1000:
                    X = StandardScaler().fit_transform(model_df[rcols])
                    clf = LogisticRegression(max_iter=1000).fit(X, model_df["sat_bin"])
                    coef = (pd.DataFrame({"CTQ": rcols, "β": clf.coef_[0]})
                            .sort_values("β", ascending=False))
                    st.dataframe(coef, use_container_width=True, hide_index=True)
                else:
                    st.warning("Not enough complete rows to fit a stable model.")
            except ImportError:
                st.error("scikit-learn not installed. Run: pip install scikit-learn")

    # =========================================================================
    # Section 5 — PDCA Tracking
    # =========================================================================
    with tabs[4]:
        st.subheader("Corrective Action and PDCA Tracking")

        # 用 session_state 保存編輯(刷新頁面會重置)
        if "pdca" not in st.session_state:
            st.session_state["pdca"] = create_pdca_table()

        edited = st.data_editor(
            st.session_state["pdca"],
            num_rows="dynamic", use_container_width=True, hide_index=True,
            column_config={
                "Status": st.column_config.SelectboxColumn("Status", options=STATUS_OPTIONS),
                "SOP Updated": st.column_config.SelectboxColumn("SOP Updated", options=SOP_OPTIONS),
            },
            key="pdca_editor",
        )
        st.session_state["pdca"] = edited
        st.caption("Note: edits persist during this session only; refreshing resets the table.")

        st.markdown("##### PDCA Cycle")
        p = st.columns(4)
        p[0].info("**Plan**\n\nReview dashboard, identify CTQ below target.")
        p[1].info("**Do**\n\nAssign corrective action to responsible functional team.")
        p[2].info("**Check**\n\nEvaluate next-period satisfaction rate and CTQ trend.")
        p[3].info("**Act**\n\nIf effective, update SOP; if not, redo root cause analysis.")

        st.markdown("##### Reaction Rules")
        st.dataframe(reaction_rules(), use_container_width=True, hide_index=True)

    # =========================================================================
    # Control Plan
    # =========================================================================
    with tabs[5]:
        st.subheader("Formal Control Plan")
        st.dataframe(create_control_plan(), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
