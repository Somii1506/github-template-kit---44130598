import os
from pathlib import Path
import re
from typing import Dict, Optional, Tuple

from dotenv import load_dotenv
from groq import Groq
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

load_dotenv()

REQUIRED_COLUMNS = ["date", "city", "pm25", "pm10", "no2", "aqi"]
ALL_CATEGORIES = [
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
]
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
SAMPLE_CSV_PATH = Path("data/air_quality.csv")
PROMPTS_DIR = Path("prompts")


def get_groq_api_key() -> Optional[str]:
    """Read GROQ_API_KEY from Streamlit secrets first, then environment."""
    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    env_key = os.getenv("GROQ_API_KEY")
    return env_key.strip() if env_key else None


def load_prompt_template(filename: str, fallback: str) -> str:
    """Load prompt text from prompts/ directory with a safe fallback."""
    path = PROMPTS_DIR / filename
    if path.exists():
        return path.read_text(encoding="utf-8")
    return fallback


def map_aqi_category(aqi_val: float) -> str:
    """Map numeric AQI to official category using pandas/Python rules."""
    if pd.isna(aqi_val):
        return "Unknown"
    val = float(aqi_val)
    if val <= 50:
        return "Good"
    if val <= 100:
        return "Satisfactory"
    if val <= 200:
        return "Moderate"
    if val <= 300:
        return "Poor"
    if val <= 400:
        return "Very Poor"
    return "Severe"


def validate_and_prepare_df(df: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Validate required columns, data types, and add week/category fields."""
    if df is None or df.empty:
        return None, "Uploaded CSV file is empty. Please provide a non-empty CSV."

    normalized_cols = {c.strip().lower(): c for c in df.columns}
    missing = [col for col in REQUIRED_COLUMNS if col not in normalized_cols]
    if missing:
        return (
            None,
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}.",
        )

    cleaned = df.rename(columns={normalized_cols[c]: c for c in REQUIRED_COLUMNS}).copy()
    cleaned["city"] = cleaned["city"].astype(str).str.strip()
    cleaned = cleaned[cleaned["city"] != ""].copy()

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    for num_col in ["pm25", "pm10", "no2", "aqi"]:
        cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")

    cleaned = cleaned.dropna(subset=["date", "city", "aqi"]).copy()
    if cleaned.empty:
        return None, "No valid rows remaining after parsing dates, city names, and AQI values."

    cleaned["aqi_category"] = cleaned["aqi"].apply(map_aqi_category)
    iso_cal = cleaned["date"].dt.isocalendar()
    cleaned["week_key"] = (
        iso_cal["year"].astype(str) + "-W" + iso_cal["week"].astype(str).str.zfill(2)
    )
    cleaned["date_str"] = cleaned["date"].dt.strftime("%Y-%m-%d")
    return cleaned.sort_values("date").reset_index(drop=True), None


def compute_weekly_summary(week_df: pd.DataFrame, city: str, week_key: str) -> Dict:
    """Compute weekly averages, best day, and worst day using pandas."""
    avg_aqi = round(float(week_df["aqi"].mean()), 1)
    avg_pm25 = round(float(week_df["pm25"].mean()), 1) if week_df["pm25"].notna().any() else None
    avg_pm10 = round(float(week_df["pm10"].mean()), 1) if week_df["pm10"].notna().any() else None
    avg_no2 = round(float(week_df["no2"].mean()), 1) if week_df["no2"].notna().any() else None

    best_row = week_df.loc[week_df["aqi"].idxmin()]
    worst_row = week_df.loc[week_df["aqi"].idxmax()]

    has_above_500 = bool((week_df["aqi"] > 500).any())
    max_aqi_val = float(week_df["aqi"].max())
    category = map_aqi_category(avg_aqi)

    return {
        "city": city,
        "week_label": week_key,
        "start_date": week_df["date"].min().strftime("%Y-%m-%d"),
        "end_date": week_df["date"].max().strftime("%Y-%m-%d"),
        "days_count": int(len(week_df)),
        "avg_aqi": avg_aqi,
        "avg_pm25": avg_pm25 if avg_pm25 is not None else "N/A",
        "avg_pm10": avg_pm10 if avg_pm10 is not None else "N/A",
        "avg_no2": avg_no2 if avg_no2 is not None else "N/A",
        "best_date": best_row["date"].strftime("%Y-%m-%d"),
        "best_aqi": round(float(best_row["aqi"]), 1),
        "worst_date": worst_row["date"].strftime("%Y-%m-%d"),
        "worst_aqi": round(float(worst_row["aqi"]), 1),
        "max_aqi": round(max_aqi_val, 1),
        "has_above_500": has_above_500,
        "category": category,
    }


def contains_forbidden_category(text: str, expected_category: str) -> Optional[str]:
    """Return a conflicting weekly or official AQI category label, if present."""
    category_pattern = "|".join(
        re.escape(category) for category in sorted(ALL_CATEGORIES, key=len, reverse=True)
    )
    category_label_pattern = (
        r"\b(?:official|weekly(?:\s+average)?|overall)\s+"
        r"(?:AQI\s+)?category\s*"
        r"(?:(?:is|was|remains)\s+|[:=]\s*)?"
        rf"['\"“]?({category_pattern})\b"
    )
    category_for_week_pattern = (
        r"\b(?:AQI\s+)?category\s+for\s+(?:the\s+)?(?:week|weekly\s+average)\s*"
        r"(?:(?:is|was)\s+|[:=]\s*)?"
        rf"['\"“]?({category_pattern})\b"
    )

    for pattern in (category_label_pattern, category_for_week_pattern):
        for match in re.finditer(pattern, text, re.IGNORECASE):
            category = next(
                category
                for category in ALL_CATEGORIES
                if category.casefold() == match.group(1).casefold()
            )
            if category.casefold() != expected_category.casefold():
                return category
    return None


def report_category_error(text: str, expected_category: str) -> Optional[str]:
    """Return a reason when a generated report omits or conflicts with its expected category."""
    conflicting_category = contains_forbidden_category(text, expected_category)
    if conflicting_category:
        return f"conflicting label: {conflicting_category}"
    if expected_category.lower() not in text.lower():
        return "expected category is missing"
    return None


def call_groq(prompt: str, api_key: str, model: str) -> Tuple[Optional[str], Optional[str]]:
    """Invoke Groq Chat Completions API safely."""
    try:
        client = Groq(api_key=api_key)
        completion_options = {"max_tokens": 900}
        if model.startswith("openai/gpt-oss-"):
            completion_options = {
                "max_completion_tokens": 1200,
                "reasoning_effort": "low",
                "reasoning_format": "hidden",
            }

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a careful public air quality communicator. Follow all constraints strictly.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            **completion_options,
        )
        choice = response.choices[0]
        content = choice.message.content
        if not content or not content.strip():
            finish_reason = choice.finish_reason or "unknown"
            return None, f"Groq API returned no text (finish reason: {finish_reason})."
        return content.strip(), None
    except Exception as exc:
        return None, f"Groq API error: {exc}"


def build_trend_chart(week_df: pd.DataFrame, city: str, week_key: str) -> go.Figure:
    """Create AQI trend line chart with official category horizontal bands."""
    max_y = max(150, float(week_df["aqi"].max()) + 30)

    bands = [
        (0, 50, "rgba(46, 204, 113, 0.16)", "Good (0-50)"),
        (51, 100, "rgba(163, 230, 53, 0.16)", "Satisfactory (51-100)"),
        (101, 200, "rgba(250, 204, 21, 0.18)", "Moderate (101-200)"),
        (201, 300, "rgba(249, 115, 22, 0.18)", "Poor (201-300)"),
        (301, 400, "rgba(239, 68, 68, 0.18)", "Very Poor (301-400)"),
        (401, max_y, "rgba(127, 29, 29, 0.20)", "Severe (401+)"),
    ]

    fig = go.Figure()
    for y0, y1, color, label in bands:
        fig.add_hrect(
            y0=y0,
            y1=y1,
            fillcolor=color,
            line_width=0,
            annotation_text=label,
            annotation_position="top left",
            annotation_font_size=10,
        )

    fig.add_trace(
        go.Scatter(
            x=week_df["date"],
            y=week_df["aqi"],
            mode="lines+markers",
            name="Daily AQI",
            line=dict(color="#00e5ff", width=4),
            marker=dict(size=10, color="#ffffff", line=dict(color="#0f172a", width=2)),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>AQI: %{y}<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"{city} — Daily AQI Trend ({week_key})",
        xaxis_title="Date",
        yaxis_title="AQI",
        yaxis=dict(range=[0, max_y]),
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="City Air Quality Report Generator", layout="wide")
    st.title("City Air Quality Report Generator")
    st.caption("Weekly public AQI reporting powered by Pandas statistics and Groq API.")

    uploaded_file = st.file_uploader("Upload air_quality.csv", type=["csv"])
    data_source_label = "Uploaded CSV"

    raw_df: Optional[pd.DataFrame] = None
    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            st.stop()
    elif SAMPLE_CSV_PATH.exists():
        try:
            raw_df = pd.read_csv(SAMPLE_CSV_PATH)
            data_source_label = f"Sample Dataset ({SAMPLE_CSV_PATH})"
            st.info(f"Using `{SAMPLE_CSV_PATH}`. Upload a CSV file above to analyze another dataset.")
        except Exception as exc:
            st.error(f"Failed to load sample CSV: {exc}")
            st.stop()
    else:
        st.warning("Please upload a CSV file or place `air_quality.csv` inside `data/`.")
        st.stop()

    df, err = validate_and_prepare_df(raw_df)
    if err or df is None:
        st.error(err or "Invalid dataset.")
        st.stop()

    st.subheader("1. Dataset Preview")
    st.dataframe(df[["date_str", "city", "pm25", "pm10", "no2", "aqi", "aqi_category"]], use_container_width=True)

    st.subheader("2. Select City, Week & Comparison City")
    cities = sorted(df["city"].unique().tolist())
    col1, col2, col3 = st.columns(3)

    with col1:
        selected_city = st.selectbox("Primary City", cities)

    city_df = df[df["city"] == selected_city].copy()
    weeks = sorted(city_df["week_key"].unique().tolist())
    if not weeks:
        st.error(f"No weekly records available for {selected_city}.")
        st.stop()

    with col2:
        selected_week = st.selectbox("Week", weeks, index=len(weeks) - 1)

    other_cities = [c for c in cities if c != selected_city]
    with col3:
        compare_city = st.selectbox("Compare With City", other_cities if other_cities else cities)

    week_df = city_df[city_df["week_key"] == selected_week].sort_values("date").copy()
    if week_df.empty:
        st.warning(f"No data found for {selected_city} in {selected_week}.")
        st.stop()

    summary = compute_weekly_summary(week_df, selected_city, selected_week)

    if summary["days_count"] < 7:
        st.warning(
            f"Incomplete week detected: only {summary['days_count']} day(s) recorded for "
            f"{selected_city} in {selected_week} ({summary['start_date']} to {summary['end_date']})."
        )
    if summary["has_above_500"]:
        st.warning(
            f"Extreme AQI alert: one or more readings in {selected_week} exceeded 500 "
            f"(peak AQI: {summary['max_aqi']})."
        )

    st.subheader("3. Weekly Pandas Summary & AQI Trend")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Weekly Avg AQI", summary["avg_aqi"], help=f"Category: {summary['category']}")
    m2.metric("Official Category", summary["category"])
    m3.metric("Best Day (Lowest AQI)", f"{summary['best_date']} ({summary['best_aqi']})")
    m4.metric("Worst Day (Highest AQI)", f"{summary['worst_date']} ({summary['worst_aqi']})")

    st.plotly_chart(build_trend_chart(week_df, selected_city, selected_week), use_container_width=True)

    api_key = get_groq_api_key()
    if not api_key:
        st.error("GROQ_API_KEY not found. Set it in `.env`, environment variables, or Streamlit `secrets.toml`.")
        st.stop()

    if st.button("Generate AI Public Report", type="primary"):
        report_tpl = load_prompt_template(
            "weekly_report_prompt.txt",
            "Write a ~150-word weekly public report for {city} in {week_label}. "
            "State the weekly-average AQI category as {category}; describe daily readings by AQI value only.",
        )
        precautions_tpl = load_prompt_template(
            "precautions_prompt.txt",
            "Give 3 general health-safe precautions for AQI category {category}.",
        )
        compare_tpl = load_prompt_template(
            "city_comparison_prompt.txt",
            "Compare {city_a_summary} and {city_b_summary} in one paragraph.",
        )

        report_prompt = report_tpl.format(**summary, data_source=data_source_label)
        precautions_prompt = precautions_tpl.format(**summary)

        comp_city_df = df[df["city"] == compare_city].copy()
        comp_week_df = comp_city_df[comp_city_df["week_key"] == selected_week]
        comp_week_label = selected_week
        if comp_week_df.empty and not comp_city_df.empty:
            comp_week_label = sorted(comp_city_df["week_key"].unique().tolist())[-1]
            comp_week_df = comp_city_df[comp_city_df["week_key"] == comp_week_label]

        if comp_week_df.empty:
            comparison_text = f"No records available for {compare_city} to compare."
            comp_err = None
        else:
            comp_summary = compute_weekly_summary(comp_week_df, compare_city, comp_week_label)
            city_a_str = (
                f"{summary['city']} ({summary['week_label']}, {summary['start_date']} to {summary['end_date']}): "
                f"Avg AQI {summary['avg_aqi']}, Category {summary['category']}, "
                f"Best {summary['best_date']} ({summary['best_aqi']}), Worst {summary['worst_date']} ({summary['worst_aqi']})."
            )
            city_b_str = (
                f"{comp_summary['city']} ({comp_summary['week_label']}, {comp_summary['start_date']} to {comp_summary['end_date']}): "
                f"Avg AQI {comp_summary['avg_aqi']}, Category {comp_summary['category']}, "
                f"Best {comp_summary['best_date']} ({comp_summary['best_aqi']}), Worst {comp_summary['worst_date']} ({comp_summary['worst_aqi']})."
            )
            comparison_text, comp_err = call_groq(
                compare_tpl.format(city_a_summary=city_a_str, city_b_summary=city_b_str),
                api_key=api_key,
                model=DEFAULT_MODEL,
            )

        with st.spinner("Generating report via Groq API..."):
            report_text, rep_err = call_groq(report_prompt, api_key=api_key, model=DEFAULT_MODEL)
            if not rep_err:
                report_issue = report_category_error(report_text or "", summary["category"])
                if report_issue:
                    retry_prompt = (
                        f"{report_prompt}\n\n"
                        f"Regenerate the report. The previous draft had this category issue: "
                        f"{report_issue}. State the exact official AQI category "
                        f"'{summary['category']}' and do not mention any other AQI category."
                    )
                    report_text, rep_err = call_groq(
                        retry_prompt,
                        api_key=api_key,
                        model=DEFAULT_MODEL,
                    )
            precautions_text, pre_err = call_groq(precautions_prompt, api_key=api_key, model=DEFAULT_MODEL)

        if rep_err:
            st.error(rep_err)
            return
        if pre_err:
            st.error(pre_err)
            return
        if comp_err:
            st.error(comp_err)
            return

        report_issue = report_category_error(report_text or "", summary["category"])
        if report_issue:
            st.error(
                f"AI output rejected: expected AQI category '{summary['category']}', "
                f"but found mismatch/omission ({report_issue}) after an automatic retry."
            )
            return

        st.subheader("4. Weekly Public Report")
        st.write(report_text)

        st.subheader("5. General Health-Safe Precautions")
        st.write(precautions_text)

        st.subheader("6. Two-City Comparison")
        st.write(comparison_text)

        dataset_min = df["date"].min().strftime("%Y-%m-%d")
        dataset_max = df["date"].max().strftime("%Y-%m-%d")
        full_download_text = (
            f"CITY AIR QUALITY WEEKLY REPORT\n"
            f"City: {summary['city']} | Week: {summary['week_label']} ({summary['start_date']} to {summary['end_date']})\n"
            f"Official AQI Category: {summary['category']} | Average AQI: {summary['avg_aqi']}\n"
            f"Data Source: {data_source_label} | Full Dataset Date Range: {dataset_min} to {dataset_max}\n\n"
            f"--- WEEKLY PUBLIC REPORT ---\n{report_text}\n\n"
            f"--- GENERAL PRECAUTIONS ---\n{precautions_text}\n\n"
            f"--- CITY COMPARISON ({selected_city} vs {compare_city}) ---\n{comparison_text}\n"
        )

        st.download_button(
            label="Download Report as Text File (.txt)",
            data=full_download_text,
            file_name=f"{selected_city.lower().replace(' ', '_')}_{selected_week}_aqi_report.txt",
            mime="text/plain",
        )


if __name__ == "__main__":
    main()
