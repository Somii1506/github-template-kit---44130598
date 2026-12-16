# City Air Quality Report Generator (AI-16)

## Problem and Dataset Source
Turns daily air quality readings (`date`, `city`, `pm25`, `pm10`, `no2`, `aqi`) into a ~150-word weekly public report, 3 general precautions, a two-city comparison paragraph, and an AQI trend chart with category color bands.
- **Dataset:** Place your `air_quality.csv` inside `data/air_quality.csv` *(document exact source and date range here)*.

## AI Workflow and Prompts
- Pandas validates the CSV, filters by city and week, computes averages, best/worst days, and maps AQI categories.
- Prompts live in `prompts/weekly_report_prompt.txt`, `prompts/precautions_prompt.txt`, and `prompts/city_comparison_prompt.txt`.
- Only summary statistics for the selected city/week are passed to Groq—never the full CSV.
- Reports with a missing or conflicting weekly/official AQI category label are automatically regenerated once, then rejected if still invalid.

## Model Name Used
- Default: `openai/gpt-oss-20b` via Groq API (`GROQ_API_KEY` loaded from `st.secrets` or environment).

## Test Results (Pass / Fail)
See `test-log.md` for all 10 test cases, including missing-day weeks and AQI > 500.

## Improvement and Re-test
*(Summarize your single prompt change from `test-log.md` and honest re-test findings.)*

## Responsible AI Checks
- Precautions provide general public health-safe guidance only, not medical treatment.
- Data source and date range are included in downloaded reports.
- No real personal or confidential data or API keys are committed to the repository.

## Live App Link
- Streamlit Community Cloud: *(Add your deployed app URL here)*
