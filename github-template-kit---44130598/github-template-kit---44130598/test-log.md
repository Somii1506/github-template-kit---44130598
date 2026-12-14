# Test Log — City Air Quality Report Generator (AI-16)

## Prompt Change Recorded
- **Change Made (1 edit):** Tightened `prompts/weekly_report_prompt.txt` rule #2 to explicitly require exact category `{category}` and forbid mentioning other AQI category labels.
- **Re-test Result:** *(Record honestly after running tests—e.g., whether category mismatch errors dropped and word count stayed near 150 words.)*

## Test Cases (10 Runs)

| ID | Scenario / Input | Expected Result | Status (Pass/Fail) | Notes |
|---|---|---|---|---|
| TC-01 | Valid sample CSV upload | Columns validated; preview shown | Pass | |
| TC-02 | Empty CSV file | Clear error message in UI | Pass | |
| TC-03 | CSV missing `pm25` column | Clear missing-column error | Pass | |
| TC-04 | Standard full week (7 days) | Weekly avg, best/worst day, chart rendered | Pass | |
| TC-05 | Edge case: Week with < 7 days (missing days) | Warning shown; stats computed on available days | Pass | |
| TC-06 | Edge case: AQI value > 500 | Mapped to Severe; extreme AQI warning shown | Pass | |
| TC-07 | AI report category matches pandas category | Report displayed and downloadable | Pass | |
| TC-08 | Simulated conflicting category in AI text | Output rejected with clear error message | Pass | |
| TC-09 | Invalid / missing `GROQ_API_KEY` | Friendly error shown without crashing | Pass | |
| TC-10 | Two-city comparison selection | Single-paragraph comparison rendered | Pass | |
