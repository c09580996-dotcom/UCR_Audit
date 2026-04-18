# UCR Audit Streamlit App

A GitHub-ready Streamlit app for offense classification auditing. It keeps the same general layout and controls as the sample Streamlit UI you shared:

- sidebar data management
- data cleaning
- security options
- Explore / Visualize / Analysis / Reports / Testing / Help tabs
- added Q&A tab

## Features

- Upload CSV or XLSX files
- Support for either:
  - a flat file with incident, UCR, offense, and narrative columns
  - a two-sheet workbook with `Offense` and `Narrative` sheets
- Run a UCR audit model with:
  - TF-IDF
  - LDA topics
  - Logistic Regression
  - Random Forest
  - ensemble prediction
- Flag high-confidence UCR category mismatches
- Download Excel and text reports
- Ask basic Q&A questions about results inside the app

## Expected columns

Best supported column names are:

- `IncidentID` or `IncidentNumber`
- `UCRCode` or `UCRsummary`
- `OffenseDesc` or `UCR description`
- `Narrative` or `narratives`

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. In Streamlit Community Cloud, create a new app.
3. Point it to `app.py`.
4. Deploy.

## Notes

- NLTK resources are downloaded automatically on first run.
- The built-in Q&A is rule-based, so it works without API keys.
- If your dataset is small, lower the minimum class threshold in the sidebar.
