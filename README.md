# Stack Overflow Developer Survey 2026

This project pairs a Streamlit app for exploring CSV and Excel files with four notebooks that answer 22 questions about the course survey. The app runs on its own. The notebooks document the decisions behind the survey results.

**One finding worth checking** is how a few implausible salaries affect the average. After cleaning, mean annual compensation fell from $565,349 to $100,208. The median stayed at $79,610. Only 4,082 of the 10,000 respondents had a usable salary.

[Project guide](docs/project-guide.md) · [Presentation with speaker notes](docs/survey-presentation.pptx) · [App controls](so_survey_project/README.md)

## Run the app

Start in the repository root. Use Python 3.11 and a virtual environment so the project has its own packages.

### Windows PowerShell

```powershell
cd so_survey_project
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```sh
cd so_survey_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed by Streamlit. The app loads the original survey by default. Use the sidebar to upload a CSV or XLSX file and jump between the seven sections. Press Ctrl+C in the terminal to stop the app.

## Try a different dataset

Upload a CSV or XLSX file with different column names. Check the dimensions in the dashboard, choose columns for a chart and export a cleaned copy. The [project guide](docs/project-guide.md#test-with-a-new-dataset) describes a test using a separate dataset.

## Reproduce the survey results

In a second terminal, open `so_survey_project`. On Windows run `.\.venv\Scripts\python.exe -m jupyter notebook`. On macOS or Linux activate the environment and run `python -m jupyter notebook`. Run notebooks 1 to 4 from top to bottom. The first three replace the corresponding output CSVs, so keep your own exports in a different folder.

| Notebook | What it produces |
|---|---|
| [1. Cleaning](so_survey_project/1_data_cleaning.ipynb) | 10,000 responses and 23 columns in `data_cleaned.csv` |
| [2. Missing values](so_survey_project/2_missing_values.ipynb) | A separate 19-column copy in `data_filled.csv` |
| [3. Encoding](so_survey_project/3_categorical_encoding.ipynb) | 94 numeric features in `data_encoded.csv` |
| [4. Analysis](so_survey_project/4_analysis.ipynb) | Tables, charts and answers based on the original and cleaned files |

The [project guide](docs/project-guide.md) explains the dataset, methods, limitations, and expected results. The [source code](so_survey_project/app.py) and [dependencies](so_survey_project/requirements.txt) are in the app folder.
