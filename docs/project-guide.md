# Developer Survey 2026 project guide

This guide explains how to use the analysis app, reproduce the survey results and demonstrate the project with another dataset. The survey highlights why cleaning matters. The largest recorded salary was nearly one billion dollars, enough to pull the mean far above what most respondents reported.

## What the project does

The [Streamlit app](../so_survey_project/app.py) reads the columns in an uploaded file and offers operations that fit their types. The four [survey notebooks](../README.md#reproduce-the-survey-results) use rules that depend on the meaning of particular survey questions. For example, only the survey notebooks know that an ID ending in `_DUP` marks a copied response.

Pandas and NumPy handle the data. Matplotlib and Seaborn draw the charts. Scikit-learn handles label encoding and scaling, pandas creates one-hot columns, openpyxl supports Excel files and ReportLab produces the PDF.

## Input and outputs

The assignment links to a [workbook with the data, descriptions and questions](https://docs.google.com/spreadsheets/d/1QC-6LajemNdGmrfA7CM9FH0l-RlGrLJU/edit). The local [original survey](../so_survey_project/original_data.csv) has 10,080 rows and 24 columns. Findings in this guide describe that course dataset.

Use the [setup instructions](../README.md#run-the-app) to start the app. Each row should represent one observation, with column names in the first row. Pick a separator for CSV files or a sheet for XLSX files. The app uses the survey sample when no file is uploaded.

| Section | What to do | What to check |
|---|---|---|
| Dashboard | Open the data quality report. | Check dimensions, duplicates, missing cells and columns with little usable information. |
| Data Explorer | Compare the first and last rows and inspect types. | Check whether numbers are stored as text. |
| Data Cleaning | Select the operations you want, working down the page. | Review the row count, missing values and log after each change. |
| Exploratory Data Analysis | Choose original or cleaned data. Select statistics, frequencies, groups or two columns to compare. | Check the number of available answers before comparing groups. |
| Visualization | Pick a chart and its columns. | Check axis labels and download the plot as PNG. |
| Data Preprocessing | Start with a copy of the cleaned data. Choose missing-value handling, encoding and scaling. | Check the new columns and the before-and-after statistics. |
| Export & Download | Choose CSV or Excel for each dataset and enable the analysis report. | Download the text or PDF report. Select charts for the PDF separately. |

The automatic quality report and PDF export are the two bonus features. Changes apply immediately. Closing an expandable step keeps its settings. To reverse a change, clear its selection or choose **Do nothing**. Download results before changing files or ending the session.

## How to choose an operation

**Missing values.** The mean is the arithmetic average. The median is the middle value and is less sensitive to extreme values. The mode is the most common answer. A completely empty column has no observed value to use for any of these. Drop it, leave it empty or use a fixed value only if that value makes sense.

**Duplicates.** The app compares whole rows by default. Select a subset only if those fields identify a record. Two people can have the same age and job title.

**Outliers.** The interquartile range, or IQR, is the 75th percentile minus the 25th percentile. The default limits are Q1 − 1.5 × IQR and Q3 + 1.5 × IQR. The app flags values outside these limits. You decide whether to keep, remove, cap or mark them missing. An unusual observation can still be valid.

**Encoding.** Label encoding gives categories integer identifiers. These numbers do not establish an order. One-hot encoding adds a separate 0 or 1 column per category. Select one method per column. If both are selected, label encoding takes priority. Avoid one-hot encoding identifiers because they can produce thousands of columns.

**Scaling.** StandardScaler subtracts the mean and divides by the standard deviation. MinMaxScaler places values in a chosen range, usually 0 to 1. Choose the columns that need scaling. The preprocessed copy is available separately from the cleaned data.

**Charts.** Use a histogram or box plot for a numeric distribution, a bar chart for counts and a pie chart for a small set of categories. Use a line chart for ordered values, a scatter plot for two numbers and a heatmap for correlations. Scatter plots use at most 5,000 sampled rows. The controls update each chart and the PNG is a static image.

## How the notebooks prepare the survey

1. **Cleaning.** Notebook 1 removes 80 repeated response IDs, leaving 10,000 respondents. The 43 exact duplicate rows are part of the duplicate problem and should not be subtracted again. The notebook trims spaces, standardizes capitalization and treats placeholder answers as missing. It keeps annual compensation in USD and removes the local-currency field.
2. **Missing values.** Notebook 2 creates a separate copy for preprocessing. It drops annual compensation, daily AI use, sentiment and trust because each is more than half empty. It fills missing experience with the median and job satisfaction with the mode. It keeps multiple-choice fields and marks skipped responses.
3. **Encoding.** Notebook 3 assigns ordered codes to age groups, education and organization size. It groups rare categories, creates indicator columns and splits answers separated by semicolons. It removes the response ID and produces 94 numeric features. A zero across all retained options can mean a skipped question or a choice outside the retained set.
4. **Analysis.** Notebook 4 uses the original data for quality checks and the cleaned data for the survey answers. This keeps filled values out of the survey percentages and preserves the salary and AI questions. Use the number who answered each question as its denominator.

### Guide to the 22 questions

| Questions | Topic | Main fields |
|---|---|---|
| 1–5 | Size, missing values, duplicates, formatting and invalid entries | ResponseId, Age, WorkExp, YearsCode, ConvertedCompYearly |
| 6–11 | Respondents, education, work, experience and job satisfaction | Country, Education, Employment, Role, Industry, OrgSize, JobSat |
| 12–13 | Annual pay before and after cleaning, and differences across groups | ConvertedCompYearly, Country, Role, WorkExp |
| 14–15 | Languages used or wanted and common development tools | Language, database, cloud, framework and IDE answers |
| 16–19 | AI tools, usage, sentiment, trust and work tasks | AISelect, AIDaily, AISentiment, AITrust, AIWorkCurrentlyUse |
| 20–22 | Relationships, comparisons and main findings | JobSat, WorkExp, Employment, Country, Role and AI responses |

## Results and limitations

| Question | Result | Interpretation |
|---|---|---|
| How did cleaning affect annual pay? | Mean pay fell from $565,349 to $100,208. Median pay stayed at $79,610. | The notebook excludes nonpositive amounts and values over $5 million. Only 4,082 people had usable pay data. |
| Which languages were common? | JavaScript led reported use at 62.1%. Python led desired use at 44.0%. | The two questions had 4,348 and 3,428 answers respectively. Multiple selections were allowed. |
| How did people view AI? | 2,721 of 4,368 respondents were favorable. In the trust question, 2,039 of 4,276 chose the answer about being able to verify output. | The two percentages describe separate questions. They do not identify the same group of people. |
| How did experience relate to pay and satisfaction? | Spearman correlations were 0.41 for pay and 0.12 for satisfaction. | The relationship with pay was stronger. The correlations do not establish a cause. |

### Test with a new dataset

A separate seven-row bike-rental dataset tested the app without source changes. It contained two numeric columns, two text columns, one duplicate and one missing trip duration. Removing the duplicate left six rows. Median filling supplied 30 minutes for the missing duration.

The test used label encoding for the plan, one-hot encoding for the station and MinMaxScaler for numeric columns. The two station indicators stayed present when the plan encoding changed. The numeric ranges reached 0 and 1. The cleaned and preprocessed CSV exports matched their Excel equivalents. The app also produced a PNG plot, a text report and a PDF with charts.

The project review repeated the check with a new seven-row air-quality dataset containing station, particle count, temperature and shift. The test covered CSV upload, Excel sheet selection, duplicate removal, median filling, both encoders and both scalers. It verified all seven PNG downloads, reopened the PDF and compared the CSV and Excel exports. A missing shift stayed blank through label encoding.

To repeat the check with another file, record its dimensions and a known missing value first. Compare them with the dashboard, apply a cleaning step, generate a suitable chart and reopen the exported file to verify the result.

## Short live demonstration

1. Start the app with the survey sample. Show the original dimensions and the quality report. Explain why the dashboard finds 43 exact duplicates and the survey notebook removes 80 repeated IDs.
2. In Visualization, select a bar chart, group by Age and keep Count of rows. Change the grouping to Country.
3. Upload the existing `data_cleaned.csv`. Compare WorkExp and ConvertedCompYearly in Exploratory Data Analysis. Explain what the Spearman value of 0.41 means.
4. Choose a different dataset for the upload test. Use its own columns, show one cleaning change and download a report.

## Troubleshooting

| Symptom | What to do |
|---|---|
| The CSV appears as one column | Choose the delimiter used in the file. |
| Scatter or heatmap is unavailable | Check that at least two columns are numeric. Convert text carefully because invalid values become missing. |
| A cleaning choice does nothing | Look for a warning. The app prevents operations that would remove every row or column. |
| Scaling is skipped | For MinMaxScaler, set the maximum higher than the minimum. |
| A notebook cannot find its input | Open Jupyter in the app folder and run the preceding notebook first. |
