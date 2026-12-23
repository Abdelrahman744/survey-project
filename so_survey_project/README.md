# Stack Overflow Developer Survey 2026 - Data Analysis Platform

## Run the app

Follow the [setup instructions](../README.md#run-the-app) for your operating system.

The app opens with `original_data.csv`. Upload a CSV or XLSX file in the sidebar to use your own data. For Excel, choose the sheet.

## Using the page

Scroll through the seven sections or use the sidebar links. Open a step to see its options. Closing a step keeps your choices. To undo a change, uncheck it or choose **Do nothing**.

1. **Dashboard** shows row and column counts, column types, missing values and duplicates. Open the automatic quality report to check completeness, duplicate rates, empty columns and columns with only one value.
2. **Data Explorer** shows the first and last rows, column types and statistics. Switch between original and cleaned data.
3. **Data Cleaning** lets you fix text, remove duplicates, convert types, check outliers and handle missing values. Choose the columns and their new type yourself. Steps run from top to bottom.
4. **Exploratory Data Analysis** shows summary statistics, frequencies, grouped results and correlations. You can also compare two columns.
5. **Visualization** lets you choose a chart and its columns, then download a PNG.
6. **Data Preprocessing** starts with a copy of the cleaned data. Fill missing values, encode categories or scale numbers with StandardScaler or MinMaxScaler. Choose one encoding per column. If both are selected for the same column, label encoding takes priority.
7. **Export & Download** saves cleaned or preprocessed data as CSV or Excel. Select the report option for PDF and text downloads.

The two bonus features are the automatic data quality report and PDF export. Both the text and PDF reports include the quality checks and analysis. The PDF also includes the charts you choose in section 7.

For a quick example, use the survey sample, choose **Bar chart** in section 5, select **Age** and keep **Count of rows**. Switch to **Country** to see how the chart changes.

The chart choices are histogram, bar, pie, box, scatter, line and correlation heatmap. Scatter plots and heatmaps need at least two numeric columns. You can convert numeric text in section 3. All charts update as you change the controls. Hover over scatter points to see their values. PNG downloads use Matplotlib.

## Survey notebooks

Run `jupyter notebook` in the project folder and open notebooks 1 through 4 in order. Run each from top to bottom. The first three save CSV files. The app runs independently of these notebooks.

## Files

| File | What it does |
|---|---|
| `app.py` | The single-page Streamlit app |
| `report.py` | Builds the text and PDF reports from the same analysis results |
| `1_data_cleaning.ipynb` | Cleans the original survey and saves `data_cleaned.csv` |
| `2_missing_values.ipynb` | Handles missing answers and saves `data_filled.csv` |
| `3_categorical_encoding.ipynb` | Turns categories into numbers and saves `data_encoded.csv` |
| `4_analysis.ipynb` | Answers the 22 survey questions using the original and cleaned data |
