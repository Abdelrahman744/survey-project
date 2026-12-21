from io import BytesIO
from pathlib import Path
from textwrap import fill
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

SAMPLE = Path(__file__).with_name("original_data.csv")
NUMERIC_OPTIONS = ["Do nothing", "Fill with mean", "Fill with median", "Fill with mode", "Fill with 0", "Drop the rows"]
TEXT_OPTIONS = ["Do nothing", "Fill with mode", "Fill with 'Unknown'", "Drop the rows"]


def load_dataset(upload):
    if upload is None:
        if not SAMPLE.exists():
            st.warning("Please upload a CSV or Excel file to start.")
            st.stop()
        st.sidebar.info("Using the survey sample.")
        return pd.read_csv(SAMPLE, low_memory=False), SAMPLE.name

    if upload.name.lower().endswith(".xlsx"):
        with pd.ExcelFile(upload) as workbook:
            sheet = st.sidebar.selectbox("Select the sheet", workbook.sheet_names)
            return workbook.parse(sheet), upload.name

    separator = st.sidebar.selectbox("CSV separator", [",", ";", "\t", "|"])
    try:
        frame = pd.read_csv(upload, sep=separator, low_memory=False)
    except UnicodeDecodeError:
        upload.seek(0)
        frame = pd.read_csv(upload, sep=separator, low_memory=False, encoding="latin-1")
    return frame, upload.name


def column_groups(frame):
    numeric = list(frame.select_dtypes("number").columns)
    other = [col for col in frame if col not in numeric]
    return numeric, other


def handle_missing(frame, columns, method, log):
    if method == "Do nothing" or not columns:
        return frame

    if method == "Drop the rows":
        result = frame.dropna(subset=columns)
        if result.empty:
            st.warning("Dropping these rows would remove all the data. No rows were dropped.")
            return frame
        log.append("Dropped rows with missing values in " + ", ".join(columns))
        return result.reset_index(drop=True)

    filled = []
    for col in columns:
        values = frame[col]
        if not values.isna().any():
            continue
        if method == "Fill with 0":
            frame[col] = values.fillna(0)
        elif method == "Fill with 'Unknown'":
            frame[col] = values.astype(object).fillna("Unknown")
        elif values.isna().all():
            st.warning(f"{col} is empty. Choose a fixed value or drop the column.")
            continue
        elif method == "Fill with mean":
            frame[col] = values.fillna(values.mean())
        elif method == "Fill with median":
            frame[col] = values.fillna(values.median())
        elif method == "Fill with mode":
            frame[col] = values.fillna(values.mode().iloc[0])
        filled.append(col)
    if filled:
        log.append(method + " in " + ", ".join(filled))
    return frame


def show_result(name, frame, changes):
    rows, columns = frame.shape
    missing = frame.isna().sum().sum()
    st.write(f"**{name}** · {rows:,} rows · {columns} columns · {missing:,} missing cells")
    if changes:
        for step in changes:
            st.write("•", step)
        st.dataframe(frame.head())


def draw_bars(values):
    labels = [fill(str(name), 32) for name in values.index]
    plt.barh(range(len(values)), values.values)
    plt.yticks(range(len(values)), labels)
    plt.gca().invert_yaxis()


def summary_statistics(frame, columns):
    rows = []
    for col in columns:
        x = frame[col].dropna()
        mode = x.mode().iloc[0] if not x.empty else np.nan
        rows.append([col, len(x), x.mean(), x.median(), mode, x.std(), x.min(), x.max()])
    return pd.DataFrame(rows, columns=["column", "count", "mean", "median", "mode", "std", "min", "max"])


def strongest_pairs(corr):
    # Skip the diagonal and mirrored pairs.
    rows = []
    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            value = corr.iloc[i, j]
            if pd.notna(value):
                rows.append([corr.columns[i], corr.columns[j], value])
    pairs = pd.DataFrame(rows, columns=["column 1", "column 2", "correlation"])
    pairs["strength"] = pairs["correlation"].abs()
    return pairs.sort_values("strength", ascending=False).head(10).drop(columns="strength")


st.set_page_config(page_title="Data Analysis", layout="wide")
st.title("Data Analysis")
st.caption("Upload a file in the sidebar or try the survey sample. Scroll down or use the section links.")

st.sidebar.header("Upload")
uploaded_file = st.sidebar.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
try:
    original, file_name = load_dataset(uploaded_file)
except Exception as error:
    st.error(f"The file could not be read: {error}")
    st.stop()

original.columns = original.columns.astype(str)
if original.empty:
    st.error("The file is empty.")
    st.stop()

st.sidebar.write("File:", file_name)
st.sidebar.write("Rows:", original.shape[0], "| Columns:", original.shape[1])

st.sidebar.header("Jump to a section")
st.sidebar.markdown("""
[1. Dashboard](#dashboard)

[2. Data Explorer](#explorer)

[3. Data Cleaning](#cleaning)

[4. Exploratory Data Analysis](#analysis)

[5. Visualization](#charts)

[6. Data Preprocessing](#preprocessing)

[7. Export & Download](#export)
""")

st.header("1. Dashboard", anchor="dashboard")
st.caption("Overview of the original file")
original_numeric, original_other = column_groups(original)
total_cells = original.size
missing_cells = int(original.isna().sum().sum())
duplicates = int(original.duplicated().sum())

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Rows", original.shape[0])
c2.metric("Columns", original.shape[1])
c3.metric("Numeric columns", len(original_numeric))
c4.metric("Categorical columns", len(original_other))
c5.metric("Missing cells", missing_cells, f"{missing_cells / total_cells:.1%}", delta_color="off")
c6.metric("Duplicate rows", duplicates)
with st.expander("Data quality report"):
    completeness = 100 * (1 - missing_cells / total_cells)
    uniqueness = 100 * (1 - duplicates / len(original))
    half_missing = [col for col in original if original[col].isna().mean() > 0.5]
    constant = [col for col in original if original[col].nunique() == 1]
    empty = [col for col in original if original[col].isna().all()]

    quality_table = pd.DataFrame([
        ["Cells with a value", f"{completeness:.1f}%"],
        ["Rows left after removing duplicates", f"{uniqueness:.1f}%"],
        ["Columns with more than 50% missing", ", ".join(half_missing) or "None"],
        ["Columns with one distinct value", ", ".join(constant) or "None"],
        ["Empty columns", ", ".join(empty) or "None"],
    ], columns=["Check", "Result"])
    st.write(quality_table)


# Fill the explorer after cleaning.
st.divider()
st.header("2. Data Explorer", anchor="explorer")
explorer = st.container()

st.divider()
st.header("3. Data Cleaning", anchor="cleaning")
st.caption("Open a step to change it. Changes apply in order and leave the original file untouched.")
data = original.copy()
cleaning_log = []
outlier_table = pd.DataFrame()

with st.expander("Check missing values"):
    missing = pd.DataFrame({"missing": data.isna().sum(), "percent": (data.isna().mean() * 100).round(1)})
    missing = missing[missing["missing"] > 0].sort_values("percent", ascending=False)
    st.write("Missing cells:", int(data.isna().sum().sum()), "| columns with missing values:", len(missing))
    if not missing.empty:
        st.write(missing)

with st.expander("Clean text and spelling"):
    text_cols = list(data.select_dtypes(exclude=["number", "bool", "datetime", "category"]).columns)

    if st.checkbox("Remove extra spaces from text columns"):
        for col in text_cols:
            data[col] = data[col].dropna().astype(str).str.strip()
        cleaning_log.append("Removed extra spaces from text columns")

    if st.checkbox("Replace fake missing values (unknown, n/a, ...) with NaN"):
        fake_text = st.text_input(
            "Values that mean 'no answer' (separated by commas)",
            "unknown, n/a, not specified, missing",
        )
        fake_values = [x.strip().lower() for x in fake_text.split(",")]
        replaced = 0
        for col in text_cols:
            is_fake = data[col].astype(str).str.strip().str.lower().isin(fake_values)
            replaced += is_fake.sum()
            data.loc[is_fake, col] = np.nan
        st.write("Values replaced with NaN:", int(replaced))
        cleaning_log.append(f"Replaced {replaced} placeholders with NaN")

    case_cols = []
    for col in text_cols:
        values = data[col].dropna().astype(str)
        if values.nunique() != values.str.lower().nunique():
            case_cols.append(col)
    if case_cols:
        st.write("Mixed capitalization", case_cols)
    if st.checkbox("Make the spelling consistent (the most common spelling is used)"):
        for col in case_cols:
            values = data[col].dropna().astype(str)
            # The most common spelling comes first.
            preferred = {}
            for word in values.value_counts().index:
                if word.lower() not in preferred:
                    preferred[word.lower()] = word
            data[col] = values.str.lower().map(preferred)
        cleaning_log.append(f"Standardized capitalization in {len(case_cols)} columns")

with st.expander("Find and remove duplicate rows"):
    compare_cols = st.multiselect("Columns used to find duplicates (empty = all columns)", list(data.columns))
    subset = compare_cols or None
    duplicates = int(data.duplicated(subset=subset).sum())
    st.write("Duplicate rows found:", duplicates)
    if st.checkbox("Remove duplicate rows"):
        data = data.drop_duplicates(subset=subset, ignore_index=True)
        st.write("Rows removed:", duplicates)
        cleaning_log.append(f"Removed {duplicates} duplicate rows")

with st.expander("Change column types"):
    st.caption("Choose columns and their new type. Invalid numbers or dates become missing values.")
    convert_cols = st.multiselect("Columns to convert", list(data.columns))
    convert_to = st.selectbox("Convert to", ["Number", "Text", "Date", "Category"])
    if convert_cols and st.checkbox("Convert the selected columns"):
        for col in convert_cols:
            if convert_to == "Number":
                data[col] = pd.to_numeric(data[col], errors="coerce")
            elif convert_to == "Text":
                data[col] = data[col].dropna().astype(str)
            elif convert_to == "Date":
                data[col] = pd.to_datetime(data[col], errors="coerce")
            else:
                data[col] = data[col].astype("category")
        cleaning_log.append("Converted " + ", ".join(convert_cols) + " to " + convert_to)

with st.expander("Find outliers using IQR"):
    num_cols = list(data.select_dtypes("number").columns)
    if not num_cols:
        st.info("There are no numeric columns.")
    else:
        outlier_cols = st.multiselect("Numeric columns to check for outliers", num_cols, default=num_cols)
        k = st.number_input("IQR multiplier (1.5 is the usual value)", 0.5, 5.0, 1.5, 0.1)
        rows = []
        outlier_action = st.selectbox("What to do with the outliers", [
            "Do nothing", "Remove the rows with outliers",
            "Replace the outliers with NaN", "Cap the outliers (clip to the limits)",
        ])

        # Check every column before dropping any rows.
        remove_rows = pd.Series(False, index=data.index)
        for col in outlier_cols:
            q1, q3 = data[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            low = q1 - k * iqr
            high = q3 + k * iqr
            is_outlier = (data[col] < low) | (data[col] > high)
            count = int(is_outlier.sum())
            rows.append([col, q1, q3, iqr, low, high, count, round(count / len(data) * 100, 2)])

            if outlier_action.startswith("Remove"):
                remove_rows = remove_rows | is_outlier.fillna(False)
            elif outlier_action.startswith("Replace"):
                data.loc[is_outlier, col] = np.nan
            elif outlier_action.startswith("Cap"):
                data[col] = data[col].clip(low, high)

        outlier_table = pd.DataFrame(rows, columns=[
            "column", "Q1", "Q3", "IQR", "lower limit", "upper limit", "outliers", "outliers %",
        ])
        st.write(outlier_table)

        if remove_rows.all():
            st.warning("Every row contains an outlier. No rows were removed.")
        elif outlier_cols and outlier_action != "Do nothing":
            if remove_rows.any():
                data = data[~remove_rows].reset_index(drop=True)
            cleaning_log.append(f"{outlier_action} (IQR x {k})")

        if st.checkbox("Set values outside a range to NaN (impossible values)"):
            range_col = st.selectbox("Column to check", num_cols)
            if data[range_col].notna().any():
                min_allowed = st.number_input("Minimum allowed value", value=float(data[range_col].min()))
                max_allowed = st.number_input("Maximum allowed value", value=float(data[range_col].max()))
                outside = (data[range_col] < min_allowed) | (data[range_col] > max_allowed)
                if min_allowed > max_allowed:
                    st.warning("The minimum cannot exceed the maximum.")
                else:
                    data.loc[outside, range_col] = np.nan
                    st.write("Values set to NaN:", int(outside.sum()))
                    cleaning_log.append(f"Set {range_col} outside {min_allowed} to {max_allowed} to NaN")

with st.expander("Handle missing values"):
    max_missing = st.slider("Drop columns missing more than this percentage (100 keeps all)", 0, 100, 100)
    too_many = [c for c in data.columns if data[c].isna().mean() * 100 > max_missing]
    if len(too_many) == len(data.columns):
        st.warning("This would remove every column. Increase the percentage. All columns were kept.")
    elif too_many:
        data = data.drop(columns=too_many)
        st.write("Columns dropped:", too_many)
        cleaning_log.append("Dropped columns: " + ", ".join(too_many))

    num_cols, text_cols = column_groups(data)
    num_missing = [c for c in num_cols if data[c].isna().any()]
    text_missing = [c for c in text_cols if data[c].isna().any()]

    numeric_strategy = st.selectbox("Numeric columns", NUMERIC_OPTIONS)
    selected_numeric = st.multiselect("Apply to these numeric columns", num_missing, default=num_missing)
    data = handle_missing(data, selected_numeric, numeric_strategy, cleaning_log)

    text_strategy = st.selectbox("Text columns", TEXT_OPTIONS)
    selected_text = st.multiselect("Apply to these text columns", text_missing, default=text_missing)
    data = handle_missing(data, selected_text, text_strategy, cleaning_log)

show_result("Cleaned data", data, cleaning_log)

with explorer:
    stage = st.radio("Which data?", ["Original data", "Cleaned data"], horizontal=True, key="stage_explorer")
    view = original if stage == "Original data" else data
    num_cols, cat_cols = column_groups(view)
    n = st.slider("Rows to preview", 1, 50, 5)
    st.write("First rows")
    st.dataframe(view.head(n))
    with st.expander("Last rows"):
        st.dataframe(view.tail(n))
    with st.expander("Column names and types"):
        info = pd.DataFrame({"column": view.columns, "data type": view.dtypes.astype(str).values,
                             "non-null": view.notna().sum().values, "missing": view.isna().sum().values,
                             "unique values": view.nunique().values})
        st.dataframe(info, hide_index=True)
        st.write("Numeric columns", num_cols)
        st.write("Categorical and other columns", cat_cols)
    with st.expander("Descriptive statistics"):
        if num_cols:
            st.dataframe(view[num_cols].describe())
        if cat_cols:
            st.dataframe(view[cat_cols].describe())

st.divider()
st.header("4. Exploratory Data Analysis", anchor="analysis")
stage = st.radio("Data for analysis", ["Cleaned data", "Original data"], horizontal=True, key="stage_eda")
view = data if stage == "Cleaned data" else original
num_cols, cat_cols = column_groups(view)

with st.expander("Summary statistics"):
    if not num_cols:
        st.info("There are no numeric columns.")
    else:
        stat_cols = st.multiselect("Numeric columns for the statistics", num_cols, default=num_cols[:10])
        st.write(summary_statistics(view, stat_cols).round(3))

with st.expander("Frequency distribution"):
    freq_col = st.selectbox("Column for the frequency table", list(view.columns))
    top_n = st.slider("Show the top (most frequent values)", 5, 50, 10)
    if freq_col in num_cols and view[freq_col].nunique() > 20:
        bins = st.slider("Number of intervals", 3, 30, 10)
        counts = pd.cut(view[freq_col], bins=bins).value_counts().sort_index()
    else:
        counts = view[freq_col].value_counts(dropna=False).head(top_n)
    counts.index = [str(i) for i in counts.index]
    st.write(pd.DataFrame({"count": counts, "percent": (counts / len(view) * 100).round(2)}))
    if st.checkbox("Show a bar chart of the frequencies"):
        plt.figure(figsize=(9, max(4, len(counts) * 0.6)))
        draw_bars(counts)
        plt.title(freq_col)
        plt.tight_layout()
        st.pyplot(plt.gcf())
        plt.close()

with st.expander("Group by and summarize"):
    group_cols = st.multiselect("Group by", list(view.columns), default=cat_cols[:1])
    value_options = [c for c in num_cols if c not in group_cols]
    value_cols = st.multiselect("Numeric columns to summarize", value_options, default=value_options[:1])
    options = ["mean", "median", "sum", "min", "max", "count", "std"]
    aggs = st.multiselect("Aggregations", options, default=["mean", "count"])
    if group_cols and value_cols and aggs:
        grouped = view.groupby(group_cols)[value_cols].agg(aggs)
        st.write("Groups:", len(grouped))
        st.write(grouped.head(100).round(3))
    else:
        st.info("Select at least one group column, one numeric column and one aggregation.")

with st.expander("Correlation"):
    if len(num_cols) < 2:
        st.info("At least 2 numeric columns are needed.")
    else:
        corr_cols = st.multiselect("Numeric columns for the correlation", num_cols, default=num_cols[:10])
        corr_method = st.radio("Correlation method", ["pearson", "spearman"], horizontal=True)
        if len(corr_cols) >= 2:
            corr = view[corr_cols].corr(method=corr_method)
            st.write(corr.round(2))
            st.write("Strongest relationships")
            st.write(strongest_pairs(corr).round(2))

with st.expander("Compare two columns"):
    col_a = st.selectbox("First column", list(view.columns), key="relation_a")
    col_b = st.selectbox("Second column", list(view.columns), index=min(1, view.shape[1] - 1), key="relation_b")
    if col_a == col_b:
        st.info("Select two different columns.")
    elif col_a in num_cols and col_b in num_cols:
        pair = view[[col_a, col_b]].dropna()
        st.write("Rows used:", len(pair), "| Pearson:", round(pair[col_a].corr(pair[col_b]), 3),
                 "| Spearman:", round(pair[col_a].corr(pair[col_b], method="spearman"), 3))
    elif col_a in num_cols or col_b in num_cols:
        num_col = col_a if col_a in num_cols else col_b
        cat_col = col_b if col_a in num_cols else col_a
        top = view[cat_col].value_counts().head(15).index
        small = view[view[cat_col].isin(top)]
        st.write("The 15 most frequent values of", cat_col)
        st.write(small.groupby(cat_col)[num_col].agg(["count", "mean", "median", "std"]).round(3))
    else:
        top_a = view[col_a].value_counts().head(10).index
        top_b = view[col_b].value_counts().head(10).index
        small = view[view[col_a].isin(top_a) & view[col_b].isin(top_b)]
        cross = pd.crosstab(small[col_a], small[col_b])
        st.write("Cross table (the 10 most frequent values of each column)")
        st.write(cross)


st.divider()
st.header("5. Visualization", anchor="charts")
stage = st.radio("Data for the chart", ["Cleaned data", "Original data"], horizontal=True, key="stage_viz")
view = data if stage == "Cleaned data" else original
num_cols, cat_cols = column_groups(view)

# Prefer small groups over IDs.
categories = [c for c in cat_cols if 2 <= view[c].nunique() <= 20]
charts = ["Bar chart", "Histogram", "Pie chart", "Box plot", "Scatter plot", "Line chart", "Correlation heatmap"]
default_chart = 0 if categories or not num_cols else 1
chart = st.selectbox("Chart type", charts, index=default_chart)
chart_title = st.text_input("Chart title (optional)")
drawn = False

if chart in ["Histogram", "Box plot", "Line chart"] and not num_cols:
    st.info("Select a dataset with at least one numeric column.")
elif chart in ["Scatter plot", "Correlation heatmap"] and len(num_cols) < 2:
    st.info("This chart needs at least two numeric columns.")

elif chart == "Histogram":
    col = st.selectbox("Numeric column", num_cols)
    bins = st.slider("Number of bins", 5, 100, 30)
    plt.figure(figsize=(9, 4))
    plt.hist(view[col].dropna(), bins=bins)
    plt.xlabel(col)
    plt.ylabel("Frequency")
    drawn = True

elif chart == "Bar chart":
    columns = list(view.columns)
    first = columns.index(categories[0]) if categories else 0
    x_col = st.selectbox("Group by column", columns, index=first)
    y_choice = st.selectbox("Value to show", ["Count of rows"] + num_cols)
    top_n = st.slider("Bar chart: show the top", 3, 40, 10)
    if y_choice == "Count of rows":
        values = view[x_col].value_counts().head(top_n)
    else:
        agg = st.selectbox("Bar chart: aggregation", ["mean", "median", "sum", "min", "max"])
        values = view.groupby(x_col)[y_choice].agg(agg).sort_values(ascending=False).head(top_n)
    plt.figure(figsize=(9, max(4, len(values) * 0.6)))
    draw_bars(values)
    plt.xlabel(y_choice)
    drawn = True

elif chart == "Pie chart":
    col = st.selectbox("Category", list(view.columns))
    top_n = st.slider("Number of categories", 2, 10, 5)
    counts = view[col].value_counts()
    if counts.sum() == 0:
        st.info("This column has no values.")
    else:
        sizes = counts.head(top_n).tolist()
        labels = [fill(str(name), 25) for name in counts.head(top_n).index]
        if len(counts) > top_n:
            sizes.append(counts.iloc[top_n:].sum())
            labels.append("Remaining categories")
        plt.figure(figsize=(9, 5))
        plt.pie(sizes, autopct="%1.1f%%")
        plt.legend(labels, loc="center left", bbox_to_anchor=(1, 0.5))
        drawn = True

elif chart == "Box plot":
    col = st.selectbox("Box plot: numeric column", num_cols)
    group = st.selectbox("Box plot: group by", [None] + cat_cols)
    plt.figure(figsize=(9, 5))
    if group is None:
        if view[col].notna().any():
            sns.boxplot(x=view[col])
            drawn = True
    else:
        top = view[group].value_counts().head(10).index
        small = view[view[group].isin(top)].dropna(subset=[col])
        if not small.empty:
            sns.boxplot(data=small, y=group, x=col, orient="h")
            drawn = True
    if not drawn:
        st.info("There are no values to plot.")

elif chart == "Scatter plot":
    x_col = st.selectbox("Scatter: x column", num_cols)
    y_col = st.selectbox("Scatter: y column", num_cols, index=1)
    small_cats = [c for c in cat_cols if view[c].nunique() <= 10]
    hue = st.selectbox("Color by", [None] + small_cats)
    sample = view.sample(min(len(view), 5000), random_state=1)
    if len(view) > 5000:
        st.caption("Showing a sample of 5,000 rows.")
    plt.figure(figsize=(9, 4))
    sns.scatterplot(data=sample, x=x_col, y=y_col, hue=hue, alpha=0.6)
    drawn = True

elif chart == "Line chart":
    x_col = st.selectbox("Line: x column", list(view.columns))
    y_col = st.selectbox("Line: y column", num_cols)
    group_x = st.checkbox("One point per x value", value=True)
    if group_x:
        agg = st.selectbox("Line: aggregation", ["mean", "median", "sum", "min", "max", "count"])
        line = view.groupby(x_col)[y_col].agg(agg)
    else:
        rows = view.dropna(subset=[x_col, y_col]).sort_values(x_col)
        line = rows.set_index(x_col, drop=False)[y_col]
    if x_col in cat_cols and not pd.api.types.is_datetime64_any_dtype(view[x_col]):
        if len(line) > 30:
            st.caption("Showing the first 30 points so the labels fit.")
        line = line.head(30)
        line.index = line.index.astype(str)
    plt.figure(figsize=(10, 4))
    plt.plot(line.index, line.values)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.xticks(rotation=45, ha="right")
    drawn = True

elif chart == "Correlation heatmap":
    cols = st.multiselect("Heatmap columns", num_cols, default=num_cols[:8], max_selections=30)
    method = st.radio("Heatmap method", ["pearson", "spearman"], horizontal=True)
    if len(cols) >= 2:
        plt.figure(figsize=(9, 6))
        sns.heatmap(view[cols].corr(method=method).round(2), annot=len(cols) <= 12, cmap="coolwarm", vmin=-1, vmax=1)
        drawn = True
    else:
        st.info("Select at least two columns.")

if drawn:
    if chart_title:
        plt.title(chart_title)
    plt.tight_layout()
    buffer = BytesIO()
    plt.savefig(buffer, format="png", bbox_inches="tight")
    st.pyplot(plt.gcf())
    st.download_button("Download this chart (PNG)", buffer.getvalue(),
                       file_name=chart.lower().replace(" ", "_") + ".png", mime="image/png")
plt.close()

st.divider()
st.header("6. Data Preprocessing", anchor="preprocessing")
st.caption("These optional steps make a separate copy for export. Your cleaned data stays the same.")
prep = data.copy()
prep_log = []

with st.expander("Choose columns and handle missing values"):
    drop_cols = st.multiselect("Drop columns (for example IDs)", list(prep.columns))
    if len(drop_cols) == len(prep.columns):
        st.warning("Keep at least one column. No columns were dropped.")
    elif drop_cols:
        prep = prep.drop(columns=drop_cols)
        prep_log.append("Dropped columns: " + ", ".join(drop_cols))

    prep_numeric, prep_text_cols = column_groups(prep)
    prep_num = st.selectbox("Missing values in numeric columns", NUMERIC_OPTIONS)
    prep_text = st.selectbox("Missing values in text columns", TEXT_OPTIONS)
    prep = handle_missing(prep, prep_numeric, prep_num, prep_log)
    prep = handle_missing(prep, prep_text_cols, prep_text, prep_log)
    st.write("Missing cells after this step:", int(prep.isna().sum().sum()))

with st.expander("Label encoding"):
    st.caption("Give each different value a number, starting at 0.")
    label_cols = st.multiselect("Label Encoding: columns", prep_text_cols)
    for col in label_cols:
        encoder = LabelEncoder()
        prep[col] = encoder.fit_transform([str(v) for v in prep[col]])
        if st.checkbox("Show the label mapping of " + col):
            st.write(pd.DataFrame({"text": encoder.classes_, "number": range(len(encoder.classes_))}))
    if label_cols:
        prep_log.append("Label Encoding: " + ", ".join(label_cols))

with st.expander("One-hot encoding"):
    st.caption("Make a separate 0 or 1 column for each category.")
    selected = st.multiselect("One-Hot Encoding: columns", prep_text_cols)
    onehot_cols = [col for col in selected if col not in label_cols]
    if len(onehot_cols) < len(selected):
        st.warning("Columns selected for both methods use label encoding only.")
    drop_first = st.checkbox("Drop the first column of each one-hot encoding")
    wide = [col for col in onehot_cols if prep[col].nunique() > 50]
    if wide:
        st.warning("These columns have over 50 categories each: " + ", ".join(wide))
    if onehot_cols and (not wide or st.checkbox("Create a wide table anyway")):
        encoded = pd.get_dummies(prep, columns=onehot_cols, drop_first=drop_first, dtype=int)
        if encoded.empty:
            st.warning("No columns would remain. Encoding was skipped.")
        elif encoded.columns.has_duplicates:
            st.warning("Encoding would create duplicate column names. Choose different columns.")
        else:
            prep = encoded
            prep_log.append("One-Hot Encoding: " + ", ".join(onehot_cols))

with st.expander("Scale numbers"):
    st.caption("StandardScaler centers values around zero. MinMaxScaler puts them in a range you choose.")
    scale_options = list(prep.select_dtypes("number").columns)
    scale_default = [c for c in prep_numeric if c in scale_options]
    scaler_name = st.radio("Scaling method", ["None", "StandardScaler", "MinMaxScaler"], horizontal=True)
    scale_cols = st.multiselect("Columns to scale", scale_options, default=scale_default)
    if scaler_name == "MinMaxScaler":
        f1, f2 = st.columns(2)
        range_min = f1.number_input("MinMaxScaler: new minimum", value=0.0)
        range_max = f2.number_input("MinMaxScaler: new maximum", value=1.0)
    if scaler_name == "MinMaxScaler" and range_min >= range_max:
        st.warning("The minimum must be smaller than the maximum. Scaling was skipped.")
    elif scaler_name != "None" and scale_cols:
        before_scaling = prep[scale_cols].describe().loc[["mean", "std", "min", "max"]].round(3)
        prep[scale_cols] = prep[scale_cols].astype(float)
        if scaler_name == "StandardScaler":
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler(feature_range=(range_min, range_max))
        prep[scale_cols] = scaler.fit_transform(prep[scale_cols])
        prep_log.append(scaler_name + " on " + ", ".join(scale_cols))
        st.write("Before scaling")
        st.write(before_scaling)
        st.write("After scaling")
        st.write(prep[scale_cols].describe().loc[["mean", "std", "min", "max"]].round(3))


show_result("Preprocessed data", prep, prep_log)

st.divider()
st.header("7. Export & Download", anchor="export")
file_type = st.radio("File type", ["Not now", "CSV", "Excel"], horizontal=True)
for name, frame in [("Cleaned", data), ("Preprocessed", prep)]:
    filename = name.lower() + "_data"
    if file_type == "CSV":
        st.download_button(name + " dataset (CSV)", frame.to_csv(index=False).encode("utf-8"),
                           file_name=filename + ".csv", mime="text/csv")
    elif file_type == "Excel":
        buffer = BytesIO()
        frame.to_excel(buffer, index=False)
        st.download_button(name + " dataset (Excel)", buffer.getvalue(), file_name=filename + ".xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.markdown("Download the chart as a PNG in [Visualization](#charts).")
if st.checkbox("Create the analysis report (text and PDF)"):
    r1, r2, r3, r4 = st.columns(4)
    n_hist = r1.slider("Histograms in the PDF", 0, 6, 3)
    n_bars = r2.slider("Bar charts in the PDF", 0, 6, 2)
    with_missing_chart = r3.checkbox("Missing values chart", value=True)
    with_heatmap = r4.checkbox("Correlation heatmap", value=True)

    num_cols, cat_cols = column_groups(data)
    today = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")

    overview = [
        f"File: {file_name}",
        f"Date: {today}",
        f"Original data: {len(original)} rows x {original.shape[1]} columns",
        f"Cleaned data: {len(data)} rows x {data.shape[1]} columns",
        f"Missing cells in the cleaned data: {data.isna().sum().sum()}",
        f"Duplicate rows in the cleaned data: {data.duplicated().sum()}",
    ]
    sections = [
        ("Overview", overview),
        ("Data quality report (original data)", quality_table),
        ("Cleaning operations", cleaning_log or ["No cleaning operation was selected."]),
    ]

    column_table = pd.DataFrame({
        "column": data.columns,
        "type": data.dtypes.astype(str).values,
        "missing %": (data.isna().mean() * 100).round(1).values,
        "unique": data.nunique().values,
    })
    sections.append(("Columns of the cleaned data", column_table.head(60)))

    if num_cols:
        report_stats = summary_statistics(data, num_cols[:30])
        sections.append(("Descriptive statistics (numeric columns)", report_stats.round(2)))

    if cat_cols:
        rows = []
        for col in cat_cols[:30]:
            counts = data[col].value_counts()
            if not counts.empty:
                rows.append([col, data[col].nunique(), str(counts.index[0]), counts.iloc[0]])
        sections.append(("Most frequent value of the categorical columns",
                         pd.DataFrame(rows, columns=["column", "unique values", "most frequent value", "frequency"])))

    if not outlier_table.empty:
        sections.append(("Outliers (IQR method)", outlier_table.head(30).round(2)))

    if len(num_cols) >= 2:
        report_corr = data[num_cols[:15]].corr()
        sections.append(("Strongest correlations", strongest_pairs(report_corr).round(3)))

    sections.append(("Preprocessing operations", prep_log or ["No preprocessing operation was selected."]))

    # Build both downloads from the same sections.
    text_report = "DATA ANALYSIS REPORT\n"
    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 8
    styles["BodyText"].leading = 10
    story = [Paragraph("Data Analysis Report", styles["Title"])]
    for title, content in sections:
        text_report += "\n" + title.upper() + "\n"
        story.append(Paragraph(escape(title), styles["Heading2"]))
        if isinstance(content, pd.DataFrame):
            text_report += content.to_string(index=False) + "\n"
            rows = [list(content.columns)] + content.values.tolist()
            width = 470 / len(content.columns)
            rows = [[Paragraph(escape(str(cell)), styles["BodyText"]) for cell in row] for row in rows]
            table = Table(rows, colWidths=[width] * len(content.columns), repeatRows=1, splitInRow=1)
            table.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story.append(table)
        else:
            for line in content:
                text_report += "- " + line + "\n"
                story.append(Paragraph(escape(line), styles["Normal"]))

    def add_chart(title):
        plt.title(title)
        plt.tight_layout()
        image_buffer = BytesIO()
        plt.savefig(image_buffer, format="png", dpi=110)
        plt.close()
        image_buffer.seek(0)
        story.append(Spacer(1, 12))
        story.append(Image(image_buffer, width=420, height=300, kind="proportional"))

    if with_missing_chart:
        top = (data.isna().mean() * 100).sort_values(ascending=False).head(10)
        plt.figure(figsize=(8, 5))
        draw_bars(top)
        add_chart("Missing values (%), top 10 columns")

    for col in num_cols[:n_hist]:
        plt.figure(figsize=(7, 4))
        plt.hist(data[col].dropna(), bins=30)
        add_chart("Histogram of " + col)

    for col in cat_cols[:n_bars]:
        plt.figure(figsize=(8, 6))
        draw_bars(data[col].value_counts().head(10))
        add_chart("Most frequent values of " + col)

    if with_heatmap and len(num_cols) >= 2:
        plt.figure(figsize=(8, 6))
        sns.heatmap(report_corr.round(2), annot=len(report_corr) <= 12, cmap="coolwarm", vmin=-1, vmax=1)
        add_chart("Correlation heatmap")

    pdf_buffer = BytesIO()
    SimpleDocTemplate(pdf_buffer, pagesize=A4, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40,
                      title="Data Analysis Report").build(story)

    d1, d2 = st.columns(2)
    d1.download_button("Download the report (PDF)", pdf_buffer.getvalue(),
                       file_name="analysis_report.pdf", mime="application/pdf")
    d2.download_button("Download the report (text)", text_report.encode("utf-8"),
                       file_name="analysis_report.txt", mime="text/plain")
    if st.checkbox("Show the text report"):
        st.text(text_report)
