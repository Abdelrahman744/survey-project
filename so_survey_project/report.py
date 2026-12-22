from io import BytesIO
from textwrap import fill
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


# Wrap long names so the labels fit on the chart.
def draw_bars(values):
    labels = [fill(str(name), 32) for name in values.index]
    plt.barh(range(len(values)), values.values)
    plt.yticks(range(len(values)), labels)
    plt.gca().invert_yaxis()


def build_reports(sections, data, histogram_columns, bar_columns, with_missing_chart, heatmap):
    # Use the same headings and results for the text and PDF files.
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

    # Save each chart as an image to place in the PDF.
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

    for col in histogram_columns:
        plt.figure(figsize=(7, 4))
        plt.hist(data[col].dropna(), bins=30)
        add_chart("Histogram of " + col)

    for col in bar_columns:
        plt.figure(figsize=(8, 6))
        draw_bars(data[col].value_counts().head(10))
        add_chart("Most frequent values of " + col)

    if not heatmap.empty:
        plt.figure(figsize=(8, 6))
        sns.heatmap(heatmap.round(2), annot=len(heatmap) <= 12, cmap="coolwarm", vmin=-1, vmax=1)
        add_chart("Correlation heatmap")

    pdf_buffer = BytesIO()
    SimpleDocTemplate(pdf_buffer, pagesize=A4, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40,
                      title="Data Analysis Report").build(story)

    return text_report, pdf_buffer.getvalue()
