from datetime import datetime
from pathlib import Path


class ReportGenerator:

    def __init__(self, output_dir="results"):

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def generate(
        self,
        image_path,
        prediction,
        confidence
    ):

        now = datetime.now()

        report_id = now.strftime("MVAI-%Y%m%d-%H%M%S")

        diagnosis = (
            "POSITIVE FOR PNEUMONIA"
            if prediction == "PNEUMONIA"
            else "NO PNEUMONIA DETECTED"
        )

        recommendation = (
            "Please consult a qualified healthcare professional for further evaluation."
            if prediction == "PNEUMONIA"
            else "No pneumonia was detected by the AI model. If symptoms persist, consult a qualified healthcare professional."
        )

        report = f"""
========================================================
                MEDIVISION AI REPORT
========================================================

Report ID
--------------------------------------------------------
{report_id}

Analysis Date
--------------------------------------------------------
{now.strftime("%d %B %Y")}

Analysis Time
--------------------------------------------------------
{now.strftime("%I:%M %p")}

Image
--------------------------------------------------------
{Path(image_path).name}

Diagnosis
--------------------------------------------------------
{diagnosis}

Confidence
--------------------------------------------------------
{confidence:.2f} %

Recommendation
--------------------------------------------------------
{recommendation}

Disclaimer
--------------------------------------------------------
This AI prediction is intended for educational
purposes only and should not replace clinical
judgment or professional medical diagnosis.

========================================================
"""

        report_path = self.output_dir / "prediction_report.txt"

        with open(report_path, "w", encoding="utf-8") as file:
            file.write(report)

        return report_path, report_id