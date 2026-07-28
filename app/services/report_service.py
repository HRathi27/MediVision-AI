from app.reports.report_generator import ReportGenerator


class ReportService:

    def __init__(self):
        self.report_generator = ReportGenerator()

    def generate_patient_report(self, prediction):
        """
        Generates a patient PDF report.

        Returns:
            pdf_buffer : BytesIO
            report_id : str
        """

        pdf_buffer, report_id = self.report_generator.generate_pdf(
            prediction
        )

        return pdf_buffer, report_id