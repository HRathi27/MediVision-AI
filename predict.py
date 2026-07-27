import argparse

from app.inference.predictor import Predictor
from app.reports.report_generator import ReportGenerator


def main():

    parser = argparse.ArgumentParser(
        description="MediVision AI - Pneumonia Detection"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to chest X-ray image"
    )

    args = parser.parse_args()

    predictor = Predictor()

    prediction, confidence = predictor.predict(
        args.image
    )

    confidence_percentage = confidence * 100

    print("\n========== MEDIVISION AI ==========\n")

    print(f"Prediction : {prediction}")

    print(f"Confidence : {confidence_percentage:.2f}%")

    if prediction == "PNEUMONIA":

        print("\nRecommendation:")

        print(
            "Possible signs of pneumonia detected."
        )

        print(
            "Please consult a qualified healthcare professional."
        )

    else:

        print("\nRecommendation:")

        print(
            "No signs of pneumonia detected."
        )

        print(
            "Consult a healthcare professional if symptoms persist."
        )

    report_generator = ReportGenerator()

    report_path, report_id = report_generator.generate(
        image_path=args.image,
        prediction=prediction,
        confidence=confidence_percentage
    )

    print("\n========== REPORT ==========\n")

    print(f"Report ID : {report_id}")

    print(f"Saved To  : {report_path}")

    print("\nReport generated successfully.")


if __name__ == "__main__":

    main()