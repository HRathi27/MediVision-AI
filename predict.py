import argparse

from app.inference.predictor import Predictor


parser = argparse.ArgumentParser()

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

print("\n==============================")
print("MediVision AI Prediction")
print("==============================\n")

print(f"Prediction : {prediction}")

print(f"Confidence : {confidence:.2f}%")

print()

if prediction == "PNEUMONIA":

    print("Possible signs of pneumonia detected.")
    print("Please consult a qualified healthcare professional.")

else:

    print("No signs of pneumonia detected.")

print("\n==============================")