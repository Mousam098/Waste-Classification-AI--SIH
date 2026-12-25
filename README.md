# Waste classification with image prototypes

Can a small, inspectable model distinguish two types of waste without a GPU? This Streamlit app compares an uploaded image with two reference vectors and shows the predicted category and a disposal suggestion.

[Try a sample](dataset/validation/biodegradable/bio_validation_001.jpg) · [Inspect the model](models/waste_model.json) · [Reproduce the validation check](docs/validation.md)

## How a prediction works

1. [Extract features](src/features.py) from a 160 × 160 RGB image. Twelve values describe colour, brightness, texture and local pixel differences.
2. [Train the model](src/train_model.py) by averaging each feature across the 40 training images in each class.
3. [Score the image](src/predict.py) by summing weighted absolute differences from each class average. The smaller distance wins.

**What the score means**  
The confidence display uses the gap between the two distances. A large gap indicates a closer match to one prototype. The score has no probability calibration. If the JSON file is missing, the predictor falls back to built-in values.

## Run locally

From the repository root in a Python virtual environment, run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

The [interface](app/app.py) can use the saved model immediately. To rebuild it, follow the [dataset layout](dataset/README.md) and run `python src/train_model.py`. This overwrites the saved JSON.

## What the demo establishes

The saved model classified **20 of 20 synthetic validation images** correctly. All 100 images in the [sample dataset](README_DATASET.txt) are synthetic. A real-world evaluation would need photographs of unseen objects under different lighting and backgrounds. A green plastic bottle, for example, could share colour features with organic waste.
