import joblib

model = joblib.load("model.joblib")

SPECIES_NAMES = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
}

def predict(features):
    prediction = model.predict([features])
    predicted_class = int(prediction[0])
    return SPECIES_NAMES[predicted_class]
