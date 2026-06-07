import os
import joblib
import numpy as np

MODEL_DIR = "../../models"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(SCRIPT_DIR)
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "symptom_model.pkl"
)

def evaluate():
    print(f"Loading model from {MODEL_PATH}...")
    try:
        model_data = joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
        
    clf = model_data['model']
    symptoms = model_data['symptoms']
    
    print(f"Model loaded. Expects {len(symptoms)} features.")
    
    # Create a dummy input with 3 random symptoms set to 1
    dummy_input = np.zeros((1, len(symptoms)))
    
    # Randomly select 3 symptoms
    indices = np.random.choice(len(symptoms), 3, replace=False)
    dummy_input[0, indices] = 1
    
    print(f"Selected dummy symptoms: {[symptoms[i] for i in indices]}")
    
    prediction = clf.predict(dummy_input)[0]
    probabilities = clf.predict_proba(dummy_input)[0]
    confidence = max(probabilities) * 100
    
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.2f}%")
    print("Evaluation script completed successfully.")

if __name__ == "__main__":
    evaluate()
