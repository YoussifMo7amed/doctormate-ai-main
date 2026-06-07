import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import time

# Use absolute paths based on __file__
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# Configuration
DATA_DIR = os.getenv("SYMPTOM_DATASET_PATH", "path/to/symptom/dataset")
DATA_PATH = os.path.join(DATA_DIR, "Final_Augmented_dataset_Diseases_and_Symptoms.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "symptom_model.pkl")

def train():
    print(f"Loading data from {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Dataset not found at {DATA_PATH}")
        return

    start_time = time.time()
    
    # Load dataset
    df = pd.read_csv(DATA_PATH)
    
    print(f"Dataset shape: {df.shape}")
    mem_usage = df.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"Memory usage: {mem_usage:.2f} MB")
    
    # Target is 'diseases', everything else is features
    X = df.drop(columns=['diseases'])
    y = df['diseases']
    
    symptoms_list = list(X.columns)
    print(f"Number of symptoms: {len(symptoms_list)}")
    print(f"Number of unique diseases: {y.nunique()}")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\nTraining LogisticRegression (lightweight production-safe model)...")
    # max_iter=1000 to ensure convergence, multi_class='multinomial' for multiclass
    # n_jobs=1 to avoid overloading CPU cores (safe for production/low-end systems)
    clf = LogisticRegression(
    max_iter=1000,
    n_jobs=2,
    verbose=1
)
    
    clf.fit(X_train, y_train)
    
    print("\nEvaluating model...")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    # Save the model and the symptom list
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_data = {
        'model': clf,
        'symptoms': symptoms_list
    }
    
    print(f"\nSaving model to {MODEL_PATH}...")
    joblib.dump(model_data, MODEL_PATH)
    
    end_time = time.time()
    print(f"Training complete in {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    train()
