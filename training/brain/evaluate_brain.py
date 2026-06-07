import os
import numpy as np
import onnxruntime as ort

# Use absolute paths based on __file__
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
ONNX_MODEL_PATH = os.path.join(MODEL_DIR, "brain_model.onnx")

def evaluate():
    print(f"Loading ONNX model from {ONNX_MODEL_PATH}...")
    try:
        session = ort.InferenceSession(ONNX_MODEL_PATH)
    except Exception as e:
        print(f"Error loading ONNX model: {e}")
        return
        
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    print(f"Input node: {input_name}")
    print(f"Output node: {output_name}")
    
    # Test with dummy data
    print("Running inference with dummy data (shape: 1x224x224x3)...")
    dummy_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
    
    outputs = session.run([output_name], {input_name: dummy_input})
    print(f"Predictions: {outputs[0]}")
    print("Evaluation script completed successfully.")

if __name__ == "__main__":
    evaluate()
