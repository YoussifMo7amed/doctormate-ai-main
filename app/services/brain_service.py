import os
import onnxruntime as ort
import numpy as np
from pathlib import Path
from typing import Dict
from app.services.doctormate_api_service import get_doctormate_api_service

class BrainAnalysisService:
    """Service for analyzing Brain MRI using ONNX model."""
    
    CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
    
    def __init__(self):
        self.model_path = os.getenv("BRAIN_MODEL_PATH", "models/brain_model.onnx")
        # Try to load if it exists, otherwise it will fail gracefully during predict
        if os.path.exists(self.model_path):
            self.session = ort.InferenceSession(self.model_path)
        else:
            self.session = None
            
        self.specialty_id = "5b05c49a-288f-48f3-b684-6d505c58d276" # Neurology

    async def predict(self, image_array: np.ndarray, token: str = None) -> dict:
        if self.session is None:
            if os.path.exists(self.model_path):
                self.session = ort.InferenceSession(self.model_path)
            else:
                raise RuntimeError("Brain ONNX model not found.")

        inputs = {self.session.get_inputs()[0].name: image_array}
        outputs = self.session.run(None, inputs)
        predictions = outputs[0]
        
        return await self._format_prediction(predictions, token)
        
    async def _format_prediction(self, predictions: np.ndarray, token: str = None) -> dict:
        probs = predictions[0]
        idx = int(np.argmax(probs))
        
        diagnosis = self.CLASS_NAMES[idx]
        confidence_val = float(probs[idx])
        confidence_pct = int(round(confidence_val * 100))
        
        print(f"Model prediction: {diagnosis}")
        print(f"Model confidence: {confidence_pct}%")
        
        if confidence_pct < 80:
            print("Fallback used: true")
            from app.services.ai_fallback_service import get_ai_fallback_service
            fallback_service = get_ai_fallback_service()
            fallback_result = await fallback_service.get_brain_fallback(diagnosis, confidence_pct, self.CLASS_NAMES)
            
            result = {
                "prediction": fallback_result.get("prediction", "Uncertain MRI Analysis"),
                "possible_diagnosis": fallback_result.get("prediction", "Uncertain MRI Analysis"),
                "confidence": confidence_val,
                "severity": fallback_result.get("severity", "Moderate"),
                "risk": "high" if fallback_result.get("severity") in ["Moderate", "Severe"] else "low",
                "description": fallback_result.get("description", ""),
                "recommendation": fallback_result.get("recommendations", ["Consult neurologist"])[0],
                "recommendations": fallback_result.get("recommendations", []),
                "emergency_care": fallback_result.get("emergency_care", ""),
                "specialty": {},
                "recommended_doctors": [],
                "disclaimer": "This is an AI-assisted analysis due to low model confidence. Please consult a neurologist."
            }
        else:
            print("Fallback used: false")
            # Risk heuristic
            risk = "low" if diagnosis == "notumor" else "high"
            
            result = {
                "prediction": diagnosis,
                "possible_diagnosis": diagnosis.capitalize(),
                "confidence": confidence_val,
                "severity": "Severe" if risk == "high" else "Mild",
                "risk": risk,
                "description": f"The model detected {diagnosis}.",
                "recommendation": "Consult a neurologist immediately." if risk == "high" else "No immediate action required, but maintain regular checkups.",
                "recommendations": ["Follow up with a specialist"] if risk == "high" else ["Regular checkups"],
                "emergency_care": "Seek urgent care if symptoms worsen." if risk == "high" else "Not typically an emergency.",
                "specialty": {},
                "recommended_doctors": []
            }
        
        if token:
            try:
                api_service = get_doctormate_api_service(token)
                result["specialty"] = await api_service.get_specialty(self.specialty_id) or {}
                result["recommended_doctors"] = await api_service.get_recommended_doctors(self.specialty_id, limit=3)
            except Exception as e:
                print(f"Error fetching specialty/doctors: {str(e)}")
                
        return result

_brain_service = None

def get_brain_service() -> BrainAnalysisService:
    global _brain_service
    if _brain_service is None:
        _brain_service = BrainAnalysisService()
    return _brain_service
