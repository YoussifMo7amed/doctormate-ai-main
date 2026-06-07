import os
import json
import base64
from typing import Dict, List, Optional
from mistralai import Mistral
import numpy as np

class AIFallbackService:
    """Service for handling Mistral AI fallbacks when model confidence is low."""

    def __init__(self):
        self.api_key = os.getenv("MISTRAL_API_KEY")
        if not self.api_key:
            # Fallback will fail if no key is provided, but we don't want to crash on init
            self.client = None
        else:
            self.client = Mistral(api_key=self.api_key)
        
        self.model = "mistral-large-latest"

    async def get_symptoms_fallback(
        self, 
        user_symptoms: str, 
        ml_prediction: str, 
        ml_confidence: float
    ) -> Dict:
        """Fallback for symptoms analysis when ML confidence is low."""
        if not self.client:
            return self._get_error_fallback("Symptoms", ml_prediction)

        prompt = f"""
        A medical ML model predicted "{ml_prediction}" with {ml_confidence}% confidence based on these symptoms: "{user_symptoms}".
        The confidence is low. Please provide a safer, broader medical analysis.
        If the symptoms are vague, use a general diagnosis like "Unspecified Symptom Cluster".
        
        Return ONLY a JSON object with this exact schema:
        {{
            "prediction": "A safer diagnosis name",
            "severity": "Mild" | "Moderate" | "Severe",
            "description": "A patient-friendly explanation",
            "recommendations": ["list", "of", "actions"],
            "emergency_care": "When to seek urgent care"
        }}
        """
        
        return await self._call_mistral(prompt)

    async def get_skin_fallback(
        self, 
        ml_prediction: str, 
        ml_confidence: float, 
        available_classes: List[str],
        image_bytes: Optional[bytes] = None
    ) -> Dict:
        """Fallback for skin lesion analysis when ML confidence is low."""
        if not self.client:
            return self._get_error_fallback("Skin", ml_prediction)

        prompt = f"""
        A skin lesion ML model predicted "{ml_prediction}" with {ml_confidence}% confidence.
        The available classes were: {', '.join(available_classes)}.
        The confidence is low. Provide a safer analysis. 
        If it doesn't match a specific category well, use "Uncertain Skin Condition".
        
        Return ONLY a JSON object with this exact schema:
        {{
            "prediction": "Diagnosis or Uncertain Skin Condition",
            "severity": "Mild" | "Moderate" | "Severe",
            "description": "Explanation of why the analysis is uncertain or what it might be",
            "recommendations": ["list", "of", "actions"],
            "emergency_care": "When to seek urgent care"
        }}
        """
        
        # Note: If image_bytes is provided, we could use Mistral Vision if the model supports it.
        # For now, we'll focus on text-based fallback as requested, but keeping the signature for future.
        
        return await self._call_mistral(prompt)

    async def get_brain_fallback(
        self, 
        ml_prediction: str, 
        ml_confidence: float, 
        available_classes: List[str]
    ) -> Dict:
        """Fallback for brain MRI analysis when ML confidence is low."""
        if not self.client:
            return self._get_error_fallback("Brain", ml_prediction)

        prompt = f"""
        A brain MRI ML model predicted "{ml_prediction}" with {ml_confidence}% confidence.
        The available classes were: {', '.join(available_classes)}.
        The confidence is low. Provide a safer analysis.
        If it doesn't match well, use "Uncertain MRI Analysis".
        
        Return ONLY a JSON object with this exact schema:
        {{
            "prediction": "Diagnosis or Uncertain MRI Analysis",
            "severity": "Mild" | "Moderate" | "Severe",
            "description": "Explanation and suggestion to consult a specialist",
            "recommendations": ["list", "of", "actions"],
            "emergency_care": "When to seek urgent care"
        }}
        """
        
        return await self._call_mistral(prompt)

    async def _call_mistral(self, prompt: str) -> Dict:
        """Helper to call Mistral and parse JSON response."""
        try:
            chat_response = await self.client.chat.complete_async(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}
            )
            
            content = chat_response.choices[0].message.content
            return json.loads(content)
        except Exception as e:
            print(f"Mistral API Error: {e}")
            return {
                "prediction": "Analysis Uncertainty",
                "severity": "Moderate",
                "description": "The AI could not confidently determine the condition. Please consult a professional.",
                "recommendations": ["Consult a doctor", "Monitor symptoms"],
                "emergency_care": "Seek immediate help if symptoms worsen."
            }

    def _get_error_fallback(self, category: str, ml_prediction: str) -> Dict:
        """Default fallback if Mistral is unavailable."""
        return {
            "prediction": f"Uncertain {category} Condition",
            "severity": "Moderate",
            "description": f"The primary model predicted {ml_prediction} with low confidence, and AI fallback is unavailable.",
            "recommendations": ["Consult a medical professional for a proper diagnosis."],
            "emergency_care": "Seek emergency care if you experience severe symptoms."
        }

_ai_fallback_service = None

def get_ai_fallback_service() -> AIFallbackService:
    global _ai_fallback_service
    if _ai_fallback_service is None:
        _ai_fallback_service = AIFallbackService()
    return _ai_fallback_service
