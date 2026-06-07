import os
import json
import httpx
from typing import Dict

from app.services.doctormate_api_service import (
    get_doctormate_api_service,
    SpecialtyMapper,
)


class SymptomsAnalysisService:
    """
    Service for analyzing symptoms using Groq Llama AI.
    """

    def __init__(self):

        self.api_key = os.getenv("GROQ_API_KEY")

        if not self.api_key:
            print(
                "WARNING: GROQ_API_KEY environment variable is not set."
            )

        self.api_url = (
            "https://api.groq.com/openai/v1/chat/completions"
        )

        self.model = "llama-3.1-8b-instant"


    # -----------------------------
    # Normalize severity
    # -----------------------------

    def _normalize_severity(
        self,
        severity
    ) -> str:

        severity = str(
            severity
        ).lower()

        if (
            "severe" in severity
            or "high" in severity
            or "critical" in severity
        ):
            return "Severe"

        if (
            "moderate" in severity
            or "medium" in severity
        ):
            return "Moderate"

        if (
            "mild" in severity
            or "low" in severity
        ):
            return "Mild"

        return "Moderate"


    # -----------------------------
    # Main Analysis
    # -----------------------------

    async def analyze_symptoms(
        self,
        symptoms_text: str,
        token: str = None
    ) -> Dict:

        print(
            f"Symptoms provider: Groq {self.model}"
        )

        if not self.api_key:
            result = self._get_error_response(
                "Groq API key missing."
            )

        else:

            system_prompt = """
You are DoctorMate AI medical assistant.

Analyze patient symptoms.

Rules:
- Do NOT give final diagnosis.
- Suggest possible condition only.
- Always recommend doctor confirmation.
- Return ONLY JSON.
- severity MUST ONLY be:
Mild
Moderate
Severe

Schema:
{
 "possible_diagnosis":"",
 "confidence": number from 50 to 95 based on how strongly symptoms match the possible condition,
 "severity":"Moderate",
 "description":"",
 "recommendations":[],
 "emergency_care":""
}
"""

            try:

                async with httpx.AsyncClient(
                    timeout=30
                ) as client:

                    response = await client.post(
                        self.api_url,
                        headers={
                            "Authorization":
                                f"Bearer {self.api_key}",

                            "Content-Type":
                                "application/json"
                        },
                        json={
                            "model": self.model,

                            "messages": [
                                {
                                    "role": "system",
                                    "content": system_prompt
                                },
                                {
                                    "role": "user",
                                    "content": symptoms_text
                                }
                            ],

                            "response_format": {
                                "type": "json_object"
                            },

                            "temperature": 0.2
                        }
                    )


                if response.status_code != 200:

                    print(
                        "Groq Error:",
                        response.text
                    )

                    result = (
                        self._get_error_response(
                            "AI provider failed."
                        )
                    )


                else:

                    data = response.json()

                    content = (
                        data["choices"][0]
                        ["message"]
                        ["content"]
                    )


                    ai_data = json.loads(
                        content
                    )


                    # Normalize confidence
                    raw_confidence = ai_data.get("confidence", 75)
                    try:
                        confidence = int(raw_confidence)
                    except (ValueError, TypeError):
                        confidence = 75

                    if confidence <= 0:
                        confidence = 75

                    result = {

                        "possible_diagnosis":
                            ai_data.get(
                                "possible_diagnosis",
                                "Unable to determine"
                            ),


                        "confidence": confidence,


                        "severity":
                            self._normalize_severity(
                                ai_data.get(
                                    "severity",
                                    "Moderate"
                                )
                            ),


                        "description":
                            ai_data.get(
                                "description",
                                "No description available."
                            ),


                        "recommendations":
                            ai_data.get(
                                "recommendations",
                                [
                                    "Consult healthcare provider"
                                ]
                            ),


                        "emergency_care":
                            ai_data.get(
                                "emergency_care",
                                "Seek help if symptoms worsen."
                            )
                    }


                    print(
                        "AI prediction:",
                        result[
                            "possible_diagnosis"
                        ]
                    )


            except Exception as e:

                print(
                    "Symptoms AI Error:",
                    e
                )

                result = (
                    self._get_error_response(
                        str(e)
                    )
                )


        # -------------------------
        # Specialty / Doctors
        # -------------------------

        specialty = {}

        recommended_doctors = []


        diagnosis = result.get(
            "possible_diagnosis",
            ""
        )


        specialty_id = (
            SpecialtyMapper
            .get_specialty_for_symptoms(
                symptoms_text,
                diagnosis
            )
        )


        if token and specialty_id:

            try:

                api = (
                    get_doctormate_api_service(
                        token
                    )
                )


                specialty = (
                    await api.get_specialty(
                        specialty_id
                    )
                ) or {}


                recommended_doctors = (
                    await api
                    .get_recommended_doctors(
                        specialty_id,
                        limit=3
                    )
                )


            except Exception as e:

                print(
                    "DoctorMate API error:",
                    e
                )


        result["specialty"] = specialty

        result["recommended_doctors"] = (
            recommended_doctors
        )


        result["disclaimer"] = (
            "This is an AI-generated assessment "
            "and not a substitute for professional "
            "medical advice."
        )


        # final schema protection

        result["severity"] = (
            self._normalize_severity(
                result.get(
                    "severity",
                    "Moderate"
                )
            )
        )


        return result



    # -----------------------------
    # Error fallback
    # -----------------------------

    def _get_error_response(
        self,
        error_msg: str
    ) -> Dict:

        return {

            "possible_diagnosis":
                "Unable to determine",

            "confidence":
                0,

            # IMPORTANT:
            # Never return Unknown
            "severity":
                "Moderate",

            "description":
                f"Analysis failed: {error_msg}",

            "recommendations":
                [
                    "Try again later",
                    "Consult a healthcare provider"
                ],

            "emergency_care":
                "Seek immediate help if symptoms are severe."
        }



# -----------------------------
# Singleton
# -----------------------------

_symptoms_service = None


def get_symptoms_service():

    global _symptoms_service

    if _symptoms_service is None:

        _symptoms_service = (
            SymptomsAnalysisService()
        )

    return _symptoms_service