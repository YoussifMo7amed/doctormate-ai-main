"""
Main application file with API routes.
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from dotenv import load_dotenv
from typing import Optional

from app.models import (
    ApiResponse,
    SymptomsRequest,
    SymptomsResponseData,
    SkinLesionResponseData
)
from app.services import get_skin_service, get_symptoms_service, get_brain_service, get_explainability_service
from app.utils import preprocess_image, detect_image_category, preprocess_image_bytes

# Load environment variables from .env file
load_dotenv()

app = FastAPI(
    title="DoctorMate AI",
    description="AI-powered medical assistant for multi-model medical analysis",
    version="2.0.0"
)


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "DoctorMate AI",
        "endpoints": ["/ai/skin/check", "/ai/symptoms/check", "/ai/image/analyze"]
    }

@app.post("/ai/image/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    authorization: Optional[str] = Header(None)
):
    """
    Unified AI Image Router.
    Automatically detects if image is a skin lesion or brain MRI,
    routes to the appropriate model, and returns the prediction and Grad-CAM heatmap.
    """
    try:
        token = None
        if authorization and authorization.startswith("Bearer "):
            token = authorization.replace("Bearer ", "")

        # Read file once
        contents = await file.read()
        
        # Detect category
        image_type = await detect_image_category(contents)
        
        # Preprocess
        image_array = await preprocess_image_bytes(contents)
        
        explainability_service = get_explainability_service()
        
        if image_type == "skin":
            skin_service = get_skin_service()
            # Predict
            result = await skin_service.predict(image_array, token)
            
            # Map index
            class_names = skin_service.CLASS_NAMES
            diagnosis = result.get("additional_info", {}).get("diagnosis_code", "nv")
            idx = class_names.index(diagnosis) if diagnosis in class_names else 0
            
            # Heatmap
            heatmap = explainability_service.generate_heatmap(image_array, "skin", idx)
            
            return {
                "type": "skin",
                "prediction": result.get("possible_diagnosis", "Unknown"),
                "confidence": result.get("confidence", 0) / 100.0, # return as 0-1
                "risk": "high" if result.get("severity", "Mild") == "Severe" else "low",
                "recommendation": result.get("recommendations", ["Visit dermatologist"])[0],
                "heatmap": heatmap,
                "details": result
            }
            
        else:
            brain_service = get_brain_service()
            result = await brain_service.predict(image_array, token)
            
            class_names = brain_service.CLASS_NAMES
            prediction = result.get("prediction", "notumor")
            idx = class_names.index(prediction) if prediction in class_names else 0
            
            heatmap = explainability_service.generate_heatmap(image_array, "brain", idx)
            
            return {
                "type": "brain_mri",
                "prediction": result.get("prediction"),
                "confidence": result.get("confidence", 0.0),
                "risk": result.get("risk"),
                "recommendation": result.get("recommendation"),
                "heatmap": heatmap,
                "details": result
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ai/skin/check", response_model=ApiResponse[SkinLesionResponseData])
async def skin_check(
    file: UploadFile = File(...),
    authorization: Optional[str] = Header(None)
):
    """
    Analyze uploaded skin lesion image.
    
    Args:
        file: Uploaded image file
        authorization: Optional Bearer token for DoctorMate API (to fetch specialty/doctors)
        
    Returns:
        ApiResponse with skin lesion analysis results
    """
    try:
        # Preprocess image
        image_array = await preprocess_image(file)
        
        # Extract token from Authorization header
        token = None
        if authorization and authorization.startswith("Bearer "):
            token = authorization.replace("Bearer ", "")
        
        # Get prediction from service (now async)
        skin_service = get_skin_service()
        prediction = await skin_service.predict(image_array, token)
        
        return ApiResponse(
            code=200,
            message="Skin lesion analysis completed successfully",
            data=prediction
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ai/symptoms/check", response_model=ApiResponse[SymptomsResponseData])
async def symptoms_check(
    request: SymptomsRequest,
    authorization: Optional[str] = Header(None)
):
    """
    Analyze user symptoms using AI.
    
    Args:
        request: SymptomsRequest with symptom description
        authorization: Optional Bearer token for DoctorMate API (to fetch specialty/doctors)
        
    Returns:
        ApiResponse with symptom analysis results
    """
    try:
        # Extract token from Authorization header
        token = None
        if authorization and authorization.startswith("Bearer "):
            token = authorization.replace("Bearer ", "")
        
        # Get analysis from service
        symptoms_service = get_symptoms_service()
        analysis = await symptoms_service.analyze_symptoms(request.symptoms, token)
        
        return ApiResponse(
            code=200,
            message="Symptom analysis completed successfully",
            data=analysis
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


