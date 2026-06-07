"""
Utility functions for image preprocessing.
"""
import numpy as np
from PIL import Image
from fastapi import UploadFile
import io
import cv2

async def detect_image_category(file_bytes: bytes) -> str:
    """
    Heuristic to detect if an image is 'skin' or 'brain_mri'.
    Brain MRIs are typically grayscale, resulting in low color variance.
    Skin images have higher color variance.
    """
    image = Image.open(io.BytesIO(file_bytes)).convert('RGB')
    img_array = np.array(image)
    
    # Calculate standard deviation across RGB channels
    # Grayscale images have identical R, G, B channels, so std dev across axis 2 is ~0
    channel_std = np.std(img_array, axis=2)
    mean_std = np.mean(channel_std)
    
    # If the mean standard deviation across channels is very low, it's grayscale
    if mean_std < 5.0:
        return "brain_mri"
    return "skin"

async def preprocess_image_bytes(file_bytes: bytes) -> np.ndarray:
    """Preprocess image from bytes for model inference."""
    image = Image.open(io.BytesIO(file_bytes)).convert('RGB')
    image = image.resize((224, 224))
    # EfficientNetB0 has internal Rescaling layer. 
    # Training was done with [0, 255] inputs (no rescale=1./255 in generators for Brain, and EfficientNet handles it).
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

async def preprocess_image(file: UploadFile) -> np.ndarray:
    """
    Preprocess uploaded image for model inference.
    
    Args:
        file: Uploaded image file
        
    Returns:
        np.ndarray: Preprocessed image array in NHWC format (batch, height, width, channels)
    """
    contents = await file.read()
    return await preprocess_image_bytes(contents)

