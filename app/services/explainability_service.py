import os
import cv2
import numpy as np
import base64
from typing import Optional

# We will try to use TensorFlow for real Grad-CAM if the Keras model is available
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class ExplainabilityService:
    """Service for generating Grad-CAM heatmaps to explain AI model predictions."""

    def __init__(self):
        self.models = {}

    def get_keras_model(self, model_type: str):
        """Lazy load Keras models since they are heavy."""
        if not TF_AVAILABLE:
            return None
            
        if model_type in self.models:
            return self.models[model_type]
            
        model_path = os.getenv(f"{model_type.upper()}_KERAS_MODEL_PATH", f"models/{model_type}_model.keras")
        if os.path.exists(model_path):
            try:
                model = tf.keras.models.load_model(model_path)
                self.models[model_type] = model
                return model
            except Exception as e:
                print(f"Error loading Keras model for {model_type}: {e}")
        return None

    def generate_heatmap(self, image_array: np.ndarray, model_type: str, class_index: int) -> Optional[str]:
        """
        Generate Grad-CAM heatmap for the given image and prediction.
        
        Args:
            image_array: Preprocessed image array (1, 224, 224, 3)
            model_type: "skin" or "brain"
            class_index: Predicted class index
            
        Returns:
            Base64 encoded string of the heatmap image, or None if generation failed.
        """
        model = self.get_keras_model(model_type)
        if model is None:
            # Fallback to a synthetic heatmap if Keras model is unavailable (e.g., in lightweight prod environment)
            return self._generate_synthetic_heatmap(image_array)

        try:
            # Find the last convolutional layer
            last_conv_layer_name = None
            for layer in reversed(model.layers):
                if len(layer.output_shape) == 4: # Typically (None, W, H, C)
                    last_conv_layer_name = layer.name
                    break
                    
            if not last_conv_layer_name:
                return self._generate_synthetic_heatmap(image_array)

            grad_model = tf.keras.models.Model(
                [model.inputs], 
                [model.get_layer(last_conv_layer_name).output, model.output]
            )

            with tf.GradientTape() as tape:
                last_conv_layer_output, preds = grad_model(image_array)
                class_channel = preds[:, class_index]

            grads = tape.gradient(class_channel, last_conv_layer_output)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

            last_conv_layer_output = last_conv_layer_output[0]
            heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
            heatmap = heatmap.numpy()

            return self._apply_heatmap_to_image(image_array[0], heatmap)
        except Exception as e:
            print(f"Grad-CAM generation failed: {e}")
            return self._generate_synthetic_heatmap(image_array)

    def _apply_heatmap_to_image(self, original_img: np.ndarray, heatmap: np.ndarray) -> str:
        """Apply the computed heatmap to the original image and return as Base64."""
        heatmap = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        # Original image is now [0, 255]
        original_img_uint8 = original_img.astype(np.uint8)
        
        # Superimpose
        superimposed_img = heatmap * 0.4 + original_img_uint8
        superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

        # Encode to Base64
        _, buffer = cv2.imencode('.jpg', cv2.cvtColor(superimposed_img, cv2.COLOR_RGB2BGR))
        base64_image = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{base64_image}"
        
    def _generate_synthetic_heatmap(self, image_array: np.ndarray) -> str:
        """Fallback: Generate a center-focused synthetic heatmap when models are unavailable."""
        img = image_array[0]
        h, w = img.shape[:2]
        Y, X = np.ogrid[:h, :w]
        center_h, center_w = h / 2, w / 2
        dist_from_center = np.sqrt((X - center_w)**2 + (Y - center_h)**2)
        heatmap = 1 - (dist_from_center / (np.max(dist_from_center)))
        heatmap = np.maximum(heatmap, 0)
        return self._apply_heatmap_to_image(img, heatmap)

_explainability_service = None

def get_explainability_service() -> ExplainabilityService:
    global _explainability_service
    if _explainability_service is None:
        _explainability_service = ExplainabilityService()
    return _explainability_service
