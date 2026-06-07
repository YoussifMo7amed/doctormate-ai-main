# DoctorMate AI Module Overview

## 1. AI Module Goal

The AI module in DoctorMate was built to provide an intelligent medical pre-check system.

It supports three AI features:

1. Symptoms Analysis
2. Brain MRI Tumor Detection
3. Skin Lesion Classification

The goal is not to replace doctors, but to help patients understand their condition, recommend the correct medical specialty, and connect them with suitable doctors.

---

# 2. Full System Flow

The AI system is separated into multiple services:

```text
User
 |
 v
Flutter Mobile App
 |
 v
Node.js Backend API
 |
 v
FastAPI AI Microservice
 |
 v
Machine Learning Models
```

## Why this architecture?

Flutter does not communicate directly with the AI service.

The responsibilities are separated:

### Flutter
Responsible for:
- User interface
- Sending symptoms/images
- Displaying AI results
- Displaying recommended doctors
- Showing AI history

### Node.js Backend
Responsible for:
- Authentication using JWT
- Receiving requests from Flutter
- Communicating with FastAPI
- Saving AI results in MongoDB
- Mapping AI diseases to medical specialties
- Returning recommended doctors

### FastAPI AI Service
Responsible for:
- Loading trained models
- Running AI inference
- Returning predictions and confidence scores

---

# 3. AI Models

The project uses three separate AI models.

---

# A) Symptoms Prediction Model

## Dataset

Dataset used:

**Disease-Symptom Dataset**

File:
```
Final_Augmented_dataset_Diseases_and_Symptoms.csv
```

Dataset information:

- Rows: 246,945
- Symptoms/features: 377
- Diseases/classes: 773

---

## Training Process

Input:

```text
Symptoms
 |
 v
377 feature vector
```

Example:

User symptoms:

```
fever headache cough
```

are converted into:

```
[0,0,1,0,1,.....]
```

where every position represents a symptom.

The model learns the relation:

```text
Symptoms Combination
        |
        v
Disease Prediction
```

---

## Model Selection

RandomForest was tested first.

Problem:
- Large memory usage
- Slow training
- Heavy deployment

Final model:

```
Logistic Regression
```

Reasons:
- Faster
- Lightweight
- Good accuracy
- Easier deployment

Final accuracy:

```
~86%
```

The trained model was saved as:

```
models/symptom_model.pkl
```

The file contains:

- ML model
- Symptoms list

---

## Symptoms Runtime Flow

```text
User enters symptoms
        |
        v
Flutter
        |
        v
Node.js
        |
        v
FastAPI
        |
        v
Mistral extracts valid symptoms
        |
        v
Create ML feature vector
        |
        v
Symptoms ML Model
        |
        v
Disease Prediction
        |
        v
Mistral creates explanation
        |
        v
Return result
```

Example output:

```json
{
 "prediction": "acute pancreatitis",
 "confidence": 87,
 "riskLevel": "Moderate"
}
```

---

# B) Brain Tumor Detection Model

## Dataset

Dataset used:

**Brain Tumor MRI Dataset**

Classes:

- Glioma
- Meningioma
- No Tumor
- Pituitary

---

## Training Process

Model:

```
EfficientNetB0
```

Why EfficientNet?

- Designed for image classification
- High accuracy with smaller size
- Suitable for medical images
- Efficient for deployment

Training:

Images:

```text
MRI Image
    |
    v
Preprocessing
    |
    v
EfficientNetB0
    |
    v
Tumor Type
```

Training data:

- Around 5600 training images
- Around 1600 testing images

Results:

Training accuracy:

```
~92%
```

Validation accuracy:

```
~88%
```

Saved models:

```
brain_model.keras
brain_model.onnx
```

---

# C) Skin Cancer Classification Model

## Dataset

Dataset used:

**HAM10000 Dataset**

Classes:

- akiec
- bcc
- bkl
- df
- mel
- nv
- vasc

---

## Training Process

Model:

```
EfficientNetB0
```

Pipeline:

```text
Skin Image
    |
    v
Resize + Normalize
    |
    v
EfficientNetB0
    |
    v
Skin Disease Prediction
```

Training improvements:

- Data augmentation
- Class balancing
- Class weights

Saved models:

```
skin_model.keras
skin_model.onnx
```

---

# 4. ONNX Deployment

After training the image models using TensorFlow/Keras:

Models were converted:

```text
Keras Model
     |
     v
ONNX Model
```

Why ONNX?

- Faster inference
- Smaller deployment size
- Easier integration with FastAPI

Used files:

```
brain_model.onnx
skin_model.onnx
```

FastAPI loads ONNX models and runs predictions.

---

# 5. Mistral Integration

Mistral is not the main AI model.

It is used as an NLP assistant.

Responsibilities:

## Symptoms

Convert user text:

```
I have fever and headache
```

into:

```json
[
 "fever",
 "headache"
]
```

## Explanation

Convert model output:

```
Prediction: pneumonia
```

into user friendly text:

```
The symptoms may indicate pneumonia.
Please consult a doctor.
```

The medical prediction still comes from our trained models.

---

# 6. Node.js AI Integration

Flutter calls:

```
POST /api/ai/symptoms
POST /api/ai/image
GET /api/ai/history
```

Node.js then:

1. Validates user token
2. Sends request to FastAPI
3. Receives AI result
4. Saves result in MongoDB
5. Finds suitable specialty
6. Gets doctors
7. Sends final response to Flutter

---

# 7. Dynamic Disease Specialty Mapping

Problem:

The AI can predict hundreds of diseases.

Adding every disease manually is not scalable.

Solution:

MongoDB collection:

```
DiseaseMapping
```

Flow:

```text
AI Prediction
      |
      v
Search DiseaseMapping
      |
      |
 Found        Not Found
  |              |
  v              v
Specialty   Keyword Detection
                 |
                 v
          Create new mapping
```

Example:

```
glioma
 |
 v
Neurology
```

```
skin rash
 |
 v
Dermatology
```

---

# 8. MongoDB Storage

Every AI result is saved.

Collection:

```
AIAnalysis
```

Stores:

- User
- Type
- Prediction
- Confidence
- Risk Level
- Recommendation
- Explanation
- Date

This allows:

- AI history
- Future tracking
- Better user experience

---

# 9. Flutter Integration

Feature location:

```
lib/features/smart-checkup
```

Architecture:

- Repository Pattern
- Cubit
- Dio
- Retrofit
- Freezed
- JSON Serializable

Flutter supports:

## Symptoms

```text
Text
 |
 v
/api/ai/symptoms
```

## Images

```text
Image
 |
 v
/api/ai/image

type:
- skin
- brain
```

## History

```text
/api/ai/history
```

---

# 10. Final Complete Flow Example

## Brain MRI Example

```text
Patient uploads MRI
          |
          v
Flutter
          |
          v
Node.js Backend
          |
          v
FastAPI
          |
          v
Brain ONNX Model
          |
          v
Prediction: Glioma
          |
          v
Node maps:
Glioma -> Neurology
          |
          v
MongoDB Save
          |
          v
Return Neurology Doctors
          |
          v
Flutter Result Screen
```

---

# Final Summary

DoctorMate AI is a multi-model medical assistant system.

It combines:

- Custom trained ML models
- FastAPI AI inference service
- Node.js backend integration
- MongoDB storage
- Dynamic specialty mapping
- Flutter mobile application

The AI models perform the predictions, while the backend manages users, doctors, history, and recommendations.
