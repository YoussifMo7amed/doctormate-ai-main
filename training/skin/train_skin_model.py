import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import numpy as np
from sklearn.utils import class_weight

# Configuration
DATA_DIR = os.getenv("SKIN_DATASET_PATH", "path/to/skin/dataset")
CSV_PATH = os.path.join(DATA_DIR, "HAM10000_metadata.csv")

# Use absolute paths based on __file__
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "skin_model.keras")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16 # Reduced batch size for safety
EPOCHS = 15

def get_image_path(image_id):
    """Find image path in either part_1 or part_2 folders."""
    path1 = os.path.join(DATA_DIR, "HAM10000_images_part_1", f"{image_id}.jpg")
    path2 = os.path.join(DATA_DIR, "HAM10000_images_part_2", f"{image_id}.jpg")
    
    # Check lowercase folders too just in case
    path1_lower = os.path.join(DATA_DIR, "ham10000_images_part_1", f"{image_id}.jpg")
    path2_lower = os.path.join(DATA_DIR, "ham10000_images_part_2", f"{image_id}.jpg")
    
    if os.path.exists(path1): return path1
    if os.path.exists(path2): return path2
    if os.path.exists(path1_lower): return path1_lower
    if os.path.exists(path2_lower): return path2_lower
    return None

def train():
    print("Loading data...")
    if not os.path.exists(CSV_PATH):
        print(f"ERROR: Metadata not found at {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    
    # Add full path to dataframe
    df['image_path'] = df['image_id'].apply(get_image_path)
    
    # Drop rows where image is not found
    df = df.dropna(subset=['image_path'])
    print(f"Total images found: {len(df)}")
    
    # Prepare data generators
    # NOTE: EfficientNetB0 has internal Rescaling layer. 
    # Do NOT use rescale=1./255 if using tf.keras.applications.EfficientNetB0
    datagen = ImageDataGenerator(
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    print("Preparing generators...")
    train_generator = datagen.flow_from_dataframe(
        dataframe=df,
        x_col="image_path",
        y_col="dx",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training"
    )
    
    val_generator = datagen.flow_from_dataframe(
        dataframe=df,
        x_col="image_path",
        y_col="dx",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation"
    )
    
    num_classes = len(train_generator.class_indices)
    print(f"Found {num_classes} classes: {train_generator.class_indices}")
    
    # Class weights for balancing
    print("Calculating class weights...")
    y_train = train_generator.classes
    unique_classes = np.unique(y_train)
    weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=y_train
    )
    class_weights_dict = dict(zip(unique_classes, weights))
    print(f"Class weights: {class_weights_dict}")

    # Build Model
    print("Building EfficientNetB0 model...")
    # include_top=False means we add our own classification layers
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze base model for initial training
    base_model.trainable = False
    
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(name='gap2d'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax', name='predictions')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Callbacks
    os.makedirs(MODEL_DIR, exist_ok=True)
    checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, mode='max')
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-5)
    
    print("Starting training...")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop, reduce_lr],
        class_weight=class_weights_dict
    )
    
    print(f"Training complete. Best model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()
