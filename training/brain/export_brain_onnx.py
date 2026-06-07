import os
import tensorflow as tf
import tf2onnx


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)


KERAS_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "brain_model.keras"
)


ONNX_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "brain_model.onnx"
)


def export():

    print("Loading model...")
    model = tf.keras.models.load_model(
        KERAS_MODEL_PATH
    )


    print("Building serving model...")

    inputs = tf.keras.Input(
        shape=(224, 224, 3),
        name="input"
    )

    outputs = model(inputs)

    export_model = tf.keras.Model(
        inputs,
        outputs
    )


    print("Exporting ONNX...")

    spec = (
        tf.TensorSpec(
            (None, 224, 224, 3),
            tf.float32,
            name="input"
        ),
    )


    tf2onnx.convert.from_keras(
        export_model,
        input_signature=spec,
        opset=13,
        output_path=ONNX_MODEL_PATH
    )


    print("Saved:")
    print(ONNX_MODEL_PATH)



if __name__ == "__main__":
    export()
