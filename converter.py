import tensorflow as tf
from tensorflow.keras.models import model_from_json
from pathlib import Path
import numpy as np

ROOT = Path('.')
MODEL_JSON = ROOT / 'RDLINet_trained_weights' / 'RDLINet.json'
MODEL_H5   = ROOT / 'RDLINet_trained_weights' / 'RDLINet.h5'
OUT_DIR = ROOT / 'tflite_models'
OUT_DIR.mkdir(exist_ok=True)

def keras_from_json_h5(json_path=MODEL_JSON, h5_path=MODEL_H5):
    with open(json_path, 'r') as f:
        model_json = f.read()
    model = model_from_json(model_json)
    model.load_weights(str(h5_path))
    return model

def save_as_savedmodel(keras_model, out_dir=OUT_DIR / 'rdlinet_saved'):
    tf.keras.models.save_model(keras_model, str(out_dir), overwrite=True, include_optimizer=False)
    return str(out_dir)

def convert_to_tflite(keras_model, tflite_path=OUT_DIR / 'rdlinet_fp32.tflite'):
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    tflite_model = converter.convert()
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    return str(tflite_path)
