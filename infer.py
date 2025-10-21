from tensorflow.keras.models import model_from_json
import numpy as np
from pathlib import Path
import pandas as pd

ROOT = Path('.')
MODEL_JSON = ROOT / 'RDLINet_trained_weights' / 'RDLINet.json'
MODEL_H5   = ROOT / 'RDLINet_trained_weights' / 'RDLINet.h5'
LABELS_XLSX = ROOT / 'Data' / '7class_labels.xlsx'

def load_rdlinet_model(json_path=MODEL_JSON, weights_path=MODEL_H5):
    with open(json_path, 'r') as f:
        model_json = f.read()
    model = model_from_json(model_json)
    model.load_weights(str(weights_path))
    return model

def load_labels(xlsx_path=LABELS_XLSX):
    df = pd.read_excel(xlsx_path, header=None)
    labels = df.iloc[:,0].astype(str).tolist()
    return labels

def predict_from_img_array(model, img_array):
    x = np.expand_dims(img_array, axis=0)
    preds = model.predict(x)
    idx = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds))
    return idx, confidence, preds
