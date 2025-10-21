from flask import Flask, render_template, request, jsonify
from respiscope.record import save_wav_bytes
from respiscope.preprocess import wav_to_mel_image_array, save_spec_image
from respiscope.infer import load_rdlinet_model, load_labels, predict_from_img_array
import numpy as np

app = Flask(__name__, template_folder='templates', static_folder='static')
model = None
labels = None

@app.before_first_request
def load_model():
    global model, labels
    model = load_rdlinet_model()
    labels = load_labels()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_audio():
    if 'audio_data' not in request.files:
        return jsonify({'error':'no audio_data part'}), 400
    f = request.files['audio_data']
    wav_bytes = f.read()
    wav_path = save_wav_bytes(wav_bytes)
    img = wav_to_mel_image_array(wav_path)
    idx, conf, raw = predict_from_img_array(model, img)
    resp = {'label': labels[idx], 'confidence': float(conf)}
    return jsonify(resp)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
