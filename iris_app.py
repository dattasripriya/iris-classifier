"""
Iris Flower Classification — Step 2: Deploy (Flask API)
========================================================
Run: python iris_app.py
Open: http://localhost:5000
"""

from flask import Flask, request, jsonify
import pickle
import numpy as np
import os
import subprocess
import sys

app = Flask(__name__)

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(BASE_DIR, 'iris_model.pkl')
SCALER_PATH   = os.path.join(BASE_DIR, 'iris_scaler.pkl')
CLASSES_PATH  = os.path.join(BASE_DIR, 'iris_classes.pkl')

if not os.path.exists(MODEL_PATH):
    print("Model not found — training now...")
    subprocess.run([sys.executable, os.path.join(BASE_DIR, 'iris_build.py')], check=True)

with open(MODEL_PATH,   'rb') as f: model   = pickle.load(f)
with open(SCALER_PATH,  'rb') as f: scaler  = pickle.load(f)
with open(CLASSES_PATH, 'rb') as f: classes = pickle.load(f)
print("Model loaded!")

SPECIES_INFO = {
    'setosa': {
        'color': '#4ade80',
        'bg': '#f0fdf4',
        'border': '#bbf7d0',
        'desc': 'Small flowers with very small petals. Easily distinguishable from the other two species.',
        'ranges': 'Petal length: 1–2cm · Petal width: 0.1–0.6cm'
    },
    'versicolor': {
        'color': '#60a5fa',
        'bg': '#eff6ff',
        'border': '#bfdbfe',
        'desc': 'Medium-sized flowers. Overlaps with virginica — harder to classify.',
        'ranges': 'Petal length: 3–5cm · Petal width: 1–1.8cm'
    },
    'virginica': {
        'color': '#c084fc',
        'bg': '#faf5ff',
        'border': '#e9d5ff',
        'desc': 'Largest flowers with the longest petals. Sometimes confused with versicolor.',
        'ranges': 'Petal length: 4.5–7cm · Petal width: 1.4–2.5cm'
    }
}

@app.route('/')
def home():
    return HTML, 200, {'Content-Type': 'text/html'}

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided'}), 400
    try:
        features = np.array([[
            float(data['sepal_length']),
            float(data['sepal_width']),
            float(data['petal_length']),
            float(data['petal_width'])
        ]])
        scaled   = scaler.transform(features)
        pred     = model.predict(scaled)[0]
        proba    = model.predict_proba(scaled)[0]
        species  = classes[pred]
        info     = SPECIES_INFO[species]
        return jsonify({
            'species'    : species,
            'confidence' : round(float(proba[pred]) * 100, 1),
            'probabilities': {
                classes[i]: round(float(p) * 100, 1)
                for i, p in enumerate(proba)
            },
            'color'  : info['color'],
            'bg'     : info['bg'],
            'border' : info['border'],
            'desc'   : info['desc'],
            'ranges' : info['ranges'],
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health')
def health():
    return jsonify({'status': 'ok'})

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Iris Classifier</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#fafaf7;min-height:100vh;padding:2rem;color:#1a1a1a}
.wrap{max-width:640px;margin:0 auto}
h1{font-size:24px;font-weight:600;margin-bottom:4px}
.sub{font-size:14px;color:#666;margin-bottom:2rem}
.card{background:#fff;border:1px solid #e5e5e0;border-radius:14px;padding:1.5rem;margin-bottom:1rem}
.section-title{font-size:13px;font-weight:500;color:#888;text-transform:uppercase;letter-spacing:.05em;margin-bottom:1rem}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1.2rem}
@media(max-width:480px){.grid{grid-template-columns:1fr}}
.field label{font-size:12px;color:#555;display:block;margin-bottom:5px;font-weight:500}
.field input{width:100%;padding:10px 12px;border:1px solid #ddd;border-radius:8px;font-size:14px;color:#1a1a1a;outline:none;background:#fafaf8;transition:border .2s}
.field input:focus{border-color:#6366f1}
.field .hint{font-size:11px;color:#bbb;margin-top:3px}
.slider-val{font-size:13px;font-weight:500;color:#6366f1;float:right}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:1.2rem}
.preset{font-size:12px;padding:5px 14px;border-radius:20px;border:1px solid #ddd;background:#fafaf8;cursor:pointer;color:#555;transition:all .15s}
.preset.setosa:hover{background:#f0fdf4;border-color:#4ade80;color:#166534}
.preset.versicolor:hover{background:#eff6ff;border-color:#60a5fa;color:#1e40af}
.preset.virginica:hover{background:#faf5ff;border-color:#c084fc;color:#6b21a8}
.btn{width:100%;padding:13px;background:#6366f1;color:#fff;border:none;border-radius:10px;font-size:15px;font-weight:500;cursor:pointer;margin-top:.5rem;transition:background .2s}
.btn:hover{background:#4f46e5}
.btn:disabled{background:#ccc;cursor:not-allowed}
.loading{text-align:center;color:#888;font-size:14px;padding:1rem;display:none}
.error{color:#dc2626;font-size:13px;padding:.75rem;background:#fef2f2;border:1px solid #fecaca;border-radius:8px;margin-top:1rem;display:none}
.result{margin-top:1.5rem;border-radius:12px;padding:1.5rem;display:none}
.result-name{font-size:28px;font-weight:700;text-transform:capitalize;margin-bottom:4px}
.result-conf{font-size:14px;color:#666;margin-bottom:1rem}
.result-desc{font-size:13px;color:#555;margin-bottom:4px;line-height:1.6}
.result-range{font-size:12px;color:#888;margin-bottom:1.2rem}
.prob-section{margin-top:1rem;border-top:1px solid rgba(0,0,0,.06);padding-top:1rem}
.prob-title{font-size:12px;color:#888;text-transform:uppercase;letter-spacing:.04em;margin-bottom:8px}
.prob-row{display:flex;align-items:center;gap:10px;margin-bottom:8px}
.prob-label{font-size:13px;text-transform:capitalize;width:90px;flex-shrink:0}
.prob-track{flex:1;height:8px;background:#f0f0ee;border-radius:99px;overflow:hidden}
.prob-fill{height:100%;border-radius:99px;transition:width .7s ease}
.prob-pct{font-size:12px;color:#888;width:38px;text-align:right;flex-shrink:0}
</style>
</head>
<body>
<div class="wrap">
  <h1>Iris Flower Classifier</h1>
  <p class="sub">KNN + SVM · Built-in Iris dataset · 3 species · 96–100% accuracy</p>

  <div class="card">
    <div class="section-title">Load a preset</div>
    <div class="presets">
      <button class="preset setosa"     onclick="loadPreset('setosa')">Setosa</button>
      <button class="preset versicolor" onclick="loadPreset('versicolor')">Versicolor</button>
      <button class="preset virginica"  onclick="loadPreset('virginica')">Virginica</button>
    </div>

    <div class="section-title">Or enter measurements manually</div>
    <div class="grid">
      <div class="field">
        <label>Sepal length (cm) <span class="slider-val" id="sl-val">5.1</span></label>
        <input type="range" id="sepal_length" min="4.0" max="8.0" step="0.1" value="5.1"
               oninput="document.getElementById('sl-val').textContent=this.value"/>
        <div class="hint">Range: 4.3 – 7.9 cm</div>
      </div>
      <div class="field">
        <label>Sepal width (cm) <span class="slider-val" id="sw-val">3.5</span></label>
        <input type="range" id="sepal_width" min="2.0" max="4.5" step="0.1" value="3.5"
               oninput="document.getElementById('sw-val').textContent=this.value"/>
        <div class="hint">Range: 2.0 – 4.4 cm</div>
      </div>
      <div class="field">
        <label>Petal length (cm) <span class="slider-val" id="pl-val">1.4</span></label>
        <input type="range" id="petal_length" min="1.0" max="7.0" step="0.1" value="1.4"
               oninput="document.getElementById('pl-val').textContent=this.value"/>
        <div class="hint">Range: 1.0 – 6.9 cm</div>
      </div>
      <div class="field">
        <label>Petal width (cm) <span class="slider-val" id="pw-val">0.2</span></label>
        <input type="range" id="petal_width" min="0.1" max="2.5" step="0.1" value="0.2"
               oninput="document.getElementById('pw-val').textContent=this.value"/>
        <div class="hint">Range: 0.1 – 2.5 cm</div>
      </div>
    </div>

    <button class="btn" onclick="classify()">Classify flower</button>
    <div class="loading" id="loading">Classifying...</div>
    <div class="error"   id="error"></div>

    <div class="result" id="result">
      <div class="result-name"  id="result-name"></div>
      <div class="result-conf"  id="result-conf"></div>
      <div class="result-desc"  id="result-desc"></div>
      <div class="result-range" id="result-range"></div>
      <div class="prob-section">
        <div class="prob-title">All species probabilities</div>
        <div id="prob-bars"></div>
      </div>
    </div>
  </div>
</div>

<script>
const COLORS = {setosa:'#4ade80', versicolor:'#60a5fa', virginica:'#c084fc'};
const presets = {
  setosa    : {sepal_length:5.1, sepal_width:3.5, petal_length:1.4, petal_width:0.2},
  versicolor: {sepal_length:6.0, sepal_width:2.7, petal_length:5.1, petal_width:1.6},
  virginica : {sepal_length:6.3, sepal_width:3.3, petal_length:6.0, petal_width:2.5},
};

function loadPreset(key) {
  const p = presets[key];
  document.getElementById('sepal_length').value = p.sepal_length;
  document.getElementById('sepal_width').value  = p.sepal_width;
  document.getElementById('petal_length').value = p.petal_length;
  document.getElementById('petal_width').value  = p.petal_width;
  document.getElementById('sl-val').textContent = p.sepal_length;
  document.getElementById('sw-val').textContent = p.sepal_width;
  document.getElementById('pl-val').textContent = p.petal_length;
  document.getElementById('pw-val').textContent = p.petal_width;
  document.getElementById('result').style.display = 'none';
  document.getElementById('error').style.display  = 'none';
}

async function classify() {
  const data = {
    sepal_length: parseFloat(document.getElementById('sepal_length').value),
    sepal_width : parseFloat(document.getElementById('sepal_width').value),
    petal_length: parseFloat(document.getElementById('petal_length').value),
    petal_width : parseFloat(document.getElementById('petal_width').value),
  };

  document.getElementById('loading').style.display = 'block';
  document.getElementById('result').style.display  = 'none';
  document.getElementById('error').style.display   = 'none';
  document.querySelector('.btn').disabled = true;

  try {
    const r = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(data)
    });
    const d = await r.json();
    if (!r.ok) { showError(d.error); return; }
    showResult(d);
  } catch(e) {
    showError('Could not connect to server.');
  } finally {
    document.getElementById('loading').style.display = 'none';
    document.querySelector('.btn').disabled = false;
  }
}

function showResult(d) {
  const box = document.getElementById('result');
  box.style.background = d.bg;
  box.style.border     = '1px solid ' + d.border;

  document.getElementById('result-name').style.color = d.color;
  document.getElementById('result-name').textContent = 'Iris ' + d.species;
  document.getElementById('result-conf').textContent = 'Confidence: ' + d.confidence + '%';
  document.getElementById('result-desc').textContent = d.desc;
  document.getElementById('result-range').textContent = d.ranges;

  const probsHtml = Object.entries(d.probabilities).map(([name, pct]) => `
    <div class="prob-row">
      <span class="prob-label">${name}</span>
      <div class="prob-track">
        <div class="prob-fill" style="width:${pct}%;background:${COLORS[name]||'#aaa'}"></div>
      </div>
      <span class="prob-pct">${pct}%</span>
    </div>`).join('');
  document.getElementById('prob-bars').innerHTML = probsHtml;
  box.style.display = 'block';
}

function showError(msg) {
  const el = document.getElementById('error');
  el.textContent = msg;
  el.style.display = 'block';
}
</script>
</body>
</html>"""

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting Iris Classifier at http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
