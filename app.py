#!/usr/bin/env python3
"""
app.py
------
Local web UI for the real-vs-screen detector.

Run:
    pip install flask numpy pillow scikit-learn
    python app.py
Then open http://127.0.0.1:5000 in your browser, drop in an image, and
see the score (0 = real photo, 1 = photo of a screen).

Uses model.json next to this file if present (produced by train.py on
your own real/ and screen/ folders); otherwise falls back to the
heuristic scorer in predict.py.
"""

import io
import os

from flask import Flask, request, jsonify, render_template_string

from predict import score_image
from features import extract_features, FEATURE_NAMES

app = Flask(__name__)

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recapture Scanner</title>
<style>
  :root{
  --bg:#f7f9fc;
  --panel:#ffffff;
  --line:#dbe3ec;
  --text:#1f2937;
  --muted:#6b7280;
  --mono:'IBM Plex Mono','SFMono-Regular',Consolas,monospace;
  --sans:'IBM Plex Sans',system-ui,sans-serif;
  --real:#22c55e;
  --screen:#ef4444;
  --blue:#2563eb;
}
  *{box-sizing:border-box;}
  body{
    margin:0;
    min-height:100vh;
    background:#f4f6fb;
    color:#222;
    font-family:var(--sans);
    display:flex;
    justify-content:center;
    align-items:center;
    padding:40px;
}
  .card{
    width:100%;
    max-width:650px;
    background:white;
    border:none;
    border-radius:16px;
    padding:40px;
    box-shadow:0 10px 35px rgba(0,0,0,.08);
}
  .eyebrow{
    font-family:var(--mono); font-size:12px; letter-spacing:.14em;
    text-transform:uppercase; color:var(--muted); margin:0 0 6px;
  }
  h1{
    font-size:22px; margin:0 0 22px; font-weight:600; letter-spacing:-.01em;
  }
  #drop{
    border:2px dashed #3b82f6;
    border-radius:12px;
    background:#fafcff;
    padding:40px;
    text-align:center;
    cursor:pointer;
    transition:0.2s;

    display:flex;
    flex-direction:column;
    align-items:center;
    justify-content:center;
}
  #drop.drag{
    border-color:#2563eb;
    background:#eff6ff;
}
  #drop p{ margin:8px 0 0; color:var(--muted); font-size:14px; }
  #drop .icon{
    color:#2563eb;
    font-size:20px;
}
  input[type=file]{ display:none; }
  #preview{
    display:none; width:100%; max-height:280px; object-fit:contain;
    border-radius:8px; margin-top:18px; border:1px solid var(--line);
  }
  #result{ margin-top:24px; display:none; }
  .score-row{ display:flex; align-items:baseline; justify-content:space-between; }
  .score-num{ font-family:var(--mono); font-size:44px; font-weight:600; }
  .verdict{ font-family:var(--mono); font-size:13px; letter-spacing:.08em; text-transform:uppercase; padding:4px 10px; border-radius:20px; }
  .verdict.real{ color:var(--real); background:rgba(79,214,140,.12); }
  .verdict.screen{ color:var(--screen); background:rgba(239,106,90,.12); }
  .bar{ height:6px; border-radius:3px; background:var(--line); margin-top:14px; position:relative; overflow:hidden; }
  .bar-fill{ position:absolute; inset:0; width:0%; border-radius:3px; transition:width .4s ease; }
  .scale{ display:flex; justify-content:space-between; font-family:var(--mono); font-size:11px; color:var(--muted); margin-top:6px; }
  #err{ display:none; margin-top:16px; font-family:var(--mono); font-size:13px; color:var(--screen); }
  .modelnote{ margin-top:22px; font-family:var(--mono); font-size:11px; color:var(--muted); }
 }
  .spinner{ display:none; font-family:var(--mono); font-size:13px; color:var(--muted); margin-top:18px; }
</style>
</head>
<body>
  <div class="card">
    <p class="eyebrow">recapture scanner</p>
    <h1>Real photo, or photo of a screen?</h1>

    <div id="drop">
      <button style="
background:#2563eb;
color:white;
border:none;
padding:12px 24px;
border-radius:8px;
font-size:15px;
cursor:pointer;
  margin:0 auto;">
Choose Image
</button>

<p style="margin-top:18px;
color:#6b7280;
    text-align:center;">
 Select the image to check
</p>
<input type="file" id="file" accept="image/*">
</div>

    <img id="preview" alt="preview">
    <div class="spinner" id="spinner">analyzing...</div>
    <div id="err"></div>

    <div id="result">
      <div class="score-row">
        <span class="score-num" id="scoreNum">0.00</span>
        <span class="verdict" id="verdict">—</span>
      </div>
      <div class="bar"><div class="bar-fill" id="barFill"></div></div>
      <div class="scale"><span>0.0 real</span><span>1.0 screen</span></div>

      

  </div>

<script>
const drop = document.getElementById('drop');
const fileInput = document.getElementById('file');
const preview = document.getElementById('preview');
const resultBox = document.getElementById('result');
const scoreNum = document.getElementById('scoreNum');
const verdict = document.getElementById('verdict');
const barFill = document.getElementById('barFill');
const err = document.getElementById('err');
const spinner = document.getElementById('spinner');

const featTable = document.getElementById('featTable');

drop.addEventListener('click', () => fileInput.click());
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('drag'); });
drop.addEventListener('dragleave', () => drop.classList.remove('drag'));
drop.addEventListener('drop', e => {
  e.preventDefault();
  drop.classList.remove('drag');
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  err.style.display = 'none';
  resultBox.style.display = 'none';
  preview.src = URL.createObjectURL(file);
  preview.style.display = 'block';
  spinner.style.display = 'block';

  const fd = new FormData();
  fd.append('image', file);

  fetch('/predict', { method: 'POST', body: fd })
    .then(r => r.json())
    .then(data => {
      spinner.style.display = 'none';
      if (data.error) {
        err.textContent = data.error;
        err.style.display = 'block';
        return;
      }
      const s = data.score;
      scoreNum.textContent = s.toFixed(4);
      barFill.style.width = (s * 100).toFixed(1) + '%';
      if (s >= 0.5) {
        verdict.textContent = 'screen';
        verdict.className = 'verdict screen';
        barFill.style.background = 'var(--screen)';
      } else {
        verdict.textContent = 'real';
        verdict.className = 'verdict real';
        barFill.style.background = 'var(--real)';
      }
      
    
      
     
      resultBox.style.display = 'block';
    })
    .catch(e => {
      spinner.style.display = 'none';
      err.textContent = 'Request failed: ' + e;
      err.style.display = 'block';
    });
}
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    f = request.files["image"]
    if f.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    save_path = os.path.join(UPLOAD_DIR, "last_upload" + os.path.splitext(f.filename)[1])
    f.save(save_path)

    try:
        score = score_image(save_path)
        feats = extract_features(save_path)
    except Exception as e:
        return jsonify({"error": f"Could not process image: {e}"}), 400

    return jsonify({
        "score": score,
        "using_trained_model": os.path.exists(
    os.path.join(os.path.dirname(__file__), "model.pkl")
),
        "features": [[name, float(val)] for name, val in zip(FEATURE_NAMES, feats)],
    })


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=True, port=5000)
