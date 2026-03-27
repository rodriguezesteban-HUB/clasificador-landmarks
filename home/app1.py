"""
LandmarkAI — Backend Flask
Carga el modelo TorchScript exportado (transfer_exported.pt)
y expone un endpoint POST /predict que recibe una imagen
y retorna las top-5 predicciones con sus probabilidades.

Uso:
    python app.py

El servidor corre en http://localhost:5000
"""

import io
import numpy as np
import torch
import torchvision.transforms as T
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

# ── Configuración ─────────────────────────────────────────────────
MODEL_PATH = "transfer_exported.pt"   # debe estar en la misma carpeta
TOP_K      = 5                         # cuántas predicciones retornar
MAX_MB     = 10                        # límite de tamaño de imagen

# ── Transformación idéntica a la del notebook ─────────────────────
# El modelo fue entrenado con imágenes 224×224 normalizadas con
# los valores estándar de ImageNet.
transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    ),
])

# ── Cargar modelo ─────────────────────────────────────────────────
print(f"[LandmarkAI] Cargando modelo desde '{MODEL_PATH}'...")
try:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = torch.jit.load(MODEL_PATH, map_location=device)
    model.eval()
    print(f"[LandmarkAI] Modelo cargado en {device} ✓")
    print(f"[LandmarkAI] Clases disponibles: {len(model.class_names)}")
except Exception as e:
    print(f"[LandmarkAI] ERROR al cargar el modelo: {e}")
    raise SystemExit(1)

# ── App Flask ─────────────────────────────────────────────────────
app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)   # permite peticiones desde el HTML abierto en el browser


@app.route("/")
def index():
    """Sirve el HTML directamente desde la misma carpeta."""
    return app.send_static_file("landmark_classifier.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Recibe una imagen vía multipart/form-data (campo 'image')
    y retorna JSON con las top-K predicciones.

    Respuesta exitosa:
    {
        "predictions": [
            {"name": "Torre Eiffel", "probability": 0.923},
            ...
        ]
    }
    """
    # ── Validar que llega un archivo ──────────────────────────────
    if "image" not in request.files:
        return jsonify({"error": "No se recibió ninguna imagen (campo 'image')."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "El archivo no tiene nombre."}), 400

    # ── Validar tamaño ────────────────────────────────────────────
    file.seek(0, 2)                     # ir al final
    size_mb = file.tell() / (1024 * 1024)
    file.seek(0)                        # volver al inicio
    if size_mb > MAX_MB:
        return jsonify({"error": f"La imagen supera el límite de {MAX_MB} MB."}), 413

    # ── Abrir y preprocesar imagen ────────────────────────────────
    try:
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return jsonify({"error": "No se pudo abrir la imagen. Verifica el formato."}), 400

    try:
        tensor = transform(img).unsqueeze(0).to(device)  # [1, 3, 224, 224]
    except Exception as e:
        return jsonify({"error": f"Error al transformar la imagen: {e}"}), 500

    # ── Inferencia ────────────────────────────────────────────────
    with torch.no_grad():
        output  = model(tensor)                           # logits [1, N]
        softmax = torch.softmax(output, dim=1)            # probabilidades
        softmax_np = softmax.squeeze().cpu().numpy()      # array 1D

    # ── Top-K predicciones ────────────────────────────────────────
    idxs = np.argsort(softmax_np)[::-1][:TOP_K]

    predictions = []
    for idx in idxs:
        predictions.append({
            "name":        model.class_names[idx],
            "probability": float(softmax_np[idx]),
        })

    return jsonify({"predictions": predictions})


@app.route("/classes", methods=["GET"])
def classes():
    """Retorna la lista completa de clases que conoce el modelo."""
    return jsonify({"classes": list(model.class_names)})


@app.route("/health", methods=["GET"])
def health():
    """Endpoint de salud para verificar que el servidor está activo."""
    return jsonify({
        "status":  "ok",
        "device":  str(device),
        "classes": len(model.class_names),
    })


# ── Punto de entrada ──────────────────────────────────────────────
if __name__ == "__main__":
    print("[LandmarkAI] Servidor iniciando en http://localhost:5000")
    print("[LandmarkAI] Abre tu navegador en http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
