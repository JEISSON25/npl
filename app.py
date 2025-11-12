# app.py
import os
from flask import Flask, request, jsonify, send_from_directory, render_template_string
from werkzeug.utils import secure_filename
from utils_extraction import ocr_image_to_lines, extract_from_lines

UPLOAD_FOLDER = "uploads"
ALLOWED_EXT = {"png","jpg","jpeg","tif","tiff"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, static_folder="static", template_folder="static")
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

def allowed_file(filename):
    return "." in filename and filename.rsplit(".",1)[1].lower() in ALLOWED_EXT

@app.route("/")
def index():
    return app.send_static_file("index.html")

@app.route("/api/process", methods=["POST"])
def process():
    if 'file' not in request.files:
        return jsonify({"error":"no file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error":"no selected file"}), 400
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)

        # OCR
        try:
            lines = ocr_image_to_lines(save_path)
            result = extract_from_lines(lines)
            result["ok"] = True
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    else:
        return jsonify({"error":"invalid file type"}), 400

if __name__ == "__main__":
    # Para desarrollo local
    app.run(host="0.0.0.0", port=5000, debug=True)
