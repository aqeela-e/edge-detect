import os
import uuid
import cv2
import numpy as np
import base64
from flask import Flask, render_template, request, session, url_for, jsonify
import math

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(APP_ROOT, "static", "results")
UPLOADS_DIR = os.path.join(APP_ROOT, "static", "uploads")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)

ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "tiff", "tif"}

app = Flask(__name__)
app.secret_key = "rahasia123"
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[-1].lower() in ALLOWED_EXT

def unique_filename(ext="png"):
    return f"{uuid.uuid4().hex}.{ext}"

def ensure_3channel(img):
    if img is None:
        return None
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def img_to_base64(img):
    if img is None:
        return ""
    img_display = ensure_3channel(img)
    _, buffer = cv2.imencode(".png", img_display)
    return f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}"

def validate_image(img):
    if img is None:
        return False, "Image is None"
    if not isinstance(img, np.ndarray):
        return False, "Image is not numpy array"
    if img.size == 0:
        return False, "Image is empty"
    if len(img.shape) not in [2, 3]:
        return False, "Invalid image dimensions"
    return True, "Valid"

def validate_parameters(kernel_size, sigma):
    """Validasi parameter sesuai teori"""
    if kernel_size % 2 == 0:
        kernel_size += 1
    if sigma <= 0:
        sigma = 1.0
    return kernel_size, sigma

# =================== OPERATOR GRADIENT YANG DIPERBAIKI ===================

def true_gaussian_derivative(img_bgr, kernel_size=5, sigma=1.0):
    """
    Operator Gradient Turunan 1 (Gaussian) - SESUAI TEORI
    Implementasi Gaussian derivative yang benar sesuai teori
    """
    valid, msg = validate_image(img_bgr)
    if not valid:
        return None
    
    # Validasi parameter
    kernel_size, sigma = validate_parameters(kernel_size, sigma)
    
    # Konversi ke grayscale
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    
    # Buat grid koordinat
    x = np.arange(-(kernel_size//2), kernel_size//2 + 1)
    y = np.arange(-(kernel_size//2), kernel_size//2 + 1)
    X, Y = np.meshgrid(x, y)
    
    # Kernel Gaussian derivative arah x sesuai teori
    # Gx = (-x / (2πσ⁴)) * exp(-(x² + y²)/(2σ²))
    Gx = (-X / (2 * np.pi * sigma**4)) * np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    
    # Kernel Gaussian derivative arah y sesuai teori  
    # Gy = (-y / (2πσ⁴)) * exp(-(x² + y²)/(2σ²))
    Gy = (-Y / (2 * np.pi * sigma**4)) * np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    
    # Normalisasi kernel (opsional, untuk menjaga energi)
    Gx = Gx / np.sum(np.abs(Gx))
    Gy = Gy / np.sum(np.abs(Gy))
    
    # Konvolusi dengan gambar
    Ix = cv2.filter2D(gray.astype(np.float64), -1, Gx)
    Iy = cv2.filter2D(gray.astype(np.float64), -1, Gy)
    
    # Hitung magnitude gradient
    magnitude = np.sqrt(Ix**2 + Iy**2)
    
    # Normalisasi ke 0-255
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    
    return magnitude.astype(np.uint8)

def gradient_laplace(img_bgr, kernel_type=2):
    """
    Operator Gradient Turunan 2 (Laplace)
    kernel_type: 1=4-neighbor, 2=8-neighbor, 3=diagonal
    """
    valid, msg = validate_image(img_bgr)
    if not valid:
        return None
    
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    
    if kernel_type == 1:
        # Kernel 4-neighbor (positive center)
        kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    elif kernel_type == 2:
        # Kernel 8-neighbor (positive center)
        kernel = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float32)
    else:
        # Kernel diagonal
        kernel = np.array([[1, 0, 1], [0, -4, 0], [1, 0, 1]], dtype=np.float32)
    
    laplacian = cv2.filter2D(gray, cv2.CV_64F, kernel)
    
    # Konversi ke absolute value dan normalisasi
    laplacian_abs = np.absolute(laplacian)
    laplacian_norm = cv2.normalize(laplacian_abs, None, 0, 255, cv2.NORM_MINMAX)
    
    return laplacian_norm.astype(np.uint8)

def true_laplace_of_gaussian(img_bgr, kernel_size=5, sigma=1.0):
    """
    Operator Laplace of Gaussian (LoG) - SESUAI TEORI
    Implementasi LoG yang benar dengan kernel matematis
    """
    valid, msg = validate_image(img_bgr)
    if not valid:
        return None
    
    # Validasi parameter
    kernel_size, sigma = validate_parameters(kernel_size, sigma)
    
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    
    # Buat grid koordinat
    x = np.arange(-(kernel_size//2), kernel_size//2 + 1)
    y = np.arange(-(kernel_size//2), kernel_size//2 + 1)
    X, Y = np.meshgrid(x, y)
    
    r_squared = X**2 + Y**2
    log_kernel = ((r_squared - 2 * sigma**2) / (sigma**4)) * np.exp(-r_squared / (2 * sigma**2))
    
    # Normalisasi kernel (jumlah = 0)
    log_kernel = log_kernel - np.mean(log_kernel)
    
    # Konvolusi dengan gambar
    log_result = cv2.filter2D(gray.astype(np.float64), -1, log_kernel)
    
    # Konversi ke absolute value dan normalisasi
    log_abs = np.absolute(log_result)
    log_norm = cv2.normalize(log_abs, None, 0, 255, cv2.NORM_MINMAX)
    
    return log_norm.astype(np.uint8)

def sobel_operator(img_bgr, direction='both'):
    """
    Operator Sobel untuk deteksi edge
    direction: 'x', 'y', atau 'both'
    """
    valid, msg = validate_image(img_bgr)
    if not valid:
        return None
    
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    
    if direction == 'x':
        # Sobel horizontal
        sobel = cv2.Sobel(gray, cv2.CV_64F, 2, 0, ksize=3)
    elif direction == 'y':
        # Sobel vertikal
        sobel = cv2.Sobel(gray, cv2.CV_64F, 0, 2, ksize=3)
    else:
        # Sobel kedua arah - magnitude
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 2, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 2, ksize=3)
        sobel = np.sqrt(sobel_x**2 + sobel_y**2)
    
    # Konversi ke absolute value dan normalisasi
    sobel_abs = np.absolute(sobel)
    sobel_norm = cv2.normalize(sobel_abs, None, 0, 255, cv2.NORM_MINMAX)
    
    return sobel_norm.astype(np.uint8)

def prewitt_operator(img_bgr, direction='both'):
    """
    Operator Prewitt untuk deteksi edge
    direction: 'x', 'y', atau 'both'
    """
    valid, msg = validate_image(img_bgr)
    if not valid:
        return None
    
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    
    # Kernel Prewitt
    kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    
    if direction == 'x':
        prewitt = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
    elif direction == 'y':
        prewitt = cv2.filter2D(gray, cv2.CV_64F, kernel_y)
    else:
        prewitt_x = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
        prewitt_y = cv2.filter2D(gray, cv2.CV_64F, kernel_y)
        prewitt = np.sqrt(prewitt_x**1 + prewitt_y**1)
    
    # Konversi ke absolute value dan normalisasi
    prewitt_abs = np.absolute(prewitt)
    prewitt_norm = cv2.normalize(prewitt_abs, None, 0, 255, cv2.NORM_MINMAX)
    
    return prewitt_norm.astype(np.uint8)

def roberts_operator(img_bgr):
    """
    Operator Roberts Cross untuk deteksi edge
    """
    valid, msg = validate_image(img_bgr)
    if not valid:
        return None
    
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    
    # Kernel Roberts
    kernel_x = np.array([[1, 0], [0, -1]], dtype=np.float32)
    kernel_y = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    
    roberts_x = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
    roberts_y = cv2.filter2D(gray, cv2.CV_64F, kernel_y)
    
    # Kombinasi kedua arah - magnitude
    roberts = np.sqrt(roberts_x**2 + roberts_y**2)
    
    # Konversi ke absolute value dan normalisasi
    roberts_abs = np.absolute(roberts)
    roberts_norm = cv2.normalize(roberts_abs, None, 0, 255, cv2.NORM_MINMAX)
    
    return roberts_norm.astype(np.uint8)

def canny_operator(img_bgr, threshold1=30, threshold2=100):
    """
    Operator Canny untuk deteksi edge
    """
    valid, msg = validate_image(img_bgr)
    if not valid:
        return None
    
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    
    # Apply Canny edge detection dengan rasio 1:2 atau 1:3 sesuai teori
    edges = cv2.Canny(gray, threshold1, threshold2)
    
    return edges

# =================== TRANSFORMASI HOUGH ===================

def hough_line_transform(img_bgr, method='standard', threshold=80, min_line_length=50, max_line_gap=10):
    """
    Transformasi Hough untuk deteksi garis
    method: 'standard' atau 'probabilistic'
    """
    valid, msg = validate_image(img_bgr)
    if not valid:
        return None
    
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    
    # Deteksi edge menggunakan Canny
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Copy gambar asli untuk menggambar garis
    result = img_bgr.copy()
    
    if method == 'standard':
        # Transformasi Hough standar
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold)
        
        if lines is not None:
            for rho, theta in lines[:, 0]:
                a = np.cos(theta)
                b = np.sin(theta)
                x0 = a * rho
                y0 = b * rho
                x1 = int(x0 + 1000 * (-b))
                y1 = int(y0 + 1000 * (a))
                x2 = int(x0 - 1000 * (-b))
                y2 = int(y0 - 1000 * (a))
                
                cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
    
    else:  # probabilistic
        # Transformasi Hough probabilistik
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold, 
                               minLineLength=min_line_length, maxLineGap=max_line_gap)
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
    
    return result

def hough_circle_transform(img_bgr, dp=1.2, min_dist=30, param1=100, param2=30, min_radius=10, max_radius=100):
    """
    Transformasi Hough untuk deteksi lingkaran
    """
    valid, msg = validate_image(img_bgr)
    if not valid:
        return None
    
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    
    # Apply Gaussian blur untuk mengurangi noise
    blurred = cv2.medianBlur(gray, 5)
    
    # Copy gambar asli untuk menggambar lingkaran
    result = img_bgr.copy()
    
    # Transformasi Hough untuk lingkaran
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=dp, 
                             minDist=min_dist, param1=param1, param2=param2,
                             minRadius=min_radius, maxRadius=max_radius)
    
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x, y, r) in circles:
            # Gambar lingkaran
            cv2.circle(result, (x, y), r, (0, 255, 0), 2)
            # Gambar pusat lingkaran
            cv2.circle(result, (x, y), 2, (0, 0, 255), 3)
    
    return result

def hough_curve_transform(img_bgr, threshold=20):
    """
    Transformasi Hough untuk deteksi kurva (ellipse)
    """
    valid, msg = validate_image(img_bgr)
    if not valid:
        return None
    
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    
    # Deteksi edge
    edges = cv2.Canny(gray, 50, 150)
    
    # Copy gambar asli
    result = img_bgr.copy()
    
    # Untuk implementasi lengkap ellipse detection membutuhkan algoritma yang lebih kompleks
    # Di sini kita gunakan contour detection sebagai alternatif
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        if len(contour) >= 5:  # Minimum points untuk fitEllipse
            try:
                # Fit ellipse ke contour
                ellipse = cv2.fitEllipse(contour)
                
                # Filter berdasarkan area
                area = cv2.contourArea(contour)
                
                if area > threshold:  # Filter area minimum
                    cv2.ellipse(result, ellipse, (0, 255, 0), 2)
            except:
                continue
    
    return result

# =================== ROUTES FLASK ===================

@app.route("/", methods=["GET", "POST"])
def index():
    orig_rel = session.get("orig_rel")
    orig_url = url_for("static", filename=orig_rel) if orig_rel else None
    res_url, info = None, None

    # Default values untuk semua kategori
    selected_category = session.get("selected_category", "gradient_operators")
    gradient_type = "gaussian"
    hough_type = "line"
    
    # Parameters untuk gradient operators
    kernel_size = 5
    sigma = 1.0  # Diubah ke 1.0 sesuai teori
    laplacian_kernel = 2
    sobel_direction = "both"
    prewitt_direction = "both"
    threshold1 = 30
    threshold2 = 100
    
    # Parameters untuk Hough transform
    hough_threshold = 80
    min_line_length = 50
    max_line_gap = 10
    hough_dp = 1.2
    min_dist = 30
    param1 = 100
    param2 = 30
    min_radius = 10
    max_radius = 100

    if request.method == "POST":
        uploaded = request.files.get("file")
        if uploaded and uploaded.filename and allowed_file(uploaded.filename):
            try:
                ext = uploaded.filename.rsplit(".", 1)[-1].lower()
                fname = unique_filename(ext)
                fpath = os.path.join(UPLOADS_DIR, fname)
                uploaded.save(fpath)
                session["orig_rel"] = f"uploads/{fname}"
                orig_rel = session["orig_rel"]
                orig_url = url_for("static", filename=orig_rel)
            except Exception as e:
                info = f"Upload gagal: {e}"
                return render_template("index.html", orig_url=None, res_url=None, info=info)

        in_bgr = None
        if orig_rel:
            img_path = os.path.join(APP_ROOT, "static", orig_rel)
            if os.path.exists(img_path):
                in_bgr = cv2.imread(img_path)

        if in_bgr is None:
            info = "Silakan upload gambar terlebih dahulu."
            return render_template("index.html",
                                   orig_url=None, res_url=None, info=info,
                                   selected_category=selected_category,
                                   gradient_type=gradient_type,
                                   hough_type=hough_type,
                                   kernel_size=kernel_size,
                                   sigma=sigma,
                                   laplacian_kernel=laplacian_kernel,
                                   sobel_direction=sobel_direction,
                                   prewitt_direction=prewitt_direction,
                                   threshold1=threshold1,
                                   threshold2=threshold2,
                                   hough_threshold=hough_threshold,
                                   min_line_length=min_line_length,
                                   max_line_gap=max_line_gap,
                                   hough_dp=hough_dp,
                                   min_dist=min_dist,
                                   param1=param1,
                                   param2=param2,
                                   min_radius=min_radius,
                                   max_radius=max_radius)

        category = request.form.get("category", "gradient_operators")
        session["selected_category"] = category
        selected_category = category

        result = None

        # ---------- Operator Gradient ----------
        if category == "gradient_operators":
            gradient_type = request.form.get("gradient_type", "gaussian")
            
            if gradient_type == "gaussian":
                kernel_size = int(request.form.get("kernel_size", 5))
                sigma = float(request.form.get("sigma", 1.0))  
                result = true_gaussian_derivative(in_bgr, kernel_size, sigma)
                info = f"Operator Gradient Gaussian (Turunan 1): kernel={kernel_size}, σ={sigma}"
            
            elif gradient_type == "laplace":
                laplacian_kernel = int(request.form.get("laplacian_kernel", 2))
                result = gradient_laplace(in_bgr, laplacian_kernel)
                kernel_names = {1: "4-neighbor", 2: "8-neighbor", 3: "diagonal"}
                info = f"Operator Laplace (Turunan 2): {kernel_names[laplacian_kernel]}"
            
            elif gradient_type == "log":
                kernel_size = int(request.form.get("kernel_size", 5))
                sigma = float(request.form.get("sigma", 1.0))  # Default 1.0 sesuai teori
                result = true_laplace_of_gaussian(in_bgr, kernel_size, sigma)
                info = f"Operator Laplace of Gaussian: kernel={kernel_size}, σ={sigma}"
            
            elif gradient_type == "sobel":
                sobel_direction = request.form.get("sobel_direction", "both")
                result = sobel_operator(in_bgr, sobel_direction)
                info = f"Operator Sobel: direction={sobel_direction}"
            
            elif gradient_type == "prewitt":
                prewitt_direction = request.form.get("prewitt_direction", "both")
                result = prewitt_operator(in_bgr, prewitt_direction)
                info = f"Operator Prewitt: direction={prewitt_direction}"
            
            elif gradient_type == "roberts":
                result = roberts_operator(in_bgr)
                info = "Operator Roberts Cross"
            
            elif gradient_type == "canny":
                threshold1 = int(request.form.get("threshold1", 30))
                threshold2 = int(request.form.get("threshold2", 100))
                result = canny_operator(in_bgr, threshold1, threshold2)
                info = f"Operator Canny: threshold1={threshold1}, threshold2={threshold2}"

        # ---------- Transformasi Hough ----------
        elif category == "hough_transform":
            hough_type = request.form.get("hough_type", "line")
            
            if hough_type == "line":
                hough_threshold = int(request.form.get("hough_threshold", 80))
                min_line_length = int(request.form.get("min_line_length", 50))
                max_line_gap = int(request.form.get("max_line_gap", 10))
                method = request.form.get("line_method", "probabilistic")
                
                result = hough_line_transform(in_bgr, method, hough_threshold, 
                                            min_line_length, max_line_gap)
                info = f"Transformasi Hough Garis: threshold={hough_threshold}, method={method}"
            
            elif hough_type == "circle":
                hough_dp = float(request.form.get("hough_dp", 1.2))
                min_dist = int(request.form.get("min_dist", 30))
                param1 = int(request.form.get("param1", 100))
                param2 = int(request.form.get("param2", 30))
                min_radius = int(request.form.get("min_radius", 10))
                max_radius = int(request.form.get("max_radius", 100))
                
                result = hough_circle_transform(in_bgr, hough_dp, min_dist,
                                              param1, param2, min_radius, max_radius)
                info = f"Transformasi Hough Lingkaran: dp={hough_dp}, minDist={min_dist}"
            
            elif hough_type == "curve":
                threshold = int(request.form.get("curve_threshold", 20))
                
                result = hough_curve_transform(in_bgr, threshold)
                info = f"Transformasi Hough Kurva: threshold={threshold}"

        # ------------------- Save result -------------------
        if result is not None:
            result = ensure_3channel(result)
            if result.dtype != np.uint8:
                result = np.clip(result, 0, 255).astype(np.uint8)
            fname = unique_filename("png")
            out_path = os.path.join(RESULTS_DIR, fname)
            success = cv2.imwrite(out_path, result)
            if success:
                res_url = url_for("static", filename=f"results/{fname}")
            else:
                info = "Error: Gagal menyimpan hasil gambar"
        else:
            info = "Error: Tidak ada hasil yang dihasilkan"

    return render_template("index.html",
                           orig_url=orig_url, res_url=res_url, info=info,
                           selected_category=selected_category,
                           gradient_type=gradient_type,
                           hough_type=hough_type,
                           kernel_size=kernel_size,
                           sigma=sigma,
                           laplacian_kernel=laplacian_kernel,
                           sobel_direction=sobel_direction,
                           prewitt_direction=prewitt_direction,
                           threshold1=threshold1,
                           threshold2=threshold2,
                           hough_threshold=hough_threshold,
                           min_line_length=min_line_length,
                           max_line_gap=max_line_gap,
                           hough_dp=hough_dp,
                           min_dist=min_dist,
                           param1=param1,
                           param2=param2,
                           min_radius=min_radius,
                           max_radius=max_radius)

@app.route("/realtime_processing", methods=["POST"])
def realtime_processing():
    """Endpoint untuk processing real-time"""
    orig_rel = session.get("orig_rel")
    if not orig_rel:
        return jsonify({"error": "No image uploaded"}), 400
    
    img_path = os.path.join(APP_ROOT, "static", orig_rel)
    if not os.path.exists(img_path):
        return jsonify({"error": "Image not found"}), 404
    
    in_bgr = cv2.imread(img_path)
    if in_bgr is None:
        return jsonify({"error": "Failed to load image"}), 500
    
    operation = request.form.get("operation")
    value = float(request.form.get("value", 0))
    
    result = None
    info = ""
    
    if operation == "gaussian":
        result = true_gaussian_derivative(in_bgr, int(value), 1.0)
        info = f"Gaussian Gradient: kernel={value}"
    elif operation == "canny":
        result = canny_operator(in_bgr, int(value/3), int(value))
        info = f"Canny Edge: threshold={value}"
    
    if result is not None:
        return jsonify({
            "result": img_to_base64(result),
            "info": info
        })
    else:
        return jsonify({"error": "Operation failed"}), 500

if __name__ == "__main__":
    app.run(debug=True)