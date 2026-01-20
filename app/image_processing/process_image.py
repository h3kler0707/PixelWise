import cv2
import numpy as np


#-----TRANSFORMATIONS--------

def to_grayscale(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_image(img: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(img, (width, height))


def rotate_image(img: np.ndarray, angle: float, scale: float = 1.0) -> np.ndarray:
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    return cv2.warpAffine(img, matrix, (w, h))


def flip_image(img: np.ndarray, mode: str) -> np.ndarray:
    modes = {
        "horizontal": 1,
        "vertical": 0,
        "both": -1
    }
    return cv2.flip(img, modes[mode])


def crop_image(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    return img[y1:y2, x1:x2]


# ---------- IMAGE ENHANCEMENT ----------

def adjust_brightness_contrast(img: np.ndarray, brightness: int = 0, contrast: float = 1.0) -> np.ndarray:
    return cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)


def histogram_equalization(gray_img: np.ndarray) -> np.ndarray:
    return cv2.equalizeHist(gray_img)


def clahe_equalization(gray_img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_img)


def gamma_correction(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)


# ---------- BLURRING NOISE ----------

def gaussian_blur(img: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)


def median_blur(img: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    return cv2.medianBlur(img, kernel_size)


def bilateral_filter(img: np.ndarray, d: int = 9) -> np.ndarray:
    return cv2.bilateralFilter(img, d, 75, 75)


# ---------- EDGE DETECTION ----------

def canny_edge(img: np.ndarray, threshold1: int, threshold2: int) -> np.ndarray:
    gray = to_grayscale(img)
    return cv2.Canny(gray, threshold1, threshold2)

# ---------- COLOR SPACE & MASKING ----------

def bgr_to_hsv(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def color_mask(img: np.ndarray, lower: list, upper: list) -> np.ndarray:
    hsv = bgr_to_hsv(img)
    lower_np = np.array(lower)
    upper_np = np.array(upper)
    return cv2.inRange(hsv, lower_np, upper_np)


# ---------- CONTOURS ----------

def draw_contours(img: np.ndarray) -> np.ndarray:
    gray = to_grayscale(img)
    _, thresh = cv2.threshold(gray, 127, 255, 0)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output = img.copy()
    cv2.drawContours(output, contours, -1, (0, 255, 0), 2)
    return output


# ---------- COMPRESSION ----------

def compress_jpeg(img: np.ndarray, quality: int = 80) -> bytes:
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    success, buffer = cv2.imencode(".jpg", img, encode_param)
    if not success:
        raise ValueError("Image compression failed")
    return buffer.tobytes()