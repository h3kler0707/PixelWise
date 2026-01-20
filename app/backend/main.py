from fastapi import FastAPI, UploadFile, File, Form,HTTPException
from fastapi.responses import Response
import cv2
import numpy as np
import json
from schema.image_input import ImageProcessParams
import image_processing.process_image as ops

app = FastAPI(title="Image Processing API")

@app.post("/process")
async def process_image(
    file: UploadFile = File(...),
    params_json: str = Form(...)
):
    try:
        params = ImageProcessParams(**json.loads(params_json))
    except Exception as e:
        raise HTTPException(400, f"Invalid params: {e}")

    contents = await file.read()
    img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid image")

    op = params.operation

    if op == "grayscale":
        result = ops.to_grayscale(img)
    elif op == "resize":
        result = ops.resize_image(img, params.width, params.height)
    elif op == "rotate":
        result = ops.rotate_image(img, params.angle, params.scale)
    elif op == "flip":
        result = ops.flip_image(img, params.flip_mode)
    elif op == "crop":
        result = ops.crop_image(img, params.x1, params.y1, params.x2, params.y2)
    elif op == "brightness_contrast":
        result = ops.adjust_brightness_contrast(img, params.brightness, params.contrast)
    elif op == "hist_eq":
        result = ops.histogram_equalization(ops.to_grayscale(img))
    elif op == "clahe":
        result = ops.clahe_equalization(ops.to_grayscale(img))
    elif op == "gamma":
        result = ops.gamma_correction(img, params.gamma)
    elif op == "gaussian_blur":
        result = ops.gaussian_blur(img, params.kernel_size)
    elif op == "median_blur":
        result = ops.median_blur(img, params.kernel_size)
    elif op == "bilateral":
        result = ops.bilateral_filter(img)
    elif op == "canny":
        result = ops.canny_edge(img, params.threshold1, params.threshold2)
    elif op == "color_mask":
        result = ops.color_mask(img, params.lower, params.upper)
    elif op == "contours":
        result = ops.draw_contours(img)
    else:
        result = img

    if result.ndim == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    _, buffer = cv2.imencode(".jpg", result)
    return Response(buffer.tobytes(), media_type="image/jpeg")
