import streamlit as st
import requests, json, io
from PIL import Image

API_URL = "http://127.0.0.1:8000/process"

st.title("🖼️ Image Processing App")

file = st.file_uploader("Upload Image", ["jpg","jpeg","png"])
operation = st.selectbox("Operation", [
    "grayscale","resize","rotate","flip","crop",
    "brightness_contrast","hist_eq","clahe","gamma",
    "gaussian_blur","median_blur","bilateral",
    "canny","color_mask","contours"
])

params = {"operation": operation}

if operation == "resize":
    params["width"] = st.number_input("Width", 1, 5000, 300)
    params["height"] = st.number_input("Height", 1, 5000, 300)
elif operation == "rotate":
    params["angle"] = st.slider("Angle", -180.0, 180.0, 0.0)
    params["scale"] = st.slider("Scale", 0.1, 3.0, 1.0)
elif operation == "flip":
    params["flip_mode"] = st.selectbox("Mode", ["horizontal","vertical","both"])
elif operation == "gamma":
    params["gamma"] = st.slider("Gamma", 0.1, 3.0, 1.0)
elif operation in ["gaussian_blur","median_blur"]:
    params["kernel_size"] = st.slider("Kernel", 1, 31, 5, step=2)
elif operation == "canny":
    params["threshold1"] = st.slider("T1", 0, 255, 100)
    params["threshold2"] = st.slider("T2", 0, 255, 200)
elif operation == "color_mask":
    params["lower"] = [st.slider("H low",0,179,0),
                       st.slider("S low",0,255,0),
                       st.slider("V low",0,255,0)]
    params["upper"] = [st.slider("H high",0,179,179),
                       st.slider("S high",0,255,255),
                       st.slider("V high",0,255,255)]

if file and st.button("Process"):
    files = {
        "file": (file.name, file.getvalue(), file.type)
    }
    data = {"params_json": json.dumps(params)}

    r = requests.post(API_URL, files=files, data=data)

    if r.status_code == 200:
        st.image(Image.open(io.BytesIO(r.content)))
    else:
        st.error(r.text)
