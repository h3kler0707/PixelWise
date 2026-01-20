# PixelWise

An image processing application featuring a FastAPI backend, Streamlit frontend, and OpenCV-based image transformations.

## Features

### Image Transformations
- **Basic Operations**: Grayscale conversion, resize, rotate, flip, crop
- **Enhancements**: Brightness/contrast adjustment, gamma correction, histogram equalization, CLAHE
- **Filtering**: Gaussian blur, median blur, bilateral filtering
- **Edge Detection**: Canny edge detection
- **Color Analysis**: HSV color masking
- **Advanced**: Contour detection and drawing

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd PixelWise
```

2. Create a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. Install dependencies:
```bash
pip install fastapi uvicorn opencv-python numpy pydantic streamlit requests pillow
```

## Usage

### Running the Backend Server

```bash
cd app/backend
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`

- Interactive API docs: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Running the Frontend

In a new terminal:

```bash
cd app/frontend
streamlit run web.py
```

The web interface will open at `http://localhost:8501`

## API Endpoints

### POST /process

Processes an image with specified transformations.

**Request:**
- `file` (UploadFile): Image file (JPG, JPEG, PNG)
- `params_json` (str): JSON string with processing parameters

**Parameters:**
- `operation` (required): The image processing operation to perform

**Optional Parameters (depending on operation):**
- `width`, `height`: For resize operation
- `angle`, `scale`: For rotate operation
- `flip_mode`: For flip operation (horizontal, vertical, both)
- `x1`, `y1`, `x2`, `y2`: For crop operation
- `brightness`, `contrast`: For brightness/contrast adjustment
- `gamma`: For gamma correction
- `kernel_size`: For blur operations
- `threshold1`, `threshold2`: For canny edge detection
- `lower`, `upper`: HSV ranges for color masking

**Response:**
- Processed image as JPEG

## Supported Operations


| grayscale
| resize
| rotate
| flip
| crop
| brightness_contrast
| hist_eq
| clahe
| gamma
| gaussian_blur
| median_blur
| bilateral
| canny
| color_mask
| contours

## Technologies Used

- **FastAPI**: Modern Python web framework for building APIs
- **OpenCV**: Computer vision library for image processing
- **NumPy**: Numerical computing library
- **Pydantic**: Data validation using Python type annotations
- **Streamlit**: Framework for building interactive web apps
- **Pillow**: Python Imaging Library
