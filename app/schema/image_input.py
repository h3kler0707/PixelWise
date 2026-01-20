from pydantic import BaseModel
from typing import Literal, Optional, List

OperationType = Literal[
    "grayscale","resize","rotate","flip","crop",
    "brightness_contrast","hist_eq","clahe","gamma",
    "gaussian_blur","median_blur","bilateral",
    "canny","color_mask","contours"
]

class ImageProcessParams(BaseModel):
    operation: OperationType

    # resize
    width: Optional[int] = None
    height: Optional[int] = None

    # rotate
    angle: float = 0.0
    scale: float = 1.0

    # flip
    flip_mode: Optional[Literal["horizontal","vertical","both"]] = None

    # crop
    x1: Optional[int] = None
    y1: Optional[int] = None
    x2: Optional[int] = None
    y2: Optional[int] = None

    # brightness / contrast
    brightness: int = 0
    contrast: float = 1.0

    # gamma
    gamma: float = 1.0

    # blur
    kernel_size: int = 5

    # canny
    threshold1: int = 100
    threshold2: int = 200

    # color mask
    lower: Optional[List[int]] = None
    upper: Optional[List[int]] = None
