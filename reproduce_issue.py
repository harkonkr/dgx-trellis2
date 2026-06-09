
import os
import torch
import numpy as np
from PIL import Image
import cv2
import base64
import io

# Set env vars
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'

from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.renderers import EnvMap
from app import image_to_3d, MODES, image_to_base64

# Mock Request
class MockRequest:
    def __init__(self):
        self.session_hash = "test_session"

# Initialize
print("Loading pipeline...")
pipeline = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
pipeline.cuda()

import app
app.pipeline = pipeline

print("Loading envmap...")
app.envmap = {
    'forest': EnvMap(torch.tensor(
        cv2.cvtColor(cv2.imread('assets/hdri/forest.exr', cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
        dtype=torch.float32, device='cuda'
    )),
}

# (Simulate the initialization in app.py)
for i in range(len(MODES)):
    icon = Image.open(MODES[i]['icon'])
    MODES[i]['icon_base64'] = image_to_base64(icon)

# Dummy image
img = Image.new('RGBA', (512, 512), (255, 0, 0, 255))

print("Calling image_to_3d...")
try:
    state, html = image_to_3d(
        img, 0, "1024", 
        7.5, 0.7, 12, 5.0, # SS
        7.5, 0.5, 12, 3.0, # Shape
        1.0, 0.0, 12, 3.0, # Tex
        MockRequest()
    )
    print("Success!")
except Exception as e:
    import traceback
    traceback.print_exc()
