"""Check binary/API compatibility without downloading any OCR model weights."""
import sys
import tkinter
import numpy as np
import cv2
import torch
import torchvision
import transformers
import onnxruntime
import rapidocr
import PIL
import pillow_heif
from importlib.metadata import version
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from rapidocr import RapidOCR
from torchvision.ops import nms

print('Python:', sys.version)
for name in ('torch','torchvision','transformers','numpy','opencv-python-headless','rapidocr','onnxruntime','Pillow','pillow-heif','pyinstaller'):
    print(name, version(name))
print('CUDA build:', torch.version.cuda, 'available:', torch.cuda.is_available())
a = np.ones((8, 8), dtype=np.float32)
assert torch.from_numpy(a).sum().item() == 64
assert cv2.resize(a, (4, 4)).shape == (4, 4)
assert nms(torch.tensor([[0., 0., 10., 10.]]), torch.tensor([1.]), .5).tolist() == [0]
if torch.cuda.is_available():
    assert torch.ones(2, device='cuda').sum().item() == 2
print('ONNX providers:', onnxruntime.get_available_providers())
assert 'CPUExecutionProvider' in onnxruntime.get_available_providers()
print('Tk:', tkinter.TkVersion)
print('Binary/API checks passed; actual OCR inference has not been tested.')
