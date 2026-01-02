from ultralytics import YOLO
import cv2

# 1. LOAD YOUR TRAINED MODEL
# We point to the 'best.pt' file created in your last run
model = YOLO('runs/detect/train6/weights/best.pt') 

# 2. CHOOSE SOURCE
# source='0' uses your Webcam
# source='path/to/video.mp4' uses a video file
video_source = '0' 

# 3. RUN INFERENCE
# show=True opens a window
# save=True saves the video with boxes drawn
results = model.predict(source=video_source, show=True, save=True, conf=0.5)