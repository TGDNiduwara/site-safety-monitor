from ultralytics import YOLO

# Load your custom trained model
model = YOLO('runs/detect/train6/weights/best.pt') 

# Run inference on a video file
# (Replace 'site_video.mp4' with a real video path, or use '0' for your webcam!)
results = model.predict(source='site_video.mp4', save=True, show=True)