from ultralytics import YOLO

# This line is REQUIRED for Windows to prevent the loop error
if __name__ == '__main__':
    
    # 1. LOAD MODEL
    model = YOLO('yolov8n.pt')

    # 2. TRAIN
    results = model.train(
        data='data.yaml',
        epochs=10,
        imgsz=640,
        device=0
    )

    # 3. VALIDATE
    metrics = model.val()
    print(f"Map50: {metrics.box.map50}")

    # 4. EXPORT
    model.export(format='onnx')