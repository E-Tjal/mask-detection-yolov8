from ultralytics import YOLO

if __name__ == '__main__':
    # Load Model
    model = YOLO('yolov8n.pt') 

    
    model.train(
        data='data.yaml',
        epochs=500,        
        imgsz=640,
        batch=24,         
        workers=4,        
        project='mask_project_local',
        name='run_1'
    )