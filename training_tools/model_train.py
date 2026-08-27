from ultralytics import YOLO

if __name__ == '__main__':
    # Only needed to avoid multiprocessing issues on Windows
    try:
        from multiprocessing import freeze_support
        freeze_support()
    except ImportError:
        pass

    # Load the current best model's weights
    model = YOLO("runs/detect/train13_best/weights/best.pt")

    # Fine-tuning
    model.train(
        data="data.yaml",       # dataset config
        epochs=50,
        imgsz=1024,
        batch=16,               # high batch size for A100
        device=0,
        optimizer='SGD',
        multi_scale=True,
        patience=20,
        lr0=0.0025,              # learning rate bumped up slightly with the larger batch
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        save=True,
        save_period=5,
        plots=True,
        project="runs/detect",
        name="lightning"
    )
