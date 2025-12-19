from ultralytics import YOLO

class PoseExtractor:
    def __init__(self, model_path="D:/NTI/Final project/Project/yolo11m-pose.pt"):
        self.model = YOLO(model_path)

    def extract(self, video_path, show=False):
        return self.model.track(
            video_path,
            stream=True,
            show=show,   # THIS enables video playback
            persist=True
        )
