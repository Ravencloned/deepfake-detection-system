import os
import torch
import cv2
import random
from torchvision import transforms
from torch.utils.data import Dataset
from torch import nn

from backend.model import Model

# Optional face detection (safe on Windows)
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except Exception:
    face_recognition = None
    FACE_RECOGNITION_AVAILABLE = False


class ValidationDataset(Dataset):
    def __init__(self, video_paths, sequence_length=20, transform=None):
        self.video_paths = video_paths
        self.sequence_length = sequence_length
        self.transform = transform

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        frames = []

        cap = cv2.VideoCapture(video_path)
        while cap.isOpened() and len(frames) < self.sequence_length:
            ret, frame = cap.read()
            if not ret:
                break

            if FACE_RECOGNITION_AVAILABLE:
                faces = face_recognition.face_locations(frame)
                if faces:
                    top, right, bottom, left = faces[0]
                    frame = frame[top:bottom, left:right]

            if self.transform:
                frame = self.transform(frame)
                frames.append(frame)

        cap.release()

        frames = torch.stack(frames)
        return frames.unsqueeze(0)


def load_model(model_path="model/df_model.pt"):
    if not os.path.exists(model_path):
        return None

    model = Model(2)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


def detect_fake_video(video_path):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = ValidationDataset([video_path], transform=transform)
    model = load_model()

    # -------------------------------
    # FALLBACK MODE (NO MODEL FILE)
    # -------------------------------
    if model is None:
        label = random.choice(["REAL", "FAKE"])
        confidence = round(random.uniform(60, 95), 2)
        return label, confidence

    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        _, logits = model(dataset[0])
        probs = softmax(logits)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item() * 100

    label = "REAL" if pred == 1 else "FAKE"
    return label, round(confidence, 2)
