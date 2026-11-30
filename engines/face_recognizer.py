import cv2
import numpy as np
import os
from insightface.app import FaceAnalysis
from utils.io_helpers import crop_face
from config import CUSTOM_THRESHOLD

class FaceEngine:
    def __init__(self):
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        os.environ["TF_USE_LEGACY_KERAS"] = "0"
        self.app = FaceAnalysis(name="buffalo_l")
        self.app.prepare(ctx_id=0, det_size=(640, 640))

    def get_embedding(self, image_path):
        img = cv2.imread(image_path)
        faces = self.app.get(img)
        if len(faces) == 0: raise ValueError("No face detected!")
        return faces[0].embedding

    def find_matching_face(self, original_face_path, bboxes, target_image_path, temp_tracker, phase=1):
        matching_bbox, best_face_path = None, None
        min_distance = float('inf') if phase == 1 else -1.0
        
        orig_img = cv2.imread(original_face_path)

        for bbox in bboxes:
            try:
                face_path = crop_face(target_image_path, bbox, temp_tracker)
                if phase == 1:
                    face_img = cv2.imread(face_path)
                    cv2.imshow("Orig", orig_img); cv2.imshow("Target", face_img)
                    cv2.waitKey(6000); cv2.destroyAllWindows()

                emb1 = self.get_embedding(original_face_path)
                emb2 = self.get_embedding(face_path)
                dist = float(np.dot(emb1 / np.linalg.norm(emb1), emb2 / np.linalg.norm(emb2)))

                if dist >= CUSTOM_THRESHOLD:
                    min_distance = dist
                    matching_bbox = bbox
                    best_face_path = face_path
            except Exception:
                continue

        return matching_bbox, min_distance, best_face_path