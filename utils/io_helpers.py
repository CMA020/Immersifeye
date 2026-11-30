import os
import cv2
import tempfile

def read_all_bboxes(bbox_path):
    bboxes = []
    with open(bbox_path, 'r') as f:
        lines = f.readlines()
    if len(lines) < 1: raise ValueError("Bounding box file empty")
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) >= 5:
            bboxes.append(tuple(map(int, parts[1:5])))
    return bboxes

def write_single_bbox(bbox_path, bbox):
    x1, y1, x2, y2 = bbox
    with open(bbox_path, 'w') as f:
        f.write(f"1\n0 {x1} {y1} {x2} {y2}\n")

def crop_face(image_path, bbox, temp_tracker_list):
    x1, y1, x2, y2 = bbox
    img = cv2.imread(image_path)
    face = img[y1:y2, x1:x2]
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
        cv2.imwrite(tmp.name, face)
        temp_tracker_list.append(tmp.name)
        return tmp.name

def generate_path(base_path, index, ext, is_image=False, suffix=""):
    base_dir = os.path.dirname(base_path)
    if is_image: return os.path.join(base_dir, f"{index}{suffix}_0001.jpg")
    if ext == ".bbox": return os.path.join(base_dir, f"{index}{suffix}_0001.jpg.bbox")
    return os.path.join(base_dir, f"camera_path_{index}{suffix}.json")

def generate_render_output_path(base_path, index, suffix=""):
    return os.path.join(os.path.dirname(base_path), f"{index}{suffix}.mp4")

def generate_ffmpeg_output_pattern(base_path, index, suffix=""):
    return os.path.join(os.path.dirname(base_path), f"{index}{suffix}_%04d.jpg")