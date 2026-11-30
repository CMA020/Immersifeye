import os
import sys
import json
import subprocess
import numpy as np
import tempfile
import argparse
import cv2
import shutil

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ["TF_USE_LEGACY_KERAS"] = "0"
import tensorflow as tf2
from insightface.app import FaceAnalysis

class Immersifeye:
    def __init__(self, input_json_path, model_path, override_fov=None):
        self.input_json_path = input_json_path
        self.model_path = model_path
        self.override_fov = override_fov
        
        # Directories
        self.original_dir = os.path.dirname(self.input_json_path)
        self.final_folder = os.path.dirname(self.input_json_path)
        self.base_dir = "/home/cma/Immerse/test_dump"
        self.threeddfa3_dir = '/home/cma/3DDFA-V3'
        self.nerfstudio_dir = "/home/cma/nerfstudio"
        self.metric_any_dir = "/home/cma/metric-anything/models/student_pointmap"
        self.render_script_path = "/home/cma/nerfstudio/nerfstudio/scripts/gaussian_splatting/render.py"
        
        # Configuration
        self.custom_threshold = 0.25
        self.fov_var = 70
        self.temp_files = []
        self.frame_height = 1080
        self.frame_width = 1920
        
        # Initialize FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l")
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        
        # Workspace Setup
        self.setup_workspace()

    # ---------------- STATIC MATH / UTILITY METHODS ----------------

    @staticmethod
    def matrix_to_euler_angles(matrix):
        R = np.array(matrix).reshape(4,4)[:3,:3]
        sin_pitch = -R[2,0]
        if abs(sin_pitch) >= 1.0 - 1e-6:
            pitch = np.sign(sin_pitch) * np.pi/2
            yaw = 0.0
            roll = 0.0
        else:
            pitch = np.arcsin(sin_pitch)
            cos_pitch = np.cos(pitch)
            yaw = np.arctan2(R[1,0]/cos_pitch, R[0,0]/cos_pitch)
            roll = np.arctan2(R[2,1]/cos_pitch, R[2,2]/cos_pitch)
        return yaw, pitch, roll

    @staticmethod
    def euler_to_rotation_matrix(yaw, pitch):
        roll = np.pi/2
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)
        Rz = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
        Ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
        Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
        return Rz @ Ry @ Rx

    @staticmethod
    def set_roll_to_ninety(matrix):
        matrix = np.array(matrix).reshape(4,4)
        translation = matrix[:3,3]
        yaw, pitch, roll = Immersifeye.matrix_to_euler_angles(matrix)
        print(f"Roll before modification: {np.degrees(roll):.2f}")
        new_rotation = Immersifeye.euler_to_rotation_matrix(yaw, pitch)
        new_matrix = np.eye(4)
        new_matrix[:3,:3] = new_rotation
        new_matrix[:3,3] = translation
        _,_,new_roll = Immersifeye.matrix_to_euler_angles(new_matrix)
        print(f"Roll after modification: {np.degrees(new_roll):.2f}")
        return new_matrix.flatten().tolist()

    @staticmethod
    def modify_matrix_z(matrix_str, z_increment):
        modified = [float(x) for x in json.loads(matrix_str)]
        modified[11] = float(modified[11]) + z_increment
        return '[' + ','.join(f"{x:.15g}" for x in modified) + ']'

    @staticmethod
    def modify_matrix_z_list(matrix, z_increment):
        modified = [float(x) for x in matrix]
        modified[11] = modified[11] + z_increment
        return modified

    @staticmethod
    def translate_matrix_xyz_list(matrix, dx, dy, dz):
        modified = np.array(matrix).reshape(4, 4)
        modified[0, 3] += dx
        modified[1, 3] += dy
        modified[2, 3] += dz
        return modified.flatten().tolist()

    @staticmethod
    def rotate_matrix_z_list(matrix, angle_degrees, face_idx):
        print(f"Rotating by {angle_degrees} degrees around z-axis (yaw) for face {face_idx+1}")
        matrix = np.array(matrix).reshape(4, 4)
        R = matrix[:3, :3]
        sin_pitch = -R[2, 0]
        cos_pitch = np.sqrt(1 - sin_pitch**2)
        if abs(cos_pitch) > 1e-10:
            yaw = np.arctan2(R[1, 0], R[0, 0])
            roll = np.arctan2(R[2, 1], R[2, 2])
        else:
            yaw = 0
            roll = 0
            print("Warning: Gimbal lock detected, setting yaw and roll to 0")
        print(f"Current yaw: {np.rad2deg(yaw):.2f} degrees")
        new_yaw = yaw + np.deg2rad(angle_degrees)
        print(f"New yaw: {np.rad2deg(new_yaw):.2f} degrees")
        pitch = np.arcsin(-R[2, 0])
        cos_y = np.cos(new_yaw)
        sin_y = np.sin(new_yaw)
        cos_p = np.cos(pitch)
        sin_p = np.sin(pitch)
        cos_r = np.cos(roll)
        sin_r = np.sin(roll)
        R_z = np.array([
            [cos_y, -sin_y, 0],
            [sin_y, cos_y, 0],
            [0, 0, 1]
        ])
        R_y = np.array([
            [cos_p, 0, sin_p],
            [0, 1, 0],
            [-sin_p, 0, cos_p]
        ])
        R_x = np.array([
            [1, 0, 0],
            [0, cos_r, -sin_r],
            [0, sin_r, cos_r]
        ])
        new_R = R_z @ R_y @ R_x
        new_matrix = np.eye(4)
        new_matrix[:3, :3] = new_R
        new_matrix[:3, 3] = matrix[:3, 3]
        return new_matrix.flatten().tolist()

    @staticmethod
    def generate_path(base_path, index, ext, is_image=False, suffix=""):
        base_dir = os.path.dirname(base_path)
        if is_image: return os.path.join(base_dir, f"{index}{suffix}_0001.jpg")
        elif ext == ".bbox": return os.path.join(base_dir, f"{index}{suffix}_0001.jpg.bbox")
        else: return os.path.join(base_dir, f"camera_path_{index}{suffix}.json")

    @staticmethod
    def generate_render_output_path(base_path, index, suffix=""):
        base_dir = os.path.dirname(base_path)
        return os.path.join(base_dir, f"{index}{suffix}.mp4")

    @staticmethod
    def generate_ffmpeg_output_pattern(base_path, index, suffix=""):
        base_dir = os.path.dirname(base_path)
        return os.path.join(base_dir, f"{index}{suffix}_%04d.jpg")

    # ---------------- INITIALIZATION & WORKSPACE ----------------

    def setup_workspace(self):
        os.makedirs(self.base_dir, exist_ok=True)
        copied_json_path = os.path.join(self.base_dir, os.path.basename(self.input_json_path))
        shutil.copy(self.input_json_path, copied_json_path)
        self.working_json_path = copied_json_path
        
        self.correct_roll_in_json(self.working_json_path)
        self.fov_var = self.read_fov_from_json(self.working_json_path)
        
        self.output_json_path = os.path.join(self.base_dir, "camera_path_1.json")
        self.first_bbox_path = os.path.join(self.base_dir, "oframe_0001.jpg.bbox")
        self.original_image = os.path.join(self.base_dir, "oframe_0001.jpg")

    def correct_roll_in_json(self, json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
        if "camera_path" not in data:
            print("camera_path missing in JSON")
            return
        for i, path in enumerate(data["camera_path"]):
            print(f"\nProcessing pose {i+1}")
            if "camera_to_world" in path:
                path["camera_to_world"] = self.set_roll_to_ninety(path["camera_to_world"])
                path["fov"] = float(path["fov"])
                path["aspect"] = float(path["aspect"])
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2)
        print("Roll corrected JSON written")

    def read_fov_from_json(self, json_path):
        try:
            with open(json_path, "r") as f: data = json.load(f)
            if "keyframes" in data and len(data["keyframes"]) > 0:
                fov = float(data["keyframes"][0]["fov"])
                print(f"Detected FOV from json: {fov}")
                return fov
            elif "camera_path" in data and len(data["camera_path"]) > 0:
                fov = float(data["camera_path"][0]["fov"])
                print(f"Detected FOV from camera_path: {fov}")
                return fov
            else:
                print("FOV not found in json, using default")
                return 70
        except Exception as e:
            print(f"Failed to read FOV from json: {e}")
            return 70

    # ---------------- REUSABLE PIPELINE COMPONENTS ----------------

    def get_embedding(self, image_path):
        img = cv2.imread(image_path)
        faces = self.app.get(img)
        if len(faces) == 0: raise ValueError("No face detected!")
        return faces[0].embedding

    def read_all_bboxes(self, bbox_path):
        bboxes = []
        try:
            with open(bbox_path, 'r') as f: lines = f.readlines()
            if len(lines) < 1: raise ValueError("Bounding box file empty")
            for line in lines[1:]:
                parts = line.strip().split()
                if len(parts) >= 5:
                    bboxes.append(tuple(map(int, parts[1:5])))
            return bboxes
        except Exception as e:
            raise e

    def crop_face(self, image_path, bbox):
        x1, y1, x2, y2 = bbox
        img = cv2.imread(image_path)
        if img is None: raise ValueError("Failed to load image")
        face = img[y1:y2, x1:x2]
        if face.size == 0: raise ValueError("Invalid crop")
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            cv2.imwrite(tmp.name, face)
            return tmp.name

    def write_single_bbox(self, bbox_path, bbox):
        x1, y1, x2, y2 = bbox
        with open(bbox_path, 'w') as f:
            f.write("1\n")
            f.write(f"0 {x1} {y1} {x2} {y2}\n")

    def run_nerf_render(self, camera_path_json, output_video_path, phase="", face_suffix=""):
        print(f"Current working directory for render {phase}{face_suffix}: {self.nerfstudio_dir}")
        if not os.path.exists(self.render_script_path):
            print(f"Error: render.py not found at {self.render_script_path}")
            sys.exit(1)
            
        render_command = (
            f'bash -c "source /home/cma/miniconda3/etc/profile.d/conda.sh && '
            f'conda activate nerfstudio && '
            f'python {self.render_script_path} camera-path '
            f'--model-path {self.model_path} '
            f'--camera-path-filename {camera_path_json} '
            f'--output-path {output_video_path}"'
        )
        try:
            subprocess.run(render_command, shell=True, check=True, cwd=self.nerfstudio_dir)
        except subprocess.CalledProcessError as e:
            print(f"Error running Nerfstudio render for {phase}{face_suffix}.mp4: {e}")
            raise e

    def extract_frame_ffmpeg(self, input_video, output_pattern, phase="", face_suffix=""):
        ffmpeg_command = ["ffmpeg", "-y", "-i", input_video, "-vf", "fps=1", output_pattern]
        try:
            subprocess.run(ffmpeg_command, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error running FFmpeg for {phase}{face_suffix}_%04d.jpg: {e}")
            raise e

    def generate_3ddfa_boxes(self, image_path):
        gen_box_command = (
            f'bash -c "source /home/cma/miniconda3/etc/profile.d/conda.sh && '
            f'conda activate 3ddfav3 && '
            f'python gen_boxes_arg.py --path {image_path} --scale 125"'
        )
        try:
            subprocess.run(gen_box_command, shell=True, check=True, cwd=self.threeddfa3_dir)
        except subprocess.CalledProcessError as e:
            print(f"Error running gen_boxes_arg.py for {image_path}: {e}")
            raise e

    def find_matching_face(self, original_face_path, bboxes, image_path, face_idx, phase=1):
        matching_bbox = None
        min_distance = float('inf') if phase == 1 else -1.0
        best_face_path = None
        
        original_face_img = cv2.imread(original_face_path)

        for bbox in bboxes:
            try:
                face_path = self.crop_face(image_path, bbox)
                self.temp_files.append(face_path)
                
                if phase == 1:
                    face_img = cv2.imread(face_path)
                    if original_face_img is not None and face_img is not None:
                        print(f"Comparing original face: {original_face_path}")
                        print(f"With second image face: {face_path}, bbox: {bbox}")
                        cv2.imshow(f"Original Face {face_idx+1}", original_face_img)
                        cv2.imshow("Second Image Face", face_img)
                        cv2.waitKey(6000)
                        cv2.destroyWindow(f"Original Face {face_idx+1}")
                        cv2.destroyWindow("Second Image Face")

                try:
                    emb1 = self.get_embedding(original_face_path)
                    emb2 = self.get_embedding(face_path)
                except ValueError as e:
                    print(e)
                    continue

                emb1 = emb1 / np.linalg.norm(emb1)
                emb2 = emb2 / np.linalg.norm(emb2)
                distance = float(np.dot(emb1, emb2))
                
                if phase == 1:
                    print(f"Distance: {distance}")

                if distance >= self.custom_threshold:
                    min_distance = distance
                    matching_bbox = bbox
                    best_face_path = face_path

            except Exception as e:
                print(f"Error comparing faces: {e}")

        return matching_bbox, min_distance, best_face_path

    def run_metric_anything_depth(self, image_path, bbox, face_idx):
        with tempfile.NamedTemporaryFile(suffix='.bbox', delete=False) as tmp_bbox:
            self.temp_files.append(tmp_bbox.name)
            self.write_single_bbox(tmp_bbox.name, bbox)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, dir=self.metric_any_dir) as temp_script:
            self.temp_files.append(temp_script.name)
            temp_script.write(f"""
import sys
try:
    from get_depth_args import get_box_depth
    depth = get_box_depth('{image_path}', '{tmp_bbox.name}')
    if isinstance(depth, (list, tuple)): depth_at_center = float(depth[0])
    elif hasattr(depth, 'item'): depth_at_center = float(depth.item())
    else: depth_at_center = float(depth)
    print('depth_at_center:', depth_at_center)
except Exception as e:
    print('Error in get_box_depth:', str(e), file=sys.stderr)
    sys.exit(1)
""")
            temp_script_path = temp_script.name

        cmd = (
            f'bash -c "source /home/cma/miniconda3/etc/profile.d/conda.sh && '
            f'conda activate metric_any && cd {self.metric_any_dir} && python {temp_script_path}"'
        )
        try:
            result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
            for line in result.stdout.splitlines():
                if line.startswith("depth_at_center:"):
                    return float(line.split(":", 1)[1].strip())
            raise ValueError(f"depth_at_center not found in output:\n{result.stdout}")
        except Exception as e:
            print(f"Error running/parsing get_box_depth for face {face_idx + 1}: {e}")
            return None

    def get_3ddfa_face_pose(self, face_path):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, dir=self.threeddfa3_dir) as temp_script:
            temp_script.write(f"""
import sys
import numpy as np
try:
    from demo_immerse import get_face_pose
    angles = get_face_pose('{face_path}')
    print('yaw:', np.degrees(angles['yaw']))
    print('pitch:', np.degrees(angles['pitch']))
    print('roll:', np.degrees(angles['roll']))
except Exception as e:
    print('Error in get_face_pose:', str(e), file=sys.stderr)
    sys.exit(1)
""")
            temp_script_path = temp_script.name

        cmd = (
            f'bash -c "source /home/cma/miniconda3/etc/profile.d/conda.sh && '
            f'conda activate 3ddfav3 && cd {self.threeddfa3_dir} && python {temp_script_path}"'
        )
        try:
            result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
            angles = {}
            for line in result.stdout.splitlines():
                if line.startswith("yaw:"): angles['yaw'] = float(line.split(":", 1)[1].strip())
                elif line.startswith("pitch:"): angles['pitch'] = float(line.split(":", 1)[1].strip())
                elif line.startswith("roll:"): angles['roll'] = float(line.split(":", 1)[1].strip())
            
            print(f"Extracted angles - Yaw: {angles.get('yaw')}°, Pitch: {angles.get('pitch')}°, Roll: {angles.get('roll')}°")
            return angles['yaw'], angles['pitch'], angles['roll']
        except Exception as e:
            print(f"Error running 3DDFA-V3 command: {e}")
            sys.exit(1)
        finally:
            if os.path.exists(temp_script_path): os.remove(temp_script_path)

    # ---------------- MAIN PIPELINE EXECUTION ----------------

    def process(self):
        # ---------------- FIRST FRAME RENDER ----------------
        render_output_0 = os.path.join(self.base_dir, "0.mp4")
        self.run_nerf_render(self.input_json_path, render_output_0)
        self.extract_frame_ffmpeg(render_output_0, self.original_image)
        self.generate_3ddfa_boxes(self.original_image)

        try:
            original_bboxes = self.read_all_bboxes(self.first_bbox_path)
        except Exception as e:
            print(f"Error reading original bboxes: {e}")
            sys.exit(1)

        if not original_bboxes:
            print("No faces detected")
            sys.exit(1)

        original_face_paths = []
        for bbox in original_bboxes:
            try:
                face_path = self.crop_face(self.original_image, bbox)
                original_face_paths.append(face_path)
                self.temp_files.append(face_path)
            except Exception as e:
                print(e)

        # ---------------- MODIFY JSON (PHASE 1) ----------------
        with open(self.working_json_path, 'r') as f:
            data = json.load(f)

        for keyframe in data["keyframes"]:
            keyframe["matrix"] = self.modify_matrix_z(keyframe["matrix"], z_increment=0.1)
            keyframe["fov"] = float(keyframe["fov"])
            properties = json.loads(keyframe["properties"])
            for prop in properties:
                if prop[0] in ["FOV", "TIME"]:
                    prop[1] = float(prop[1])
            keyframe["properties"] = json.dumps(properties)

        for path in data["camera_path"]:
            path["camera_to_world"] = self.modify_matrix_z_list(path["camera_to_world"], z_increment=0.1)
            path["fov"] = float(path["fov"])
            path["aspect"] = float(path["aspect"])

        with open(self.output_json_path, 'w') as f:
            json.dump(data, f, indent=2)

        # ---------------- RENDER NEXT FRAME (PHASE 1) ----------------
        render_output_path_1 = self.generate_render_output_path(self.output_json_path, 1)
        self.run_nerf_render(self.output_json_path, render_output_path_1, phase="1")
        
        ffmpeg_output_pattern_1 = self.generate_ffmpeg_output_pattern(self.output_json_path, 1)
        self.extract_frame_ffmpeg(render_output_path_1, ffmpeg_output_pattern_1, phase="1")
        
        latest_image = self.generate_path(self.output_json_path, 1, ".jpg", is_image=True)
        self.generate_3ddfa_boxes(latest_image)

        second_bbox_path = self.generate_path(self.output_json_path, 1, ".bbox")
        try:
            second_bboxes = self.read_all_bboxes(second_bbox_path)
        except Exception as e:
            print(f"Error reading second bboxes: {e}")
            sys.exit(1)

        second_image = latest_image

        # ---------------- PROCESS EACH FACE SEQUENTIALLY ----------------
        for face_idx, original_face_path in enumerate(original_face_paths):
            face_suffix = f"_face{face_idx+1}"
            original_bbox = original_bboxes[face_idx]
            print(f"\nProcessing face {face_idx+1}")

            matching_bbox, _, _ = self.find_matching_face(
                original_face_path, second_bboxes, second_image, face_idx, phase=1
            )
            
            if matching_bbox is None:
                print(f"No matching face found for face {face_idx+1} in second image")
                continue

            # Step 6: Compute y_diff and z_increment
            x1_first, y1_first, x2_first, y2_first = original_bbox
            x1_second, y1_second, x2_second, y2_second = matching_bbox
            y_center_first = (y1_first + y2_first) / 2
            print(y_center_first, f"face {face_idx+1} first y center")
            y_center_second = (y1_second + y2_second) / 2
            print(y_center_second, f"face {face_idx+1} second y center")

            y_diff = y_center_second - y_center_first
            y_incr_const = 0.1 / y_diff if abs(y_diff) > 1e-6 else 0.0
            z_increment_2 = -((1*(y_center_first - (self.frame_height / 2))) * y_incr_const) if abs(y_diff) > 1e-6 else 0.1
            print(z_increment_2, "z increeeeeeeeeeeement ")
            if abs(y_diff) < 1e-6:
                print("Warning: y_diff is zero, using default y_incr_const of 0.0 and z_increment of 0.1")

            # Step 7: Create camera_path_2
            output_json_path_2 = self.generate_path(self.output_json_path, 2, ".json", suffix=face_suffix)
            with open(self.working_json_path, 'r') as f:
                data = json.load(f)
            for path in data["camera_path"]:
                path["camera_to_world"] = self.modify_matrix_z_list(path["camera_to_world"], z_increment=z_increment_2)
                path["fov"] = float(path["fov"])
                path["aspect"] = float(path["aspect"])
            with open(output_json_path_2, 'w') as f:
                json.dump(data, f, indent=2)

            # Step 8 & 9: Render & Extract 2
            render_output_path_2 = self.generate_render_output_path(self.output_json_path, 2, face_suffix)
            try:
                self.run_nerf_render(output_json_path_2, render_output_path_2, phase="2", face_suffix=face_suffix)
            except subprocess.CalledProcessError: continue

            ffmpeg_output_pattern_2 = self.generate_ffmpeg_output_pattern(self.output_json_path, 2, face_suffix)
            try:
                self.extract_frame_ffmpeg(render_output_path_2, ffmpeg_output_pattern_2, phase="2", face_suffix=face_suffix)
            except subprocess.CalledProcessError: continue

            # Step 10 & 11: Gen Box 2 and Match
            image_2 = self.generate_path(self.output_json_path, 2, ".jpg", is_image=True, suffix=face_suffix)
            try:
                self.generate_3ddfa_boxes(image_2)
            except subprocess.CalledProcessError: continue

            bbox_path_2 = self.generate_path(self.output_json_path, 2, ".bbox", suffix=face_suffix)
            try:
                bboxes_2 = self.read_all_bboxes(bbox_path_2)
            except Exception as e:
                print(f"Error reading bboxes for 2{face_suffix}: {e}")
                continue

            matching_bbox_2, _, _ = self.find_matching_face(
                original_face_path, bboxes_2, image_2, face_idx, phase=2
            )
            
            if matching_bbox_2 is None:
                print(f"No matching face for face {face_idx+1} in 2{face_suffix}")
                continue

            # Step 12: Compute D
            x1_second2, y1_second2, x2_second2, y2_second2 = matching_bbox_2
            x_center_second2 = (x1_second2 + x2_second2) / 2
            D = (x_center_second2 - 960) * self.fov_var * -1 / 1920 * 1.5
            print(D, f"DDDDDDDDDDDDDDDDDd for face {face_idx+1}")

            # Step 13: Create camera_path_3
            output_json_path_3 = self.generate_path(self.output_json_path, 3, ".json", suffix=face_suffix)
            with open(output_json_path_2, 'r') as f:
                data = json.load(f)
            for path in data["camera_path"]:
                path["camera_to_world"] = self.rotate_matrix_z_list(path["camera_to_world"], D, face_idx)
                path["fov"] = float(path["fov"])
                path["aspect"] = float(path["aspect"])
            with open(output_json_path_3, 'w') as f:
                json.dump(data, f, indent=2)

            # Step 14 & 15: Render & Extract 3
            render_output_path_3 = self.generate_render_output_path(self.output_json_path, 3, face_suffix)
            try:
                self.run_nerf_render(output_json_path_3, render_output_path_3, phase="3", face_suffix=face_suffix)
            except subprocess.CalledProcessError: continue

            ffmpeg_output_pattern_3 = self.generate_ffmpeg_output_pattern(self.output_json_path, 3, face_suffix)
            try:
                self.extract_frame_ffmpeg(render_output_path_3, ffmpeg_output_pattern_3, phase="3", face_suffix=face_suffix)
            except subprocess.CalledProcessError: continue

            # Step 16 & 17: Gen Box 3 and Match
            image_3 = self.generate_path(self.output_json_path, 3, ".jpg", is_image=True, suffix=face_suffix)
            try:
                self.generate_3ddfa_boxes(image_3)
            except subprocess.CalledProcessError: continue

            bbox_path_3 = self.generate_path(self.output_json_path, 3, ".bbox", suffix=face_suffix)
            try:
                bboxes_3 = self.read_all_bboxes(bbox_path_3)
            except Exception as e:
                print(f"Error reading bboxes for 3{face_suffix}: {e}")
                continue

            matching_bbox_3, _, best_face_path = self.find_matching_face(
                original_face_path, bboxes_3, image_3, face_idx, phase=3
            )

            # ✅ save the matched face
            if matching_bbox_3 is not None and best_face_path is not None:
                cropped_face_path = os.path.join(os.path.dirname(image_3), "face0.jpg")
                shutil.copy(best_face_path, cropped_face_path)
            else:
                print(f"No matching face for face {face_idx+1} in 3{face_suffix}")
                continue

            # Step 19: Run process_image with single bbox
            depth_at_center = self.run_metric_anything_depth(image_3, matching_bbox_3, face_idx)
            if depth_at_center is None: continue

            # Step 20: Compute translation
            with open(output_json_path_3, 'r') as f:
                data_3 = json.load(f)

            first_pose = np.array(data_3["camera_path"][0]["camera_to_world"]).reshape(4, 4)
            R = first_pose[:3, :3]
            z_axis = R[:, 2]
            z_axis = z_axis / np.linalg.norm(z_axis)
            z_axis_xy = z_axis[:2]
            z_axis_xy = z_axis_xy / np.linalg.norm(z_axis_xy) if np.linalg.norm(z_axis_xy) > 1e-6 else z_axis_xy
            theta = np.arctan2(z_axis_xy[1], z_axis_xy[0])
            theta_degrees = np.degrees(theta) % 360
            print(theta_degrees, f"theeeeetttaaaaaaaaaaaaaaa for face {face_idx+1}")
            
            depth_at_center = 1 * depth_at_center
            magnitude = depth_at_center if 0 <= theta_degrees <= 180 else -depth_at_center
            print(magnitude, f"depth ast cntrrrrrr for face {face_idx+1}")
            if 0 <= theta_degrees <= 180:
                z_axis_xy = -1 * z_axis_xy
            dx = magnitude * z_axis_xy[0]
            dy = magnitude * z_axis_xy[1]
            dz = 0.0

            # Step 21: Create camera_path_4
            output_json_path_4 = self.generate_path(self.output_json_path, 4, ".json", suffix=face_suffix)
            with open(output_json_path_3, 'r') as f:
                data = json.load(f)
            for path in data["camera_path"]:
                path["camera_to_world"] = self.translate_matrix_xyz_list(path["camera_to_world"], dx, dy, dz)
                path["fov"] = float(path["fov"])
                path["aspect"] = float(path["aspect"])
            with open(output_json_path_4, 'w') as f:
                json.dump(data, f, indent=2)

            # Step 22 & 23: Render & Extract 4
            render_output_path_4 = self.generate_render_output_path(self.output_json_path, 4, face_suffix)
            try:
                self.run_nerf_render(output_json_path_4, render_output_path_4, phase="4", face_suffix=face_suffix)
            except subprocess.CalledProcessError: continue

            ffmpeg_output_pattern_4 = self.generate_ffmpeg_output_pattern(self.output_json_path, 4, face_suffix)
            try:
                self.extract_frame_ffmpeg(render_output_path_4, ffmpeg_output_pattern_4, phase="4", face_suffix=face_suffix)
            except subprocess.CalledProcessError: continue

            # Extract pose
            relative_yaw, relative_pitch, relative_roll = self.get_3ddfa_face_pose(cropped_face_path)

            # Step 26: Create camera_path_5
            output_json_path_5 = self.generate_path(self.output_json_path, 5, ".json", suffix=face_suffix)
            with open(output_json_path_4, 'r') as f:
                data = json.load(f)

            for path in data["camera_path"]:
                matrix = np.array(path["camera_to_world"]).reshape(4, 4)
                R = matrix[:3, :3]
                sin_pitch = -R[2, 0]
                cos_pitch = np.sqrt(1 - sin_pitch**2) 
                if abs(cos_pitch) > 1e-10:
                    current_yaw = np.arctan2(R[1, 0], R[0, 0])
                    current_roll = np.arctan2(R[2, 1], R[2, 2])
                else:
                    current_yaw = 0
                    current_roll = 0
                    print("Warning: Gimbal lock detected, setting yaw and roll to 0")

                R_cw = matrix[:3, :3]
                t_cw = matrix[:3, 3]

                # IMPORTANT FIX: flip yaw sign
                relative_yaw_rad = -1*np.deg2rad(relative_yaw+180)
                relative_pitch_rad = np.deg2rad(relative_pitch)

                # Yaw (camera local Y axis)
                Ry = np.array([
                    [ np.cos(relative_yaw_rad), 0, np.sin(relative_yaw_rad)],
                    [ 0,                        1, 0                      ],
                    [-np.sin(relative_yaw_rad), 0, np.cos(relative_yaw_rad)]
                ])

                # Pitch (camera local X axis)
                Rx = np.array([
                    [1, 0, 0],
                    [0,  np.cos(relative_pitch_rad), -np.sin(relative_pitch_rad)],
                    [0,  np.sin(relative_pitch_rad),  np.cos(relative_pitch_rad)]
                ])

                # Yaw then pitch in camera frame
                R_rel = Ry @ Rx

                # RIGHT multiply (camera frame rotation)
                new_R = R_cw @ R_rel

                new_matrix = np.eye(4)
                new_matrix[:3, :3] = new_R
                new_matrix[:3, 3] = t_cw

                path["camera_to_world"] = new_matrix.flatten().tolist()

            if self.override_fov is not None:
                print(f"Overriding FOV in output JSON with value: {self.override_fov}")
                if "keyframes" in data:
                    for k in data["keyframes"]:
                        k["fov"] = self.override_fov
                if "camera_path" in data:
                    for c in data["camera_path"]:
                        c["fov"] = self.override_fov

            # Write final JSON
            try:
                with open(output_json_path_5, 'w') as f:
                    json.dump(data, f, indent=2)
            except IOError as e:
                print(f"Error writing JSON file: {e}")
                sys.exit(1)

            # Step 27 & 28: Render & Extract 5
            render_output_path_5 = self.generate_render_output_path(self.output_json_path, 5, face_suffix)
            try:
                self.run_nerf_render(output_json_path_5, render_output_path_5, phase="5", face_suffix=face_suffix)
            except subprocess.CalledProcessError: continue

            ffmpeg_output_pattern_5 = self.generate_ffmpeg_output_pattern(self.output_json_path, 5, face_suffix)
            try:
                self.extract_frame_ffmpeg(render_output_path_5, ffmpeg_output_pattern_5, phase="5", face_suffix=face_suffix)
                
                rendered_image = self.generate_path(self.output_json_path, 5, ".jpg", is_image=True, suffix=face_suffix)
                final_image_path = f"{self.final_folder}/final_{face_suffix}.jpg"
                shutil.copy(rendered_image, final_image_path)
                print(f"Saved final image to {final_image_path}")
            except subprocess.CalledProcessError: continue

        # Clean up temp files
        for tmp_file in self.temp_files:
            try:
                os.remove(tmp_file)
            except OSError:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True, help="Path to camera_path_o.json")
    parser.add_argument("--splat", required=True, help="Path to gaussian splat model")
    parser.add_argument("--override", type=int, required=False, help="Override value")

    args = parser.parse_args()

    pipeline = Immersifeye(args.json, args.splat, args.override)
    pipeline.process()