import os
import sys
import json
import shutil
import argparse
import numpy as np

import config as cfg
from utils import geometry as geo, io_helpers as io
from engines.face_recognizer import FaceEngine
from engines.nerf_renderer import run_nerf_render, extract_frame_ffmpeg
from engines.pose_3ddfa import generate_3ddfa_boxes, get_3ddfa_face_pose
from engines.metric_depth import run_metric_anything_depth


class ImmersifeyePipeline:
    def __init__(self, input_json_path, model_path, override_fov=None):
        self.input_json = input_json_path
        self.model_path = model_path
        self.override_fov = override_fov
        self.temp_files = []

        self.final_folder = os.path.dirname(self.input_json)
        self.face_engine = FaceEngine()

        # Workspace init
        os.makedirs(cfg.BASE_DUMP_DIR, exist_ok=True)
        self.working_json = os.path.join(cfg.BASE_DUMP_DIR, os.path.basename(self.input_json))
        shutil.copy(self.input_json, self.working_json)

        self._sanitize_initial_json()
        self.fov_var = self._get_starting_fov()

        self.path_json_1 = os.path.join(cfg.BASE_DUMP_DIR, "camera_path_1.json")
        self.img_0 = os.path.join(cfg.BASE_DUMP_DIR, "oframe_0001.jpg")

    def _sanitize_initial_json(self):
        with open(self.working_json, 'r') as f: d = json.load(f)
        for p in d.get("camera_path", []):
            if "camera_to_world" in p:
                p["camera_to_world"] = geo.set_roll_to_ninety(p["camera_to_world"])
        with open(self.working_json, 'w') as f: json.dump(d, f, indent=2)

    def _get_starting_fov(self):
        with open(self.working_json, 'r') as f: d = json.load(f)
        if "keyframes" in d and d["keyframes"]: return float(d["keyframes"][0]["fov"])
        return cfg.DEFAULT_FOV

    def run(self):
        try:
            # --- FRAME 0: BASELINE ---
            run_nerf_render(self.model_path, self.working_json, os.path.join(cfg.BASE_DUMP_DIR, "0.mp4"))
            extract_frame_ffmpeg(os.path.join(cfg.BASE_DUMP_DIR, "0.mp4"), self.img_0)
            generate_3ddfa_boxes(self.img_0)

            orig_bboxes = io.read_all_bboxes(self.img_0 + ".bbox")
            if not orig_bboxes:
                print("Aborting: Zero faces detected in baseline render."); sys.exit(1)

            orig_face_crops = [io.crop_face(self.img_0, box, self.temp_files) for box in orig_bboxes]

            # --- PHASE 1: STEP Z (+0.1) ---
            with open(self.working_json, 'r') as f: data = json.load(f)
            for kf in data.get("keyframes", []):
                kf["matrix"] = geo.modify_matrix_z(kf["matrix"], 0.1)
            for cp in data.get("camera_path", []):
                cp["camera_to_world"] = geo.modify_matrix_z_list(cp["camera_to_world"], 0.1)
            with open(self.path_json_1, 'w') as f: json.dump(data, f, indent=2)

            mp4_1 = io.generate_render_output_path(self.path_json_1, 1)
            run_nerf_render(self.model_path, self.path_json_1, mp4_1)
            extract_frame_ffmpeg(mp4_1, io.generate_ffmpeg_output_pattern(self.path_json_1, 1))
            
            img_1 = io.generate_path(self.path_json_1, 1, ".jpg", is_image=True)
            generate_3ddfa_boxes(img_1)
            bboxes_1 = io.read_all_bboxes(io.generate_path(self.path_json_1, 1, ".bbox"))

            # --- CHRONOLOGICAL PER-FACE LOOP ---
            for idx, orig_crop_path in enumerate(orig_face_crops):
                fsuf = f"_face{idx+1}"
                print(f"\n---> Commencing pipeline for Face #{idx+1}")

                match_box_1, _, _ = self.face_engine.find_matching_face(orig_crop_path, bboxes_1, img_1, self.temp_files, phase=1)
                if not match_box_1: continue

                # STEP 2: Y-Offset tracking
                y_center_0 = (orig_bboxes[idx][1] + orig_bboxes[idx][3]) / 2
                y_center_1 = (match_box_1[1] + match_box_1[3]) / 2
                y_diff = y_center_1 - y_center_0
                
                y_const = (0.1 / y_diff) if abs(y_diff) > 1e-6 else 0.0
                z_incr_2 = -((y_center_0 - (cfg.FRAME_HEIGHT / 2)) * y_const) if abs(y_diff) > 1e-6 else 0.1

                json_2 = io.generate_path(self.path_json_1, 2, ".json", suffix=fsuf)
                with open(self.working_json, 'r') as f: d2 = json.load(f)
                for cp in d2["camera_path"]: cp["camera_to_world"] = geo.modify_matrix_z_list(cp["camera_to_world"], z_incr_2)
                with open(json_2, 'w') as f: json.dump(d2, f, indent=2)

                mp4_2 = io.generate_render_output_path(self.path_json_1, 2, fsuf)
                run_nerf_render(self.model_path, json_2, mp4_2)
                extract_frame_ffmpeg(mp4_2, io.generate_ffmpeg_output_pattern(self.path_json_1, 2, fsuf))

                img_2 = io.generate_path(self.path_json_1, 2, ".jpg", is_image=True, suffix=fsuf)
                generate_3ddfa_boxes(img_2)
                bboxes_2 = io.read_all_bboxes(io.generate_path(self.path_json_1, 2, ".bbox", suffix=fsuf))

                match_box_2, _, _ = self.face_engine.find_matching_face(orig_crop_path, bboxes_2, img_2, self.temp_files, phase=2)
                if not match_box_2: continue

                # STEP 3: X-Offset -> Yaw rotation (D)
                x_center_2 = (match_box_2[0] + match_box_2[2]) / 2
                D = (x_center_2 - (cfg.FRAME_WIDTH/2)) * self.fov_var * -1 / cfg.FRAME_WIDTH * 1.5

                json_3 = io.generate_path(self.path_json_1, 3, ".json", suffix=fsuf)
                with open(json_2, 'r') as f: d3 = json.load(f)
                for cp in d3["camera_path"]: cp["camera_to_world"] = geo.rotate_matrix_z_list(cp["camera_to_world"], D)
                with open(json_3, 'w') as f: json.dump(d3, f, indent=2)

                mp4_3 = io.generate_render_output_path(self.path_json_1, 3, fsuf)
                run_nerf_render(self.model_path, json_3, mp4_3)
                extract_frame_ffmpeg(mp4_3, io.generate_ffmpeg_output_pattern(self.path_json_1, 3, fsuf))

                img_3 = io.generate_path(self.path_json_1, 3, ".jpg", is_image=True, suffix=fsuf)
                generate_3ddfa_boxes(img_3)
                match_box_3, _, best_crop_3 = self.face_engine.find_matching_face(
                    orig_crop_path, io.read_all_bboxes(io.generate_path(self.path_json_1, 3, ".bbox", suffix=fsuf)), img_3, self.temp_files, phase=3
                )

                if not match_box_3: continue
                saved_face_crop = os.path.join(os.path.dirname(img_3), "face0.jpg")
                shutil.copy(best_crop_3, saved_face_crop)

                # STEP 4: Metric Depth Translation
                depth_val = run_metric_anything_depth(img_3, match_box_3, self.temp_files)
                if not depth_val: continue

                with open(json_3, 'r') as f: d3_data = json.load(f)
                R_mat = np.array(d3_data["camera_path"][0]["camera_to_world"]).reshape(4, 4)[:3, :3]
                z_vec = R_mat[:, 2] / np.linalg.norm(R_mat[:, 2])
                z_vec_xy = z_vec[:2] / (np.linalg.norm(z_vec[:2]) or 1)
                
                theta_deg = np.degrees(np.arctan2(z_vec_xy[1], z_vec_xy[0])) % 360
                mag = depth_val if 0 <= theta_deg <= 180 else -depth_val
                if 0 <= theta_deg <= 180: z_vec_xy *= -1

                json_4 = io.generate_path(self.path_json_1, 4, ".json", suffix=fsuf)
                with open(json_3, 'r') as f: d4 = json.load(f)
                for cp in d4["camera_path"]: cp["camera_to_world"] = geo.translate_matrix_xyz_list(cp["camera_to_world"], mag * z_vec_xy[0], mag * z_vec_xy[1], 0.0)
                with open(json_4, 'w') as f: json.dump(d4, f, indent=2)

                mp4_4 = io.generate_render_output_path(self.path_json_1, 4, fsuf)
                run_nerf_render(self.model_path, json_4, mp4_4)
                extract_frame_ffmpeg(mp4_4, io.generate_ffmpeg_output_pattern(self.path_json_1, 4, fsuf))

                # STEP 5: Inverse Head-Pose alignment
                rel_yaw, rel_pitch, _ = get_3ddfa_face_pose(saved_face_crop, self.temp_files)

                json_5 = io.generate_path(self.path_json_1, 5, ".json", suffix=fsuf)
                with open(json_4, 'r') as f: d5 = json.load(f)

                ry_rad = -1 * np.deg2rad(rel_yaw + 180)
                rp_rad = np.deg2rad(rel_pitch)

                Ry = np.array([[np.cos(ry_rad), 0, np.sin(ry_rad)], [0, 1, 0], [-np.sin(ry_rad), 0, np.cos(ry_rad)]])
                Rx = np.array([[1, 0, 0], [0, np.cos(rp_rad), -np.sin(rp_rad)], [0, np.sin(rp_rad), np.cos(rp_rad)]])
                R_rel = Ry @ Rx

                for cp in d5["camera_path"]:
                    mat = np.array(cp["camera_to_world"]).reshape(4, 4)
                    new_mat = np.eye(4)
                    new_mat[:3, :3] = mat[:3, :3] @ R_rel
                    new_mat[:3, 3] = mat[:3, 3]
                    cp["camera_to_world"] = new_mat.flatten().tolist()
                    if self.override_fov: cp["fov"] = self.override_fov

                with open(json_5, 'w') as f: json.dump(d5, f, indent=2)

                mp4_5 = io.generate_render_output_path(self.path_json_1, 5, fsuf)
                run_nerf_render(self.model_path, json_5, mp4_5)
                extract_frame_ffmpeg(mp4_5, io.generate_ffmpeg_output_pattern(self.path_json_1, 5, fsuf))

                final_generated_img = io.generate_path(self.path_json_1, 5, ".jpg", is_image=True, suffix=fsuf)
                dest_path = os.path.join(self.final_folder, f"final{fsuf}.jpg")
                shutil.copy(final_generated_img, dest_path)
                print(f"[SUCCESS] Subject output saved to: {dest_path}")

        finally:
            print("\nCleaning up temporary workspace artifacts...")
            for tmp in self.temp_files:
                try: os.remove(tmp)
                except OSError: pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True, help="Path to camera_path_o.json")
    parser.add_argument("--splat", required=True, help="Path to gaussian splat model")
    parser.add_argument("--override", type=int, required=False, help="Override FOV value")

    args = parser.parse_args()
    pipe = ImmersifeyePipeline(args.json, args.splat, args.override)
    pipe.run()