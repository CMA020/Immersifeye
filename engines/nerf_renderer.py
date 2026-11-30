import subprocess
import sys
import os
from config import NERFSTUDIO_DIR, RENDER_SCRIPT_PATH

def run_nerf_render(model_path, camera_path_json, output_video_path):
    cmd = (
        f'bash -c "source /home/cma/miniconda3/etc/profile.d/conda.sh && '
        f'conda activate nerfstudio && '
        f'python {RENDER_SCRIPT_PATH} camera-path '
        f'--model-path {model_path} '
        f'--camera-path-filename {camera_path_json} '
        f'--output-path {output_video_path}"'
    )
    subprocess.run(cmd, shell=True, check=True, cwd=NERFSTUDIO_DIR)

def extract_frame_ffmpeg(input_video, output_pattern):
    subprocess.run(["ffmpeg", "-y", "-i", input_video, "-vf", "fps=1", output_pattern], check=True)