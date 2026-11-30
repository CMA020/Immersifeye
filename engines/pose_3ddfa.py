import subprocess
import tempfile
import os
import sys
import numpy as np
from config import THREEDDFA_DIR

def generate_3ddfa_boxes(image_path):
    cmd = (
        f'bash -c "source /home/cma/miniconda3/etc/profile.d/conda.sh && '
        f'conda activate 3ddfav3 && '
        f'python gen_boxes_arg.py --path {image_path} --scale 125"'
    )
    subprocess.run(cmd, shell=True, check=True, cwd=THREEDDFA_DIR)

def get_3ddfa_face_pose(face_path, temp_tracker):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, dir=THREEDDFA_DIR) as tmp:
        temp_tracker.append(tmp.name)
        tmp.write(f"""
import sys, numpy as np
from demo_immerse import get_face_pose
angles = get_face_pose('{face_path}')
print('YPR:', np.degrees(angles['yaw']), np.degrees(angles['pitch']), np.degrees(angles['roll']))
""")
        script_path = tmp.name

    cmd = f'bash -c "source /home/cma/miniconda3/etc/profile.d/conda.sh && conda activate 3ddfav3 && python {script_path}"'
    res = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True, cwd=THREEDDFA_DIR)
    
    for line in res.stdout.splitlines():
        if line.startswith("YPR:"):
            parts = line.split()[1:]
            return float(parts[0]), float(parts[1]), float(parts[2])
    raise ValueError("Failed to parse 3DDFA pose")