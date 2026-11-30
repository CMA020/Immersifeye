import subprocess
import tempfile
import os
from config import METRIC_ANY_DIR
from utils.io_helpers import write_single_bbox

def run_metric_anything_depth(image_path, bbox, temp_tracker):
    with tempfile.NamedTemporaryFile(suffix='.bbox', delete=False) as tmp_bbox:
        temp_tracker.append(tmp_bbox.name)
        write_single_bbox(tmp_bbox.name, bbox)

    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, dir=METRIC_ANY_DIR) as tmp_py:
        temp_tracker.append(tmp_py.name)
        tmp_py.write(f"""
from get_depth_args import get_box_depth
depth = get_box_depth('{image_path}', '{tmp_bbox.name}')
print('DAC:', float(depth[0]) if isinstance(depth, (list, tuple)) else float(depth))
""")
        script_path = tmp_py.name

    cmd = f'bash -c "source /home/cma/miniconda3/etc/profile.d/conda.sh && conda activate metric_any && python {script_path}"'
    res = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True, cwd=METRIC_ANY_DIR)
    
    for line in res.stdout.splitlines():
        if line.startswith("DAC:"): return float(line.split(":")[1].strip())
    return None