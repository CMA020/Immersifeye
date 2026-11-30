# Immersifeye

Render a Gaussian splat model from a camera configuration specified in a JSON file.

## Command-line arguments

| Argument | Required | Description |
| --- | --- | --- |
| `--json` | Yes | Path to the JSON file that specifies the initial camera position and field of view (FOV). |
| `--splat` | Yes | Path to the Gaussian splat model. |
| `--override` | No | Integer FOV to use for rendering. Omit this argument to use the FOV specified in the JSON file. |

## Usage

Use the FOV from the JSON file.

```bash
python pipeline.py --json camera_path_o.json --splat /path/to/model.ply
```

Render with a different FOV.

```bash
python pipeline.py --json camera_path_o.json --splat /path/to/model.ply --override 90
```

Replace `pipeline.py` with the filename of your entry-point script.
