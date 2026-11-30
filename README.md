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

## Example video

[Watch or download the example video](docs/media/frame2_2.mp4), copied from `/home/cma/splat_vids/frame2_2.mp4`.

## Final rendered result

![Final rendered result](docs/media/final__face1_og.jpg)

Source: `/home/cma/immersifeye_tests/2_2/final__face1_og.jpg`.
