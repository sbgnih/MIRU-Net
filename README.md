# MIRU-Net

## Partial release

This repository contains selected scripts, measurement files, checkpoints and evaluation resources for MIRU-Net. The complete source code and dataset will be released here after the paper is accepted for publication.

## Included files

- `train1.py` and `inference.py` show the training and reconstruction workflows.
- `miru_flops.py` provides operation counting with PyTorch.
- `data/` contains the supplied measurements and array geometry. `logs_NRSLIM/` contains checkpoints and training curves. `inference_result/` contains example figures.
- `MIRU_metrics/` contains the MATLAB evaluation script and updated back-projection references.

The training and inference scripts import `NRSLIM_NET_san` and `NRSLIM_UNet`. These model definitions are reserved for the full release. The checkpoints alone cannot run the model. The Python scripts also use PyTorch, NumPy, SciPy, h5py and Matplotlib.

## Evaluate existing reconstructions

Use MATLAB with Image Processing Toolbox. Supply at least one reconstruction MAT file containing an 81 × 81 array named `enhanced_img`. The example PNGs are for viewing only. Place MAT files in `MIRU_metrics/results/` using these names.

| Target | File |
| --- | --- |
| Wrench | banshou48.mat |
| Plane | plane.mat |
| Tower | tower2.mat |
| Wire stripper | lockingpliers.mat |

From the repository root, run `run('MIRU_metrics/evaluate_2D.m')`. The script writes `MIRU_metrics/metrics_2D.csv`. Use these scores for comparison with the paper because the Python scripts use earlier reference images.
