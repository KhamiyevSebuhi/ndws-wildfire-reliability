# Reproducing Səbuhi's FireComp training supplements

This optional data-preparation workflow produces the two train mixes used in
the FireComp experiments. Səbuhi Khamiyev prepared the mask archives and
launchers. Keep each mix in its own run and compare on the same 1,877 NDWS
validation tiles.

| Variant | NDWS train | FireComp train | Total train |
| --- | ---: | ---: | ---: |
| 22511 | 14,979 | 7,532 | 22,511 |
| 32952 | 14,979 | 17,973 | 32,952 |

## Prepare the mask archives

The analysis used the [FireComp next_day_v3 release](https://huggingface.co/datasets/justuskarlsson/FireComp/tree/main/next_day_v3)
(CC BY 4.0) and the [Next Day Wildfire Spread dataset](https://arxiv.org/abs/2112.02447).
Download `splits/train.jsonl`, `splits/val.jsonl`, and both `dataset_4.h5`
and `dataset_4.json` into a local `next_day_v3` directory. Keep the `splits`
subdirectory. For the larger mix also download `dataset_3.h5` and
`dataset_3.json`. The two HDF5 files together use about 39.3 GB. The exporter
verifies the files against the exact SHA-256 digests used in the experiments.

From the repository root, use Python 3.11+ with the project's NumPy
dependency and install `h5py` and `hdf5plugin` in the same environment.
If you already have the corresponding mask archive from the team handoff,
start at the next section.

```sh
python -m pip install h5py==3.16.0 hdf5plugin==7.1.0
python -m tools.sebuhi_firecomp.export_masks --source data/next_day_v3 --output data/firecomp_ndws_masks.npz
python -m tools.sebuhi_firecomp.export_masks --source data/next_day_v3 --expanded --output data/firecomp_ndws_masks_32952.npz
```

The exporter selects official FireComp train vegetation-fire tiles dated 2021
or later, removing fire IDs present in the FireComp vegetation validation
split. The larger mix appends 10,441 tiles after the original 7,532. It
preserves the original multiplicity of mask pairs so the archived experiments
can be reproduced. Dataset selection uses metadata keys, which can be distinct
even when two mask pairs have identical values.

FireComp native pixel centers are assigned to 1 km cells in the central
64 km square. A cell is positive if an observed subpixel contains fire.
A negative cell requires full observation. Other cells are unknown.
The input mask uses today's observation status. The target uses observation
status from both days.

## Build the mixed NDWS arrays

Prepare the original NDWS `data/processed` directory using the project
pipeline. Run either command, selecting a fresh output directory.

```sh
python -m tools.sebuhi_firecomp.build --ndws data/processed --firecomp data/firecomp_ndws_masks.npz --expected-firecomp 7532 --output data/ndws_firecomp_22511
python -m tools.sebuhi_firecomp.build --ndws data/processed --firecomp data/firecomp_ndws_masks_32952.npz --expected-firecomp 17973 --output data/ndws_firecomp_32952
```

Only the current fire mask is a measured predictor in the supplemental rows.
The 11 environmental features receive neutral values under NDWS train
normalization. The raw maximum-temperature sentinel keeps derived wind
features from treating missing wind as measured wind. This input difference
can help a model distinguish the sources and can affect validation results.
Original NDWS train rows keep their original values. Validation and train
statistics are copied byte for byte. This workflow uses the train and
validation arrays. Keep the original test split for separate final evaluation.

## Launch a comparison

On Windows, use the same CUDA Python environment as the original run, from
the branch or checkout with your model config. The launcher builds the arrays
if needed and starts training under a new run name.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\sebuhi_firecomp\run.ps1 -Model Ferid -Variant 32952 -MaskArchive .\data\firecomp_ndws_masks_32952.npz
```

Use `-Model Sanan` for the distance/auxiliary-count U-Net configuration
on Sənan's branch. Use `-Variant 22511` with the first mask archive to run
the smaller mix. The pretrained SegFormer requires the same ImageNet
initialization as the reference run. The existing data and run folders are
preserved.

Use the same model configuration and seed as the NDWS-only reference.
Compare AP, new-fire AP and recall at an equal alert budget on NDWS validation.
Equal epochs imply different numbers of optimizer updates, so include the
update count when reporting the comparison.
