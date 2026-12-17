# Beyond Accuracy: Reliability and Failure Analysis of Next-Day Wildfire Spread Prediction

Deep Learning final project (Track 2: Applied / domain research).
Team: Səbuhi, Sənan, Yaqub, Fərid.

**Sənan · NDWS v1**

- English · [Research report](docs/sanan_report.md) · [Experiment catalog](docs/sanan_catalog.md) · [Model weights and verification](models/NDWS_Sanan_v1/README.md)
- Azərbaycanca · [Tədqiqat hesabatı](docs/sanan_report.az.md) · [Sınaq kataloqu](docs/sanan_catalog.az.md) · [Model çəkiləri və yoxlama](models/NDWS_Sanan_v1/README.az.md)

**Research question:** how reliable are satellite-based wildfire spread models for real decisions, and under
which conditions (wind, terrain, vegetation) do they fail?

See the [experiment results](docs/experiment_results.md) for the NDWS benchmark, the WSTS+ distant-fire evaluation,
and the status of the published U-TAE comparison.

## Quick start

```bash
pip install -r requirements.txt        # Python >= 3.10; on the GPU server install the CUDA torch build (see requirements.txt)
python -m src.download_data            # ~2.2 GB zip from Kaggle, no login needed today (token only if Kaggle asks)
python -m src.reproduce                # (download) -> data -> tests -> EDA -> baselines -> all models
python -m src.reproduce --final-test   # + the one-time test-set evaluation (after the code freeze)
```

## Local prediction demo

With the project dependencies installed, start the Streamlit app from this directory:

```bash
python -m pip install "streamlit>=1.57,<2"
python -m streamlit run app.py
```

Select a validation tile or upload one raw `.npy` tile of shape `(12, 64, 64)` in the channel order below.
The demo shows today's observed fire mask, the next-day model scores, and the prediction mask at the chosen threshold.
You can download a sample input and the predicted score raster from the app.
The overlay view uses the tile's elevation and vegetation index as a shaded relief background. To view the prediction over satellite imagery,
upload a square PNG or JPG already aligned to the NDWS input tile's extent and orientation. The NDWS samples
have no geographic coordinates or RGB imagery, so the app cannot fetch or align satellite imagery automatically.

The demo runs on CPU and uses `runs/unet_focal_distance_aux_count/selected_by_ap_new/best.pt`
and `data/processed/stats.json`. Demo samples also require `data/processed/val_x.npy`.
These local artifacts are git-ignored. If the checkpoint is missing, prepare the dataset and run
`python -m src.train --config configs/unet_focal_distance_aux_count.yaml` in the training environment.

## Data

[Next Day Wildfire Spread](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread)
(Huot et al., 2022, Google Research). 64×64 km tiles at 1 km resolution, 12 input channels, target = fire mask on the next day.
No labeling needed. The Kaggle archive holds 19 TFRecord files (train 15, eval 2, test 2); together with the
converted arrays, budget about 8 GB of disk. `python -m src.prepare_data` converts the TFRecords to `.npy` (no TensorFlow needed) and writes
`docs/data_notes.md` locally (not in git), which records the confirmed channel names, split sizes, the share of
unknown (-1) pixels, missing weather pixels and the split-overlap check.

Confirmed on the real data (2026-12-02): 18,545 tiles (train 14,979 / val 1,877 / test 1,689), no overlap between
splits, no NaNs, 1.10% fire among valid train pixels, 2.35% unknown labels. In ~0.3% of pixels all weather channels
are stored as 0 (e.g. 0 K temperature). These pixels are treated as missing: they are excluded from the statistics and
set to the train mean (0 after normalization).

| idx | channel | meaning | idx | channel | meaning |
|---|---|---|---|---|---|
| 0 | elevation | terrain height | 6 | pr | precipitation |
| 1 | th | wind direction | 7 | pdsi | drought index |
| 2 | vs | wind speed | 8 | NDVI | vegetation |
| 3 | tmmn | min temperature | 9 | population | population density |
| 4 | tmmx | max temperature | 10 | erc | energy release component |
| 5 | sph | humidity | 11 | PrevFireMask | fire today (binary input) |

Target `FireMask`: 1 fire, 0 no fire, **-1 unknown → excluded from loss and metrics** through the `valid` mask.
Normalization: clip each channel to its train 0.1–99.9 percentile, then standardize with the **train-only** mean/std.

## Team interfaces (frozen on day 2)

| Component | Contract | Owner |
|---|---|---|
| Dataloader | `get_dataloaders()` → batches `(x, y, valid)`: x `(B,12,64,64)`, y `(B,1,64,64)`, valid `(B,1,64,64)` bool | Səbuhi |
| Model | `model(x)` → logits `(B,1,64,64)` | Sənan, Fərid |
| Metrics | `compute_metrics(prob, y, valid, threshold)` → precision, recall, f1, iou, auc_pr | Səbuhi |
| Run outputs | `runs/<name>/`: `config.yaml`, `best.pt`, `val_pred.npy`, `test_pred.npy`, `metrics.json` | everyone |
| Training | `python -m src.train --config configs/<name>.yaml` | Sənan |

```python
from src.data import get_dataloaders
from src.metrics import compute_metrics

loaders = get_dataloaders(batch_size=64, num_workers=4, crop_size=32, seed=42)  # test only with include_test=True
for x, y, valid in loaders["train"]:
    logits = model(x)
    loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * valid).sum() / valid.sum()

m = compute_metrics(torch.sigmoid(logits), y, valid, threshold=0.5)
```

Channel indices and the ablation groups (wind, temperature and humidity, NDVI, terrain, previous fire) are in
[`src/constants.py`](src/constants.py). Use those names and indices; don't hard-code them.

## Repository layout

```
src/            constants, download_data, tfrecord_io, prepare_data, data, metrics, baselines, eda, fake_data, reproduce
                (+ models/, train.py: Sənan; second models: Fərid; analysis/: Yaqub)
configs/        one YAML per experiment
tests/          pytest: metrics checked by hand, full pipeline on fake TFRecords
runs/           one folder per run (big .npy/.pt files are git-ignored)
results/        tables (markdown + csv)
report/         IEEE report: sections/, figures/, generated/ (numbers written by code)
```

## Baselines

* **Persistence:** tomorrow's fire = today's fire.
* **Logistic regression:** a linear model per pixel on the 12 normalized channels (`logreg`), and the same model
  with the 3×3 neighborhood mean of every channel added (`logreg_nbr`).

The decision threshold is picked on validation (max F1) and reused on test. Results go to `results/baselines_val.csv`.

| Model (validation) | Precision | Recall | F1 | IoU | AUC-PR |
|---|---|---|---|---|---|
| persistence | 0.261 | 0.187 | 0.218 | 0.122 | (binary, not comparable) |
| logreg | 0.292 | 0.179 | 0.222 | 0.125 | 0.091 |
| logreg_nbr | 0.251 | 0.248 | 0.250 | 0.143 | 0.103 |

## Rules

* The test set is evaluated **once**, after the code freeze (`--final-test`).
* Every result is compared with the baselines; seeds are fixed; configs are saved with every run.
* Branches `feat/<name>-<task>` with pull requests, reviewed crosswise (Səbuhi ↔ Sənan, Yaqub ↔ Fərid).
* `python -m pytest -q tests` must pass before merging.

## Developing without the real data

```bash
python -m src.fake_data --out data/raw_fake --tiles 64
python -m src.prepare_data --raw-dir data/raw_fake --out-dir data/processed_fake --notes data/processed_fake/notes.md
```
Then pass `data_dir="data/processed_fake"`. The fake values are random, so **never report them**.

## License / citation

Check the dataset license on the Kaggle page and cite: F. Huot et al., "Next Day Wildfire Spread: A Machine Learning
Dataset to Predict Wildfire Spreading From Remote-Sensing Data," *IEEE TGRS*, 2022.
