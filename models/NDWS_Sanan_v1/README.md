# NDWS Sanan v1 · Model verification

**English** · [Azərbaycanca](README.az.md)

Run the commands from this directory. Replace the example path with the absolute path to the team's NDWS data/processed folder. Use Python 3.10 or later. The package includes the model code, three checkpoints and saved validation scores. The dataset is separate.

## 1. Verify the saved predictions

The default check needs NumPy, val_x.npy and val_y.npy. It uses NDWS only and runs on a CPU.

~~~powershell
python -m pip install numpy
python check.py --data "D:/ndws/data/processed"
~~~

**Reference check passed** confirms that the 625 comparison tiles match expected.json. If validation checksums differ, check the dataset version and tile ordering. The holdout_tiles list in manifest.json uses zero-based indices. To evaluate all 1,877 validation tiles, run the following command.

~~~powershell
python check.py --data "D:/ndws/data/processed" --mode validation
~~~

## 2. Regenerate predictions from the weights

Inference also requires PyTorch and the original training statistics in stats.json. Activate the GPU environment if available. The script uses BF16 on supported CUDA devices and FP32 otherwise. Results can vary slightly with hardware and PyTorch versions.

~~~powershell
python check.py --data "D:/ndws/data/processed" --infer --mode validation
~~~

The output directory receives a JSON metrics file and an NPY score array. The bundled val_pred.npy contains float32 scores of shape [1877,64,64]. Each score already averages three sigmoid outputs. Do not apply a second sigmoid. These scores are uncalibrated.

The manifest identifies the model, weights, epochs, evaluation indices and frozen threshold sets. The model uses 12 normalized NDWS input channels plus proximity 1/(1+d) to today's nearest active fire. The YAML files specify repeat training runs. For training, install the dependencies in requirements.txt, place the train and validation files and stats.json under data/processed, then run python -m src.train --config seed_43.yaml for the first seed. Repeat with seeds 44 and 45. The selected weights for each run are in selected_by_ap_new/best.pt.

## 3. Interpret the reports

- **all** includes every known next-day target. The script excludes unknown labels marked −1.
- **new** requires a pixel known to be inactive today. **far** further requires a finite distance greater than five pixels from the nearest current fire.
- **auc_pr** is stepwise average precision. The script ranks the top 1% separately in each region and breaks ties reproducibly with seed 42.
- Each region has its own threshold for F1, IoU, precision and recall. The holdout and validation modes use thresholds fitted on 1,252 selection tiles. The remaining 625 tiles have been used for development comparisons. Full validation includes the selection tiles.
- The release process did not evaluate the test split. When the team is ready for final evaluation, --mode test runs inference on test_x.npy and test_y.npy using benchmark thresholds frozen on full validation. It never fits thresholds on test data.
- [Model comparison](comparison.md) and [training histories](comparison.json) document the baseline, dropout experiments, selection rule, seed variation and overfitting checks.
