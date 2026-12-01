#!/usr/bin/env bash
# Download the Next Day Wildfire Spread TFRecords from Kaggle into data/raw/.
# Needs a Kaggle API token: https://www.kaggle.com/settings -> "Create New Token",
# put kaggle.json in ~/.kaggle/ (chmod 600) or export KAGGLE_USERNAME / KAGGLE_KEY.
set -euo pipefail
python -m src.download_data
