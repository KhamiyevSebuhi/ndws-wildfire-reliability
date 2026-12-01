# Download the Next Day Wildfire Spread TFRecords from Kaggle into data\raw\ (Windows).
# Needs a Kaggle API token: https://www.kaggle.com/settings -> "Create New Token",
# save it as %USERPROFILE%\.kaggle\kaggle.json. Never commit kaggle.json.
$ErrorActionPreference = "Stop"
python -m src.download_data
