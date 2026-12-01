"""Single source of truth for channel order and dataset layout.

Everyone (dataloader, models, ablation, analysis) must use these names and this
order. Channel names follow the original Google "Next Day Wildfire Spread" export.
"""

# Input channels, in the exact order of x[:, c, :, :]
INPUT_CHANNELS = [
    "elevation",     # 0  terrain height (m)
    "th",            # 1  wind direction (degrees)
    "vs",            # 2  wind speed (m/s)
    "tmmn",          # 3  min temperature (K)
    "tmmx",          # 4  max temperature (K)
    "sph",           # 5  specific humidity (kg/kg)
    "pr",            # 6  precipitation (mm)
    "pdsi",          # 7  Palmer drought severity index
    "NDVI",          # 8  vegetation index
    "population",    # 9  population density
    "erc",           # 10 energy release component (fire danger)
    "PrevFireMask",  # 11 fire mask on day t (binary input, not normalized)
]
TARGET = "FireMask"  # fire mask on day t+1: 1 fire, 0 no fire, -1 unknown

PREV_FIRE_IDX = INPUT_CHANNELS.index("PrevFireMask")

# Missing weather data: in ~0.3% of train pixels every GRIDMET weather channel is exactly 0
# at the same pixels (confirmed on the real data, 2026-12-02). 0 K is impossible, so a pixel
# with max temperature below MISSING_TEMP_K counts as "weather missing": it is left out of the
# normalization statistics and set to the train mean (0 after normalization).
WEATHER_CHANNELS = ["th", "vs", "tmmn", "tmmx", "sph", "erc"]
WEATHER_IDX = [INPUT_CHANNELS.index(c) for c in WEATHER_CHANNELS]
TMMX_IDX = INPUT_CHANNELS.index("tmmx")
MISSING_TEMP_K = 200.0
N_CHANNELS = len(INPUT_CHANNELS)
SIZE = 64  # tiles are 64 x 64 pixels at 1 km

# Channel groups for the input ablation (Sənan) and failure analysis (Yaqub)
CHANNEL_GROUPS = {
    "wind": ["th", "vs"],
    "temp_humidity": ["tmmn", "tmmx", "sph"],
    "vegetation": ["NDVI"],
    "terrain": ["elevation"],
    "prev_fire": ["PrevFireMask"],
    "drought_danger": ["pdsi", "erc", "pr"],
    "population": ["population"],
}

# Raw TFRecord file name keyword -> our split name
SPLIT_FILE_KEYS = {"train": "train", "val": "eval", "test": "test"}
SPLITS = ["train", "val", "test"]

UNKNOWN = -1
