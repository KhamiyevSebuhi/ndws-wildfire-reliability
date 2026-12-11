"""Local demo for next-day NDWS wildfire prediction."""

from hashlib import blake2b
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from matplotlib import colormaps
from PIL import Image, ImageChops, ImageFilter, UnidentifiedImageError

from src.constants import INPUT_CHANNELS, N_CHANNELS, PREV_FIRE_IDX, SIZE
from src.data import FIRE_FEATURE_MODES, fire_features, load_stats, normalize
from src.models.unet import UNET


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
CHECKPOINT = ROOT / "runs" / "unet_focal_distance_aux_count" / "selected_by_ap_new" / "best.pt"
TILE_SHAPE = (N_CHANNELS, SIZE, SIZE)
MAX_UPLOAD_BYTES = np.prod(TILE_SHAPE) * 8 + 16_384
FIRE_FEATURE_MODE = "distance"
ELEVATION_IDX = INPUT_CHANNELS.index("elevation")
NDVI_IDX = INPUT_CHANNELS.index("NDVI")
DEMO_TILE_INDEX = 38


@st.cache_resource(show_spinner=False)
def load_predictor():
    stats = load_stats(DATA_DIR)
    model = UNET(
        in_channels=N_CHANNELS + FIRE_FEATURE_MODES[FIRE_FEATURE_MODE],
        auxiliary_count=True,
    )
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    return model.eval(), stats


@torch.inference_mode()
def predict(raw):
    model, stats = load_predictor()
    features = fire_features(raw, FIRE_FEATURE_MODE)
    inputs = np.concatenate((normalize(raw, stats), features), axis=0)
    return model(torch.from_numpy(inputs[None])).sigmoid()[0, 0].numpy()


def read_tile(contents):
    if len(contents) > MAX_UPLOAD_BYTES or not contents.startswith(b"\x93NUMPY"):
        raise ValueError("Bir raster saxlayan .npy faylı yüklə.")
    try:
        tile = np.load(BytesIO(contents), allow_pickle=False)
    except (ValueError, EOFError, OSError, OverflowError) as error:
        raise ValueError(".npy faylını oxumaq mümkün olmadı.") from error
    if tile.shape != TILE_SHAPE or tile.dtype.kind not in "iuf":
        raise ValueError(f"Faylın ölçüsü {TILE_SHAPE} olmalı və ədədi məlumat saxlamalıdır.")
    with np.errstate(over="ignore", invalid="ignore"):
        tile = tile.astype(np.float32, copy=False)
    if not np.isfinite(tile).all():
        raise ValueError("Rasterdə bütün dəyərlər sonlu ədəd olmalıdır.")
    if not np.isin(tile[PREV_FIRE_IDX], (-1, 0, 1)).all():
        raise ValueError("PrevFireMask kanalı yalnız -1, 0 və 1 qəbul edir.")
    return tile


def npy_bytes(array):
    buffer = BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def satellite_background(contents):
    with Image.open(BytesIO(contents)) as image:
        width, height = image.size
        if width != height or not SIZE <= width <= 4096:
            raise ValueError("Peyk şəkli kvadrat və 64–4096 piksel ölçüsündə olmalıdır.")
        if image.getexif().get(274, 1) != 1:
            raise ValueError("Şəklin istiqamətini rasterə uyğun düzəlt və yenidən saxla.")
        background = image.convert("RGB")
        background.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        return background


def terrain_background(raw):
    elevation = raw[ELEVATION_IDX].astype(np.float64)
    vegetation = raw[NDVI_IDX]
    low, high = np.percentile(vegetation, [2, 98])
    density = np.clip((vegetation - low) / max(high - low, 1), 0, 1)[..., None]
    ground = np.array([171, 151, 111])
    plants = np.array([66, 115, 83])
    color = ground + (plants - ground) * density

    # Exaggerate vertical relief so slopes remain visible at 1 km per cell.
    south, east = np.gradient(elevation, 80)
    shade = (0.7 + 0.5 * (south + east)) / np.sqrt(1 + south**2 + east**2)
    shaded = np.clip(color * (0.8 + 0.3 * shade[..., None]), 0, 255).astype(np.uint8)
    return Image.fromarray(shaded).resize((768, 768), Image.Resampling.BICUBIC)


def overlay_prediction(background, flagged, opacity):
    mask = Image.fromarray(flagged.astype(np.uint8) * 255).resize(background.size, Image.Resampling.NEAREST)
    fill = Image.new("RGB", background.size, (255, 83, 33))
    result = Image.composite(fill, background, mask.point(lambda value: round(value * opacity)))

    # Draw an inner edge at display resolution without expanding the predicted area.
    edge = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(3)))
    outline = Image.new("RGB", background.size, (255, 221, 113))
    return Image.composite(outline, result, edge.point(lambda value: round(value * min(1, opacity * 1.5))))


def show_overlay(raw, flagged):
    st.subheader("Xəritə üzərində proqnoz")
    source = st.radio("Xəritənin fonu", ("Relyef", "Peyk şəkli"), horizontal=True)
    if source == "Peyk şəkli":
        st.caption("Eyni sahəni eyni sərhədlər və istiqamətlə göstərən kvadrat PNG və ya JPG seç.")
        tile_id = blake2b(raw.tobytes(), digest_size=16).hexdigest()
        uploaded = st.file_uploader(
            "Peyk şəklini yüklə", type=("png", "jpg", "jpeg"), max_upload_size=20, key=f"satellite-{tile_id}"
        )
        if uploaded is None:
            return
        try:
            background = satellite_background(uploaded.getvalue())
        except ValueError as error:
            st.error(str(error))
            return
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            st.error("Peyk şəklini oxumaq mümkün olmadı.")
            return
        caption = "Narıncı sahə · Sabah üçün yanğın proqnozu"
    else:
        background = terrain_background(raw)
        caption = "Fon · Relyef və bitki örtüyü (NDVI) | Narıncı sahə · Sabah üçün yanğın proqnozu"

    opacity = st.slider("Maskanın rəng intensivliyi", 0.0, 1.0, 0.65, 0.05, key="overlay_opacity")
    st.image(overlay_prediction(background, flagged, opacity), caption=caption, width=768)


def main():
    st.set_page_config(page_title="Yanğının yayılması", layout="wide")
    st.title("Meşə yanğınının yayılma proqnozu")
    st.write("64 × 64 km sahə üzrə növbəti günün yanğın xəritəsini yoxla.")
    st.caption("Tədqiqat demosu · U-Net · Hər piksel təxminən 1 km²")

    source = st.radio("Giriş məlumatı", ("Validasiya nümunəsi", "Öz faylın"), horizontal=True)
    if source == "Validasiya nümunəsi":
        try:
            samples = np.load(DATA_DIR / "val_x.npy", mmap_mode="r")
        except OSError:
            st.error("Validasiya nümunələri üçün data/processed/val_x.npy faylı lazımdır.")
            return
        index = st.number_input("Nümunə indeksi", 0, len(samples) - 1, value=min(DEMO_TILE_INDEX, len(samples) - 1))
        raw = samples[index]
        st.download_button("Nümunəni endir (.npy)", npy_bytes(raw), f"ndws-{index}.npy")
    else:
        st.caption(f"Normallaşdırılmamış giriş · {TILE_SHAPE} · Kanallar aşağıdakı ardıcıllıqla")
        with st.expander("Kanal ardıcıllığı"):
            st.code("\n".join(f"{i}  {name}" for i, name in enumerate(INPUT_CHANNELS)))
        uploaded = st.file_uploader("Raster faylı", type="npy", max_upload_size=1)
        if uploaded is None:
            return
        try:
            raw = read_tile(uploaded.getvalue())
        except ValueError as error:
            st.error(str(error))
            return

    if st.button("Proqnoz al", type="primary"):
        try:
            with st.spinner("Model proqnoz hesablayır…"):
                scores = predict(raw)
        except FileNotFoundError as error:
            path = Path(error.filename).relative_to(ROOT)
            st.error(f"Proqnoz üçün bu fayl lazımdır: {path}")
            return
        st.session_state.prediction = (npy_bytes(raw), scores)

    prediction = st.session_state.get("prediction")
    if prediction is None or prediction[0] != npy_bytes(raw):
        return
    scores = prediction[1]
    threshold = st.slider("Yanğın maskası üçün hədd", 0.0, 1.0, 0.35, 0.01)
    previous = raw[PREV_FIRE_IDX]
    flagged = scores >= threshold
    show_overlay(raw, flagged)

    palette = np.array([[24, 35, 42], [246, 137, 55], [109, 126, 138]], dtype=np.uint8)
    today_image = palette[previous.astype(int)]
    score_image = colormaps["inferno"](scores, bytes=True)[..., :3]

    for column, title, raster, legend in zip(
        st.columns(3),
        ("Bugünkü yanğın", "Sabah üçün model skoru", "Sabah üçün proqnoz maskası"),
        (today_image, score_image, palette[flagged.astype(int)]),
        ("Narıncı: yanğın · Boz: müşahidə yoxdur", "Tünd: 0 · Açıq: 1", "Narıncı: skor seçilmiş həddə çatıb"),
    ):
        with column:
            st.subheader(title)
            st.image(np.repeat(np.repeat(raster, 4, axis=0), 4, axis=1), caption=legend, width="stretch")

    all_fire, new_fire = st.columns(2)
    all_fire.metric("Proqnoz maskasındakı piksel", int(flagged.sum()))
    new_fire.metric("Bugün yanğın müşahidə olunmayan işarəli piksel", int((flagged & (previous == 0)).sum()))
    st.download_button("Model skorlarını endir (.npy)", npy_bytes(scores), "ndws-scores.npy")


if __name__ == "__main__":
    main()
