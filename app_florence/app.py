from pathlib import Path
import re
import h5py
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import streamlit as st

# --- SEITEN-KONFIGURATION ---
st.set_page_config(
    page_title="EcoLens - TM Gate & Florenz",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- SESSION STATE INITIALISIERUNG ---
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "scan"
if "scan_history" not in st.session_state:
    st.session_state.scan_history = []
if "last_ocr_text" not in st.session_state:
    st.session_state.last_ocr_text = ""
if "last_uploaded_name" not in st.session_state:
    st.session_state.last_uploaded_name = None
if "show_read_text" not in st.session_state:
    st.session_state.show_read_text = False
if "show_evaluation" not in st.session_state:
    st.session_state.show_evaluation = False

# --- MOBILE-APP CSS ---
st.markdown(
    """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.stApp {
    background-color: #e6eee9;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
}

.block-container {
    max-width: 440px !important;
    padding-top: 1.2rem !important;
    padding-bottom: 6.5rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
    background: linear-gradient(180deg, #f7faf8 0%, #edf4f0 100%);
    min-height: 100vh;
    box-shadow: 0 0 40px rgba(27, 48, 38, 0.08);
}

.app-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.4rem 0.2rem 1rem 0.2rem;
    border-bottom: 1px solid #dce8e1;
    margin-bottom: 1.2rem;
}
.app-title {
    font-size: 1.45rem;
    font-weight: 800;
    color: #1b3026;
    letter-spacing: -0.5px;
    margin: 0;
}
.app-badge {
    background-color: #d8ebe1;
    color: #2d4a3e;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 20px;
}

.scan-card {
    background: #ffffff;
    border-radius: 24px;
    padding: 20px 18px;
    text-align: center;
    box-shadow: 0 8px 24px rgba(45, 74, 62, 0.07);
    border: 1px solid #e1ede6;
    margin-bottom: 1rem;
}
.scan-icon-circle {
    width: 58px;
    height: 58px;
    background: #edf5f0;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 10px auto;
    font-size: 26px;
}

/* --- VISUELLE TÜRSTEHER-PIPELINE --- */
.gate-card {
    background: #ffffff;
    border-radius: 22px;
    padding: 16px;
    border: 1px solid #dce8e1;
    box-shadow: 0 8px 22px rgba(27, 48, 38, 0.06);
    margin: 12px 0 14px 0;
}
.gate-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.78rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: #5c7a6c;
    margin-bottom: 10px;
}
.stage-box {
    border-radius: 14px;
    padding: 11px 13px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
}
.stage-left {
    display: flex;
    flex-direction: column;
}
.stage-title {
    font-size: 0.88rem;
    font-weight: 700;
}
.stage-sub {
    font-size: 0.75rem;
    opacity: 0.9;
    margin-top: 2px;
    word-break: break-word;
}
.stage-pill {
    font-size: 0.74rem;
    font-weight: 800;
    padding: 4px 10px;
    border-radius: 999px;
    white-space: nowrap;
}
.stage-pass {
    background: #e8f5e9;
    border: 1px solid #c8e6c9;
    color: #1b5e20;
}
.stage-pass .stage-pill {
    background: #2e7d32;
    color: #ffffff;
}
.stage-stop {
    background: #ffebee;
    border: 1px solid #ffcdd2;
    color: #b71c1c;
}
.stage-stop .stage-pill {
    background: #c62828;
    color: #ffffff;
}
.stage-wait {
    background: #f4f7f5;
    border: 1px solid #e0e8e3;
    color: #5c7a6c;
}
.stage-wait .stage-pill {
    background: #dfe8e3;
    color: #466154;
}
.connector-arrow {
    text-align: center;
    font-size: 0.82rem;
    font-weight: 700;
    padding: 5px 0;
}
.connector-open {
    color: #2e7d32;
}
.connector-closed {
    color: #c62828;
}
.connector-neutral {
    color: #7b9689;
}

.result-card {
    background: #ffffff;
    border-radius: 22px;
    padding: 20px;
    box-shadow: 0 8px 25px rgba(27, 48, 38, 0.08);
    border: 1px solid #dfece5;
    margin-top: 10px;
}
.score-pill {
    display: inline-block;
    padding: 5px 12px;
    border-radius: 12px;
    font-weight: 700;
    font-size: 0.82rem;
    margin-bottom: 8px;
}
.leaf-rating {
    font-size: 1.15rem;
    letter-spacing: 2px;
    margin-top: 6px;
}

.stButton>button {
    background-color: #2d4a3e !important;
    color: #ffffff !important;
    border-radius: 14px !important;
    border: none !important;
    font-weight: 600 !important;
    padding: 0.6rem 0.5rem !important;
    width: 100%;
    font-size: 0.9rem;
}
.stButton>button:hover {
    background-color: #1e332a !important;
}

[data-testid="stFileUploader"] {
    background-color: #ffffff;
    border-radius: 18px;
    padding: 10px;
    border: 1.5px dashed #a7c7b7;
}

.bottom-nav-container {
    position: fixed;
    bottom: 0;
    left: 50%;
    transform: translateX(-50%);
    width: 100%;
    max-width: 440px;
    background: rgba(255, 255, 255, 0.98);
    backdrop-filter: blur(12px);
    border-top: 1px solid #dce8e1;
    padding: 10px 16px 16px 16px;
    z-index: 9999;
    box-shadow: 0 -4px 20px rgba(0,0,0,0.08);
}
</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# STUFE 1: TEACHABLE-MACHINE-TÜRSTEHER (ETIKETT VS. KLEIDUNG)
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
TM_DIR = BASE_DIR / "tm_model"
TM_MODEL_PATH = TM_DIR / "keras_model.h5"
TM_LABELS_PATH = TM_DIR / "labels.txt"
ETIKETT_SCHWELLE = 0.60


def _lese_kopf_info_aus_h5(pfad: Path, labels: list[str]) -> tuple[int, int]:
    """Ermittelt Hidden-Units und Klassenanzahl aus den 2D-Matrizen in keras_model.h5."""
    num_classes = len(labels) if labels else 2
    hidden_units = 100

    try:
        with h5py.File(str(pfad), "r") as f:
            mw = f.get("model_weights")
            if mw is not None:
                matrices_2d: list[tuple[int, int]] = []

                def _finde_2d(grp):
                    for _, item in grp.items():
                        if isinstance(item, h5py.Dataset) and item.ndim == 2:
                            matrices_2d.append(tuple(item.shape))
                        elif isinstance(item, h5py.Group):
                            _finde_2d(item)

                _finde_2d(mw)
                kopf_mats = [s for s in matrices_2d if s[0] >= 64]
                if len(kopf_mats) >= 2:
                    hidden_units = int(kopf_mats[-2][1])
                    if not labels:
                        num_classes = int(kopf_mats[-1][1])
                elif len(kopf_mats) == 1 and not labels:
                    num_classes = int(kopf_mats[-1][1])
    except Exception:
        pass

    return hidden_units, num_classes


def _baue_tm_modell(hidden_units: int, num_classes: int):
    try:
        import keras
        from keras import layers
    except Exception:
        from tensorflow import keras
        from tensorflow.keras import layers

    backbone = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None,
        pooling="avg",
    )
    inputs = keras.Input(shape=(224, 224, 3))
    x = backbone(inputs, training=False)
    x = layers.Dense(hidden_units, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs=inputs, outputs=outputs)


def _alle_layer_samt_sublayern(model):
    ergebnis = []
    for layer in model.layers:
        if hasattr(layer, "layers") and layer.layers:
            ergebnis.extend(_alle_layer_samt_sublayern(layer))
        else:
            ergebnis.append(layer)
    return ergebnis


def _gewichte_nach_namen_laden(model, pfad: Path) -> tuple[bool, str | None]:
    """Ordnet Gewichte aus keras_model.h5 nur bei passendem Namen und Shape zu."""
    try:
        gewichts_map: dict[str, list[np.ndarray]] = {}
        with h5py.File(str(pfad), "r") as f:
            mw = f.get("model_weights")
            if mw is None:
                return False, "Keine model_weights in keras_model.h5"

            def _sammle(grp):
                for key, item in grp.items():
                    if isinstance(item, h5py.Group):
                        datasets = []
                        if "weight_names" in item.attrs:
                            for w_name in item.attrs["weight_names"]:
                                w_str = (
                                    w_name.decode("utf-8")
                                    if isinstance(w_name, bytes)
                                    else str(w_name)
                                )
                                cur = item
                                for part in w_str.split("/"):
                                    if part in cur:
                                        cur = cur[part]
                                if isinstance(cur, h5py.Dataset):
                                    datasets.append(np.array(cur))
                        else:
                            for _, sub in item.items():
                                if isinstance(sub, h5py.Dataset):
                                    datasets.append(np.array(sub))
                        if datasets:
                            gewichts_map[key] = datasets
                        _sammle(item)

            _sammle(mw)

        gesetzte = 0
        for layer in _alle_layer_samt_sublayern(model):
            lw_list = layer.weights
            if not lw_list:
                continue
            kandidaten = []
            if layer.name in gewichts_map:
                kandidaten.append(gewichts_map[layer.name])
            for k, w_list in gewichts_map.items():
                if k.startswith(layer.name + "_") and w_list not in kandidaten:
                    kandidaten.append(w_list)

            for w_list in kandidaten:
                if len(w_list) == len(lw_list) and all(
                    w.shape == tuple(lw.shape) for w, lw in zip(w_list, lw_list)
                ):
                    layer.set_weights(w_list)
                    gesetzte += len(w_list)
                    break

        if gesetzte < 10:
            return False, f"Nur {gesetzte} passende Layer-Gewichte gefunden"
        return True, None
    except Exception as exc:
        return False, f"Gewichts-Fehler: {type(exc).__name__}: {exc}"


@st.cache_resource
def lade_tm_modell():
    if not TM_MODEL_PATH.exists():
        return None, [], f"Fehlt: {TM_MODEL_PATH.relative_to(BASE_DIR.parent)}"
    if not TM_LABELS_PATH.exists():
        return None, [], f"Fehlt: {TM_LABELS_PATH.relative_to(BASE_DIR.parent)}"

    try:
        with open(TM_LABELS_PATH, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f if line.strip()]
        if not labels:
            return None, [], "labels.txt ist leer"

        hidden_units, num_classes = _lese_kopf_info_aus_h5(TM_MODEL_PATH, labels)
        model = _baue_tm_modell(hidden_units, num_classes)
        ok, err = _gewichte_nach_namen_laden(model, TM_MODEL_PATH)
        if not ok:
            return None, [], err or "Gewichte konnten nicht geladen werden"

        return model, labels, None
    except Exception as exc:
        return None, [], f"{type(exc).__name__}: {exc}"


def _finde_etikett_index(saubere_labels: list[str]) -> int:
    for i, lbl in enumerate(saubere_labels):
        low = lbl.lower()
        if any(w in low for w in ("etiket", "etikett", "label", "tag", "wasch", "pflege")):
            return i
    return 0


def _vorhersage_ausfuehren(model, arr: np.ndarray) -> np.ndarray:
    try:
        out = model.predict(arr, verbose=0)
    except Exception:
        out = model(arr, training=False)

    if hasattr(out, "numpy"):
        out = out.numpy()
    if isinstance(out, dict):
        out = next(iter(out.values()))
    return np.asarray(out, dtype=np.float32)[0]


def pruefe_tm_tuersteher(image: Image.Image) -> dict:
    """Prüft zuerst per Teachable Machine: Freigabe nur, wenn Etikett >= 60%."""
    model, labels, err = lade_tm_modell()
    if model is None or not labels:
        return {
            "modell_aktiv": False,
            "freigegeben": True,
            "label": "Waschetikett (Fallback)",
            "prob": 0.0,
            "etikett_prob": 0.0,
            "scores": {},
            "fehler": err or "Unbekannter Fehler",
        }

    try:
        img = ImageOps.exif_transpose(image.convert("RGB")).resize(
            (224, 224), Image.Resampling.BILINEAR
        )
        arr = (np.asarray(img, dtype=np.float32) / 127.5) - 1.0
        arr = np.expand_dims(arr, axis=0)

        preds = _vorhersage_ausfuehren(model, arr)
        saubere_labels = [
            (raw.split(" ", 1)[1] if " " in raw else raw).strip() for raw in labels
        ]
        scores = {
            saubere_labels[i]: (float(preds[i]) if i < len(preds) else 0.0)
            for i in range(len(saubere_labels))
        }

        etikett_idx = _finde_etikett_index(saubere_labels)
        etikett_prob = float(preds[etikett_idx]) if etikett_idx < len(preds) else 0.0
        freigegeben = etikett_prob >= ETIKETT_SCHWELLE

        top_idx = int(np.argmax(preds))
        top_prob = float(preds[top_idx])
        top_label = saubere_labels[top_idx] if top_idx < len(saubere_labels) else str(top_idx)

        return {
            "modell_aktiv": True,
            "freigegeben": freigegeben,
            "label": saubere_labels[etikett_idx] if etikett_idx < len(saubere_labels) else top_label,
            "top_label": top_label,
            "prob": etikett_prob,
            "top_prob": top_prob,
            "etikett_prob": etikett_prob,
            "scores": scores,
            "fehler": None,
        }
    except Exception as exc:
        return {
            "modell_aktiv": False,
            "freigegeben": True,
            "label": "Waschetikett (Fallback)",
            "prob": 0.0,
            "etikett_prob": 0.0,
            "scores": {},
            "fehler": f"Vorhersage-Fehler: {type(exc).__name__}: {exc}",
        }


def rendern_tuersteher_visualisierung(hat_bild: bool, gate: dict | None = None):
    """Macht visuell deutlich: 1. TM-Türsteher -> 2. Vortrainierte Analyse-Seite."""
    if not hat_bild or gate is None:
        st.markdown(
            """
            <div class="gate-card">
                <div class="gate-header">
                    <span>Ablauf-Prüfung</span>
                    <span>Wartet auf Foto</span>
                </div>
                <div class="stage-box stage-wait">
                    <div class="stage-left">
                        <span class="stage-title">🛡️ 1. TM-Türsteher</span>
                        <span class="stage-sub">Lässt durch ab ≥ 60% Etikett-Wahrscheinlichkeit</span>
                    </div>
                    <span class="stage-pill">BEREIT</span>
                </div>
                <div class="connector-arrow connector-neutral">↓ Übergabe erst ab ≥ 60% Etikett</div>
                <div class="stage-box stage-wait">
                    <div class="stage-left">
                        <span class="stage-title">🌿 2. Vortrainierte Analyse (Florenz)</span>
                        <span class="stage-sub">Material-OCR, Eco-Score & Blätter (1–5)</span>
                    </div>
                    <span class="stage-pill">GESPERRT</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    etikett_pct = gate.get("etikett_prob", gate.get("prob", 0.0)) * 100.0
    top_info = (
        f" · Top: {gate.get('top_label', gate['label'])} ({gate.get('top_prob', 0.0) * 100:.0f}%)"
        if gate.get("modell_aktiv")
        else ""
    )

    if gate["freigegeben"]:
        if gate["modell_aktiv"]:
            s1_cls = "stage-pass"
            s1_pill = f"{etikett_pct:.0f}% ETIKETT"
            s1_sub = f"Etikett ≥ 60% ({etikett_pct:.0f}%){top_info} – Zugang freigegeben"
        else:
            s1_cls = "stage-wait"
            s1_pill = "FALLBACK"
            s1_sub = f"Fallback aktiv ({gate.get('fehler', 'Modell nicht aktiv')})"

        arrow_cls = "connector-open"
        arrow_txt = "↓ Freigegeben (≥ 60% Etikett) · Weiterleitung an Florenz"
        s2_cls = "stage-pass"
        s2_pill = "AKTIV"
        s2_sub = "Vortrainierte Etiketten-Auswertung läuft"
        header_status = "Zugang gewährt"
    else:
        s1_cls = "stage-stop"
        s1_pill = f"{etikett_pct:.0f}% STOPP"
        s1_sub = f"Etikett unter 60% ({etikett_pct:.0f}%){top_info}"
        arrow_cls = "connector-closed"
        arrow_txt = "✕ Gestoppt (< 60% Etikett) · Keine Übergabe an Florenz"
        s2_cls = "stage-stop"
        s2_pill = "BLOCKIERT"
        s2_sub = "Benötigt mindestens 60% Etikett-Erkennung"
        header_status = "Türsteher hat gestoppt"

    st.markdown(
        f"""
        <div class="gate-card">
            <div class="gate-header">
                <span>Ablauf-Prüfung</span>
                <span>{header_status}</span>
            </div>
            <div class="stage-box {s1_cls}">
                <div class="stage-left">
                    <span class="stage-title">🛡️ 1. TM-Türsteher</span>
                    <span class="stage-sub">{s1_sub}</span>
                </div>
                <span class="stage-pill">{s1_pill}</span>
            </div>
            <div class="connector-arrow {arrow_cls}">{arrow_txt}</div>
            <div class="stage-box {s2_cls}">
                <div class="stage-left">
                    <span class="stage-title">🌿 2. Vortrainierte Analyse (Florenz)</span>
                    <span class="stage-sub">{s2_sub}</span>
                </div>
                <span class="stage-pill">{s2_pill}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if gate.get("scores"):
        teile = [f"{k}: {v * 100:.0f}%" for k, v in gate["scores"].items()]
        st.caption("TM-Klassen: " + " · ".join(teile))


# =========================================================
# STUFE 2: VORTRAINIERTE ANALYSE-SEITE (FLORENZ)
# =========================================================
TM_KATEGORIEN = {
    "bio_nachhaltig": [
        "BIO", "ORGANIC", "GOTS", "RECYCLED", "RECYCELT", "RPET",
        "TENCEL", "LYOCELL", "HEMP", "HANF", "LINEN", "LEINEN",
    ],
    "synthetik": [
        "POLYESTER", "PET", "ELASTHAN", "ELASTANE", "LYCRA",
        "NYLON", "POLYAMID", "ACRYL", "ACRYLIC",
    ],
    "natur_konventionell": [
        "COTTON", "BAUMWOLLE", "COTON", "KATOEN", "BAWELNA", "BAVLNA", "PAMUT",
        "WOOL", "WOLLE", "MERINO", "KASCHMIR", "CASHMERE",
    ],
}

ALLE_STICHWOERTER = tuple(
    worte for gruppe in TM_KATEGORIEN.values() for worte in gruppe
)
STOFF_MUSTER = "|".join(ALLE_STICHWOERTER)

PFLEGE_MUSTER = [
    r"\bMACHINE\s+WASH\b",
    r"\bHAND\s+WASH\b",
    r"\bWASH\s+IN\s+(COLD|WARM|HOT)\s*(WATER)?\b",
    r"\bIN\s+COLD\s+WATER\b",
    r"\bCOLD\s+WATER\b",
    r"\bDELICATE\s+CYCLE\b",
    r"\bGENTLE\s+CYCLE\b",
    r"\bTUMBLE\s+DRY\s*(LOW|MEDIUM|HIGH)?\b",
    r"\bDO\s+NOT\s+(BLEACH|IRON|DRY\s+CLEAN|TUMBLE\s+DRY)\b",
    r"\bREMOVE\s+PROMPTLY\b",
    r"\bLINE\s+DRY\b",
    r"\bDRY\s+FLAT\b",
    r"\bIRON\s+(LOW|MEDIUM|HIGH)?\b",
    r"\bMADE\s+IN\s+[A-Z.\s]+\b",
    r"\bHERGESTELLT\s+IN\s+[A-Z.\s]+\b",
    r"\bWASCHEN\s+BEI\b",
    r"\bNICHT\s+(BLEICHEN|BUEGELN|BÜGELN|TROCKNERGEEIGNET)\b",
    r"\bSCHONWASCHGANG\b",
]


def score_zu_blaettern(score: int) -> tuple[int, str]:
    clamped = max(0, min(100, int(score)))
    blaetter = max(1, min(5, round(clamped / 20.0)))
    anzeige = "🍃" * blaetter + "🍂" * (5 - blaetter)
    return blaetter, anzeige


def hat_wort(text_upper: str, woerter: list[str]) -> bool:
    for w in woerter:
        if re.search(rf"(?<![A-ZÄÖÜŁŚŹŻĆŃ]){re.escape(w)}(?![A-ZÄÖÜŁŚŹŻĆŃ])", text_upper):
            return True
    return False


def enthaelt_stoffbegriff(text: str) -> bool:
    return hat_wort((text or "").upper(), list(ALLE_STICHWOERTER))


def bereinige_pflegehinweise(raw_text: str) -> str:
    t = (raw_text or "").upper()
    t = re.sub(r"[^A-Z0-9%ÄÖÜŁŚŹŻĆŃ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(rf"\b(\d{{1,3}})\s*(?:%|8|9|O|Q)?\s*({STOFF_MUSTER})\b", r"\1% \2", t)

    for muster in PFLEGE_MUSTER:
        t = re.sub(muster, " ", t)

    t = re.sub(r"%{2,}", "%", t)
    return re.sub(r"\s+", " ", t).strip()


def bild_vorbereiten(image: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(image.convert("RGB"))
    w, h = img.size
    max_seite = max(w, h)
    if max_seite > 1400:
        scale = 1400 / max_seite
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    elif max_seite < 900:
        scale = 900 / max_seite
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    gray = ImageOps.grayscale(img)
    gray = ImageEnhance.Contrast(gray).enhance(1.8)
    gray = ImageEnhance.Sharpness(gray).enhance(1.5)
    return gray


def florenz_text_lesen(image: Image.Image) -> str:
    vorbereitet = bild_vorbereiten(image)

    try:
        import pytesseract

        txt = pytesseract.image_to_string(vorbereitet, lang="deu+eng", config="--psm 6")
        if txt and txt.strip():
            return bereinige_pflegehinweise(txt)
    except Exception:
        pass

    try:
        import easyocr

        @st.cache_resource
        def _get_reader():
            return easyocr.Reader(["de", "en"], gpu=False, verbose=False)

        reader = _get_reader()
        teile = reader.readtext(np.array(vorbereitet), detail=0)
        if teile:
            return bereinige_pflegehinweise(" ".join(teile))
    except Exception:
        pass

    return ""


def florenz_auswerten(raw_text: str) -> dict:
    t_norm = bereinige_pflegehinweise(raw_text)

    if not t_norm:
        return {
            "name": "Kein Text erkannt",
            "score": 40,
            "kategorie": "Keine Angabe",
            "farbe": "#607d8b",
            "begruendung": "Kein Materialtext erkannt. Du kannst den Text über ‚Gelesenen Text anzeigen‘ eingeben.",
        }

    treffer = re.findall(r"(\d{1,3})\s*%\s*([A-ZÄÖÜŁŚŹŻĆŃ]+)", t_norm)
    anteile_str = ", ".join([f"{p}% {m.title()}" for p, m in treffer])

    poly_prozent = 0
    for p_str, stoff in treffer:
        p = int(p_str)
        if hat_wort(stoff, TM_KATEGORIEN["synthetik"]):
            poly_prozent = max(poly_prozent, p)

    ist_bio = hat_wort(t_norm, TM_KATEGORIEN["bio_nachhaltig"])
    ist_synth = hat_wort(t_norm, TM_KATEGORIEN["synthetik"])
    ist_natur = hat_wort(t_norm, TM_KATEGORIEN["natur_konventionell"])

    if ist_bio:
        return {
            "name": f"Bio & Nachhaltig ({anteile_str or t_norm[:40]})",
            "score": 88,
            "kategorie": "1. Bio & Nachhaltig",
            "farbe": "#2e7d32",
            "begruendung": f"Nachhaltige/zertifizierte Fasern erkannt ({anteile_str or t_norm[:60]}).",
        }

    if ist_synth and ist_natur:
        score = max(35, min(68, 78 - int(poly_prozent * 0.6))) if poly_prozent > 0 else 48
        return {
            "name": f"Mischgewebe ({anteile_str or 'Natur + Synthetik'})",
            "score": score,
            "kategorie": "2. Mischgewebe",
            "farbe": "#ef6c00",
            "begruendung": f"Mischgewebe aus Natur- und Kunstfaser erkannt ({anteile_str or t_norm[:60]}). Erschwert sortenreines Recycling.",
        }

    if ist_synth:
        return {
            "name": f"Synthetik / Kunstfaser ({anteile_str or t_norm[:40]})",
            "score": 25,
            "kategorie": "3. Synthetik / Kunstfaser",
            "farbe": "#c62828",
            "begruendung": f"Kunstfaser erkannt ({anteile_str or t_norm[:60]}). Erdölbasiert und nicht biologisch abbaubar.",
        }

    if ist_natur:
        return {
            "name": f"Konventionelle Naturfaser ({anteile_str or t_norm[:40]})",
            "score": 58,
            "kategorie": "4. Konventionelle Naturfaser",
            "farbe": "#2e7d32",
            "begruendung": f"Naturfaser ohne Bio-/Recycling-Siegel erkannt ({anteile_str or t_norm[:60]}).",
        }

    return {
        "name": f"Text geprüft: {t_norm[:35]}",
        "score": 45,
        "kategorie": "Kein Materialtreffer",
        "farbe": "#607d8b",
        "begruendung": f"Erkannter Text ohne Pflegehinweise: '{t_norm[:100]}'.",
    }


def rendern_florenz_ergebnis(ergebnis: dict):
    blaetter_zahl, blaetter_symbole = score_zu_blaettern(ergebnis["score"])
    st.markdown(
        f"""
        <div class="result-card">
            <span class="score-pill" style="background-color: {ergebnis['farbe']}18; color: {ergebnis['farbe']};">
                ● Florenz · {ergebnis['kategorie']}
            </span>
            <h2 style="margin: 2px 0 4px 0; color: #1b3026; font-size: 1.2rem;">{ergebnis['name']}</h2>
            <div class="leaf-rating">{blaetter_symbole} <strong>{blaetter_zahl} / 5 Blätter</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Eco Score", f"{ergebnis['score']} / 100")
    with col2:
        st.metric("Blätter-Score", f"{blaetter_zahl} / 5")

    st.progress(max(0, min(100, ergebnis["score"])) / 100.0)


# --- TOP APP HEADER ---
st.markdown(
    """
<div class="app-header">
    <p class="app-title">🌿 EcoLens</p>
    <span class="app-badge">TM-GATE → FLORENZ</span>
</div>
""",
    unsafe_allow_html=True,
)

# ==========================================
# SEITENINHALT JE NACH AKTIVEM TAB
# ==========================================
tab = st.session_state.active_tab

if tab == "scan":
    st.markdown(
        """
    <div class="scan-card">
        <div class="scan-icon-circle">🛡️</div>
        <h3 style="margin:0 0 6px 0; color:#1b3026; font-size:1.15rem;">Etikett-Check mit TM-Türsteher</h3>
        <p style="margin:0; color:#5c7a6c; font-size:0.85rem;">
            Zuerst prüft das Teachable-Machine-Modell dein Bild. Ab ≥ 60% Etikett-Wahrscheinlichkeit öffnet sich die Florenz-Analyse.
        </p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Foto hochladen",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, width="stretch")

        with st.spinner("🛡️ Stufe 1: TM-Türsteher prüft das Bild..."):
            gate_ergebnis = pruefe_tm_tuersteher(image)

        rendern_tuersteher_visualisierung(hat_bild=True, gate=gate_ergebnis)

        if not gate_ergebnis["freigegeben"]:
            st.session_state.show_read_text = False
            st.session_state.show_evaluation = False
            st.error(
                "🛑 **Türsteher-Stopp:** Etikett-Wahrscheinlichkeit liegt unter 60%. Bitte lade ein klares Foto vom Waschetikett hoch."
            )
        else:
            file_key = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.last_uploaded_name != file_key:
                with st.spinner("🌿 Stufe 2: Florenz liest Materialangaben vom Etikett..."):
                    erkannt = florenz_text_lesen(image)
                st.session_state.last_ocr_text = erkannt
                st.session_state.last_uploaded_name = file_key
                st.session_state.show_read_text = False
                st.session_state.show_evaluation = False

            sofort_ergebnis = florenz_auswerten(st.session_state.last_ocr_text)
            rendern_florenz_ergebnis(sofort_ergebnis)

            st.markdown("<div style='margin-top: 12px;'></div>", unsafe_allow_html=True)
            if st.button("📄 Gelesenen Text anzeigen", width="stretch"):
                st.session_state.show_read_text = not st.session_state.show_read_text

            text_eingabe = st.session_state.last_ocr_text

            if st.session_state.show_read_text:
                st.markdown(
                    "<p style='font-size:0.85rem; color:#1b3026; font-weight:700; margin-top:10px;'>Gelesener Etikett-Text (bei Bedarf anpassbar):</p>",
                    unsafe_allow_html=True,
                )
                text_eingabe = st.text_input(
                    "Etikett-Text",
                    value=st.session_state.last_ocr_text,
                    placeholder="z. B. 80% POLYESTER 20% COTTON",
                    label_visibility="collapsed",
                )
                if text_eingabe != st.session_state.last_ocr_text:
                    st.session_state.last_ocr_text = text_eingabe
                    st.session_state.show_evaluation = False

                if st.button("🔍 Auswertung anzeigen", width="stretch"):
                    st.session_state.show_evaluation = True

                    if text_eingabe.strip() and enthaelt_stoffbegriff(text_eingabe):
                        ergebnis_verlauf = florenz_auswerten(text_eingabe)
                        eintrag = {**ergebnis_verlauf, "text": bereinige_pflegehinweise(text_eingabe)}
                        if (
                            not st.session_state.scan_history
                            or st.session_state.scan_history[0].get("text") != eintrag["text"]
                        ):
                            st.session_state.scan_history.insert(0, eintrag)

                if st.session_state.show_evaluation:
                    ergebnis = florenz_auswerten(text_eingabe)
                    st.info(f"💡 **Florenz-Auswertung:** {ergebnis['begruendung']}")
    else:
        rendern_tuersteher_visualisierung(hat_bild=False, gate=None)

elif tab == "history":
    st.markdown("<h3 style='color:#1b3026; margin-bottom:12px;'>🕒 Etiketten-Verlauf</h3>", unsafe_allow_html=True)
    if not st.session_state.scan_history:
        st.info("Noch keine Etiketten ausgewertet.")
    else:
        for item in st.session_state.scan_history:
            _, item_blaetter = score_zu_blaettern(item["score"])
            st.markdown(
                f"""
            <div class="result-card" style="padding: 14px 18px; margin-bottom: 10px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong style="color:#1b3026; font-size:1.05rem;">{item['name']}</strong><br>
                        <span style="color:#5c7a6c; font-size:0.8rem;">{item['kategorie']} – „{item.get('text', '')}“</span><br>
                        <span style="font-size:0.9rem;">{item_blaetter}</span>
                    </div>
                    <div style="font-size:1.2rem; font-weight:800; color:{item['farbe']};">
                        {item['score']}/100
                    </div>
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        if st.button("🗑️ Verlauf leeren", width="stretch"):
            st.session_state.scan_history = []
            st.rerun()

elif tab == "info":
    st.markdown("<h3 style='color:#1b3026; margin-bottom:12px;'>🌱 Über EcoLens</h3>", unsafe_allow_html=True)
    st.markdown(
        """
    <div class="result-card">
        <p style="color:#23382d; font-size:0.92rem; line-height:1.5;">
            <strong>EcoLens (TM-Gate → Florenz)</strong> arbeitet in zwei Schritten: Zuerst prüft Teachable Machine als Türsteher, ob ein Waschetikett fotografiert wurde (ab ≥ 60%). Erst nach Freigabe übernimmt Florenz mit Material-OCR, Score (0–100) und Blätter-Bewertung (1–5).
        </p>
    </div>
    """,
        unsafe_allow_html=True,
    )

# ==========================================
# FIXIERTE BOTTOM NAVIGATION BAR
# ==========================================
st.markdown('<div class="bottom-nav-container">', unsafe_allow_html=True)
nav1, nav2, nav3 = st.columns(3)

with nav1:
    if st.button("📸 Scannen", width="stretch"):
        st.session_state.active_tab = "scan"
        st.rerun()

with nav2:
    if st.button("🕒 Verlauf", width="stretch"):
        st.session_state.active_tab = "history"
        st.rerun()

with nav3:
    if st.button("ℹ️ Info", width="stretch"):
        st.session_state.active_tab = "info"
        st.rerun()

st.markdown("</div>", unsafe_allow_html=True)
