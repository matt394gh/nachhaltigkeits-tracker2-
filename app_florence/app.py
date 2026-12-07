from pathlib import Path
import os
import re
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

# Teachable Machine exports a legacy Keras HDF5 model. Select the compatible
# TensorFlow Keras implementation before Streamlit or any model code imports TF.
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
from gate_logic import (
    ETIKETT_SCHWELLE,
    bewerte_wahrscheinlichkeiten,
    etikett_index_finden,
    florenz_nur_nach_freigabe,
    modell_fehler_gate,
)

# --- SEITEN-KONFIGURATION ---
st.set_page_config(
    page_title="EcoLens - Türsteher & Florenz",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- SESSION STATE ---
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "scan"
if "scan_history" not in st.session_state:
    st.session_state.scan_history = []
if "last_ocr_text" not in st.session_state:
    st.session_state.last_ocr_text = ""
if "florenz_ocr_diagnose" not in st.session_state:
    st.session_state.florenz_ocr_diagnose = ""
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

.gate-box {
    background: #ffffff;
    border-radius: 18px;
    padding: 14px 16px;
    border: 1px solid #dce8e1;
    margin: 10px 0 12px 0;
}
.gate-ok {
    border-left: 5px solid #2e7d32;
}
.gate-stop {
    border-left: 5px solid #c62828;
}
.gate-warn {
    border-left: 5px solid #ef6c00;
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
# TÜRSTEHER MIT GOOGLE TEACHABLE MACHINE (≥ 60% ETIKETT LÄSST DURCH)
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
TM_MODEL_PATH = BASE_DIR / "tm_model" / "keras_model.h5"
TM_LABELS_PATH = BASE_DIR / "tm_model" / "labels.txt"


@st.cache_resource
def lade_keras_tuersteher():
    if not TM_MODEL_PATH.exists() or not TM_LABELS_PATH.exists():
        return None, [], "keras_model.h5 oder labels.txt fehlt in tm_model/"

    try:
        with open(TM_LABELS_PATH, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f if line.strip()]
        clean_labels = [(raw.split(" ", 1)[1] if " " in raw else raw).strip() for raw in labels]
        label_idx = etikett_index_finden(clean_labels)
        normalized = [label.lower() for label in clean_labels]
        if (
            len(labels) != 2
            or label_idx is None
            or not any(label in ("kleidung", "clothing") for label in normalized)
        ):
            return None, [], "labels.txt muss genau die Klassen Etikett und Kleidung enthalten"

        from tensorflow.keras.models import load_model
        from tensorflow.keras.layers import DepthwiseConv2D as BaseDepthwiseConv2D

        class _DepthwiseConv2D(BaseDepthwiseConv2D):
            def __init__(self, **kwargs):
                kwargs.pop("groups", None)
                super().__init__(**kwargs)

        model = load_model(
            str(TM_MODEL_PATH),
            compile=False,
            custom_objects={"DepthwiseConv2D": _DepthwiseConv2D},
        )
        output_shape = model.output_shape
        output_count = output_shape[-1] if isinstance(output_shape, (tuple, list)) else None
        if output_count != len(labels):
            return None, [], f"Modellausgabe ({output_count}) passt nicht zu {len(labels)} Klassen in labels.txt"
        return model, labels, None
    except Exception as exc:
        return None, [], f"{type(exc).__name__}: {exc}"


def pruefe_tuersteher_keras(image: Image.Image) -> dict:
    model, labels, err = lade_keras_tuersteher()
    if model is None or not labels:
        return modell_fehler_gate(err or "Modell oder Klassen fehlen")

    try:
        img = ImageOps.exif_transpose(image.convert("RGB")).resize(
            (224, 224), Image.Resampling.BILINEAR
        )
        arr = np.expand_dims((np.asarray(img, dtype=np.float32) / 127.5) - 1.0, axis=0)
        preds = np.asarray(model.predict(arr, verbose=0), dtype=np.float32)[0]

        saubere_labels = [
            (raw.split(" ", 1)[1] if " " in raw else raw).strip() for raw in labels
        ]
        if len(preds) != len(saubere_labels):
            raise ValueError("Klassenlabels passen nicht zur Modellvorhersage")
        etikett_prob, freigegeben = bewerte_wahrscheinlichkeiten(saubere_labels, preds)
        if not np.isfinite(etikett_prob):
            raise ValueError("Ungültige Etikett-Wahrscheinlichkeit")

        top_idx = int(np.argmax(preds))
        top_prob = float(preds[top_idx])
        top_label = saubere_labels[top_idx] if top_idx < len(saubere_labels) else str(top_idx)

        return {
            "status": "ok" if freigegeben else "stop",
            "freigegeben": freigegeben,
            "etikett_prob": etikett_prob,
            "top_label": top_label,
            "top_prob": top_prob,
            "info": f"Etikett: {etikett_prob * 100:.0f}% · Top: {top_label} ({top_prob * 100:.0f}%)",
        }
    except Exception as exc:
        return modell_fehler_gate(
            f"{type(exc).__name__}: {exc}; Analyse wurde gestoppt"
        )


def rendern_tuersteher(gate: dict):
    css_cls = {
        "ok": "gate-ok",
        "stop": "gate-stop",
        "warn": "gate-warn",
    }.get(gate["status"], "gate-ok")

    if gate["status"] == "ok":
        titel = f"🛡️ Türsteher: Freigegeben ({gate['etikett_prob'] * 100:.0f}% Etikett)"
    elif gate["status"] == "stop" and gate.get("top_label") != "Modell nicht verfügbar":
        titel = f"🛑 Türsteher: Gestoppt ({gate['etikett_prob'] * 100:.0f}% Etikett < 60%)"
    else:
        titel = "🛑 Türsteher: Prüfung nicht möglich – Analyse gestoppt"

    st.markdown(
        f"""
        <div class="gate-box {css_cls}">
            <div style="font-weight:700; color:#1b3026; font-size:0.92rem;">{titel}</div>
            <div style="color:#5c7a6c; font-size:0.78rem; margin-top:3px;">{gate['info']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# FLORENZ: ETIKETTEN LESEN & AUSWERTEN
# =========================================================
STOFF_GRUPPEN = {
    "bio_nachhaltig": [
        "BIO", "ORGANIC", "GOTS", "RECYCLED", "RECYCELT", "RPET",
        "TENCEL", "LYOCELL", "HEMP", "HANF", "LINEN", "LEINEN",
    ],
    "synthetik": [
        "POLYESTER", "PET", "ELASTHAN", "ELASTANE", "ELASTAN", "LYCRA", "SPANDEX",
        "NYLON", "POLYAMID", "POLYAMIDE", "ACRYL", "ACRYLIC",
    ],
    "natur_konventionell": [
        "COTTON", "BAUMWOLLE", "COTON", "KATOEN", "BAWELNA", "BAVLNA", "PAMUT",
        "WOOL", "WOLLE", "MERINO", "KASCHMIR", "CASHMERE", "VISCOSE", "VISKOSE",
    ],
}

ALLE_STOFFE = tuple(w for gruppe in STOFF_GRUPPEN.values() for w in gruppe)
STOFF_REGEX = "|".join(ALLE_STOFFE)

OCR_KORREKTUREN = [
    (r"\bC0TT0N\b", "COTTON"),
    (r"\bCOTT0N\b", "COTTON"),
    (r"\bP0LYESTER\b", "POLYESTER"),
    (r"\bPOLYSTER\b", "POLYESTER"),
    (r"\bELASTHANE\b", "ELASTANE"),
    (r"\bVISK0SE\b", "VISKOSE"),
    (r"\bTENCELL\b", "TENCEL"),
]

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
    return hat_wort(bereinige_text(text), list(ALLE_STOFFE))


def bereinige_text(raw_text: str) -> str:
    t = (raw_text or "").upper()
    t = re.sub(r"[^A-Z0-9%ÄÖÜŁŚŹŻĆŃ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    for muster, ersatz in OCR_KORREKTUREN:
        t = re.sub(muster, ersatz, t)

    t = re.sub(rf"\b(\d{{1,3}})\s*(?:%|8|9|O|Q)?\s*({STOFF_REGEX})\b", r"\1% \2", t)

    for muster in PFLEGE_MUSTER:
        t = re.sub(muster, " ", t)

    t = re.sub(r"%{2,}", "%", t)
    return re.sub(r"\s+", " ", t).strip()


def _bild_varianten_erstellen(image: Image.Image) -> list[Image.Image]:
    base = ImageOps.exif_transpose(image.convert("RGB"))
    w, h = base.size
    max_seite = max(w, h)
    if max_seite > 1600:
        scale = 1600 / max_seite
        base = base.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    elif max_seite < 1000:
        scale = 1000 / max_seite
        base = base.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    gray = ImageOps.grayscale(base)
    variante_1 = ImageEnhance.Sharpness(ImageEnhance.Contrast(gray).enhance(1.8)).enhance(1.6)
    variante_2 = ImageEnhance.Contrast(ImageOps.autocontrast(gray)).enhance(2.1)
    return [variante_1, variante_2]


def _text_qualitaets_score(text: str) -> int:
    if not text:
        return 0
    punkte = len(re.findall(r"\d{1,3}\s*%", text)) * 25
    punkte += len(re.findall(rf"\b(?:{STOFF_REGEX})\b", text)) * 20
    punkte += min(len(text), 80) // 4
    return punkte


def florenz_text_lesen(image: Image.Image) -> str:
    varianten = _bild_varianten_erstellen(image)
    kandidaten: list[str] = []
    fehler: list[str] = []

    try:
        import pytesseract

        for var in varianten:
            for psm in ("--psm 6", "--psm 4"):
                txt = pytesseract.image_to_string(var, lang="deu+eng", config=psm)
                cleaned = bereinige_text(txt)
                if cleaned:
                    kandidaten.append(cleaned)
    except Exception as exc:
        fehler.append(f"pytesseract: {type(exc).__name__}: {exc}")

    if not kandidaten:
        try:
            import easyocr

            @st.cache_resource
            def _get_reader():
                return easyocr.Reader(["de", "en"], gpu=False, verbose=False)

            reader = _get_reader()
            for var in varianten[:1]:
                teile = reader.readtext(np.array(var), detail=0)
                cleaned = bereinige_text(" ".join(teile))
                if cleaned:
                    kandidaten.append(cleaned)
        except Exception as exc:
            fehler.append(f"EasyOCR: {type(exc).__name__}: {exc}")

    if not kandidaten:
        if fehler:
            st.session_state.florenz_ocr_diagnose = " | ".join(fehler)
        else:
            st.session_state.florenz_ocr_diagnose = "Die Texterkennung hat im Bild keinen lesbaren Text gefunden."
        return ""

    st.session_state.florenz_ocr_diagnose = ""
    return max(kandidaten, key=_text_qualitaets_score)


def florenz_auswerten(raw_text: str) -> dict:
    t_norm = bereinige_text(raw_text)

    if not t_norm:
        return {
            "name": "Kein Text erkannt",
            "score": 40,
            "kategorie": "Keine Angabe",
            "farbe": "#607d8b",
            "begruendung": "Kein Materialtext erkannt. Öffne ‚Gelesenen Text anzeigen‘, um den Etikett-Text zu prüfen oder einzugeben.",
        }

    treffer = re.findall(r"(\d{1,3})\s*%\s*([A-ZÄÖÜŁŚŹŻĆŃ]+)", t_norm)
    anteile_str = ", ".join([f"{p}% {m.title()}" for p, m in treffer])

    poly_prozent = 0
    for p_str, stoff in treffer:
        p = int(p_str)
        if hat_wort(stoff, STOFF_GRUPPEN["synthetik"]):
            poly_prozent = max(poly_prozent, p)

    ist_bio = hat_wort(t_norm, STOFF_GRUPPEN["bio_nachhaltig"])
    ist_synth = hat_wort(t_norm, STOFF_GRUPPEN["synthetik"])
    ist_natur = hat_wort(t_norm, STOFF_GRUPPEN["natur_konventionell"])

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
        "begruendung": f"Gelesener Text: '{t_norm[:100]}'. Noch kein bekannter Stoffanteil enthalten.",
    }


def rendern_ergebnis(ergebnis: dict):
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
    <span class="app-badge">KERAS + FLORENZ</span>
</div>
""",
    unsafe_allow_html=True,
)

# ==========================================
# SEITENINHALT
# ==========================================
tab = st.session_state.active_tab

if tab == "scan":
    st.markdown(
        """
    <div class="scan-card">
        <div class="scan-icon-circle">🛡️</div>
        <h3 style="margin:0 0 6px 0; color:#1b3026; font-size:1.15rem;">Etikett-Check mit Teachable-Machine-Türsteher</h3>
        <p style="margin:0; color:#5c7a6c; font-size:0.85rem;">
            Ab ≥ 60 % Etikett-Wahrscheinlichkeit lässt der Türsteher zu Florenz durch.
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

        gate = pruefe_tuersteher_keras(image)
        rendern_tuersteher(gate)

        if not gate["freigegeben"]:
            st.session_state.show_read_text = False
            st.session_state.show_evaluation = False
            st.error("Kein ausreichend wahrscheinliches Waschetikett erkannt. Bitte fotografiere ein Waschetikett.")
        else:
            st.success("Etikett erkannt – Florenz darf mit der Analyse beginnen.")
            file_key = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.last_uploaded_name != file_key:
                with st.spinner("🌿 Florenz liest das Etikett..."):
                    erkannt = florenz_nur_nach_freigabe(gate, florenz_text_lesen, image)
                st.session_state.last_ocr_text = erkannt
                st.session_state.last_uploaded_name = file_key
                st.session_state.show_read_text = not bool(erkannt)
                st.session_state.show_evaluation = False

            if st.session_state.last_ocr_text:
                st.success("Florenz hat Etikett-Text erkannt.")
            else:
                st.warning(
                    "Der Türsteher hat freigegeben, aber Florenz konnte noch keinen Text lesen. "
                    "Du kannst die Materialangaben unten eingeben."
                )
                if st.session_state.florenz_ocr_diagnose:
                    with st.expander("Details zur Texterkennung"):
                        st.caption(st.session_state.florenz_ocr_diagnose)

            sofort_ergebnis = florenz_auswerten(st.session_state.last_ocr_text)
            rendern_ergebnis(sofort_ergebnis)

            st.markdown("<div style='margin-top: 12px;'></div>", unsafe_allow_html=True)
            text_button_label = (
                "📄 Textfeld ausblenden"
                if st.session_state.show_read_text
                else "📄 Gelesenen Text anzeigen"
            )
            if st.button(text_button_label, width="stretch"):
                st.session_state.show_read_text = not st.session_state.show_read_text

            text_eingabe = st.session_state.last_ocr_text

            if st.session_state.show_read_text:
                st.markdown(
                    "<p style='font-size:0.85rem; color:#1b3026; font-weight:700; margin-top:10px;'>Gelesener Etikett-Text (bei Bedarf korrigierbar):</p>",
                    unsafe_allow_html=True,
                )
                text_eingabe = st.text_input(
                    "Etikett-Text",
                    value=st.session_state.last_ocr_text,
                    placeholder="z. B. 80% COTTON 20% POLYESTER",
                    label_visibility="collapsed",
                )
                if text_eingabe != st.session_state.last_ocr_text:
                    st.session_state.last_ocr_text = text_eingabe
                    st.session_state.show_evaluation = False

                if st.button("🔍 Auswertung anzeigen", width="stretch"):
                    st.session_state.show_evaluation = True

                    if text_eingabe.strip() and enthaelt_stoffbegriff(text_eingabe):
                        ergebnis_verlauf = florenz_auswerten(text_eingabe)
                        eintrag = {**ergebnis_verlauf, "text": bereinige_text(text_eingabe)}
                        if (
                            not st.session_state.scan_history
                            or st.session_state.scan_history[0].get("text") != eintrag["text"]
                        ):
                            st.session_state.scan_history.insert(0, eintrag)

                if st.session_state.show_evaluation:
                    ergebnis = florenz_auswerten(text_eingabe)
                    st.info(f"💡 **Florenz-Auswertung:** {ergebnis['begruendung']}")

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
            <strong>EcoLens</strong> prüft per Keras-Türsteher (ab ≥ 60 % Etikett) und lässt Florenz die Materialangaben lesen und bewerten.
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
