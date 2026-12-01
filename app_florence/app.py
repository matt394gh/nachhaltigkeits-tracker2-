from pathlib import Path
import re
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import streamlit as st

# --- SEITEN-KONFIGURATION ---
st.set_page_config(
    page_title="EcoLens - Etiketten-Scanner (TM)",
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
    padding: 24px 18px;
    text-align: center;
    box-shadow: 0 8px 24px rgba(45, 74, 62, 0.07);
    border: 1px solid #e1ede6;
    margin-bottom: 1rem;
}
.scan-icon-circle {
    width: 64px;
    height: 64px;
    background: #edf5f0;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 12px auto;
    font-size: 28px;
}

.result-card {
    background: #ffffff;
    border-radius: 22px;
    padding: 20px;
    box-shadow: 0 8px 25px rgba(27, 48, 38, 0.08);
    border: 1px solid #dfece5;
    margin-top: 12px;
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


# --- TEACHABLE MACHINE VORFILTER (WASCHETIKETT VS. KLEIDUNG) ---
BASE_DIR = Path(__file__).resolve().parent
TM_MODEL_PATH = BASE_DIR / "tm_model" / "keras_model.h5"
TM_LABELS_PATH = BASE_DIR / "tm_model" / "labels.txt"


@st.cache_resource
def lade_tm_modell():
    if not TM_MODEL_PATH.exists() or not TM_LABELS_PATH.exists():
        return None, []
    try:
        from keras.models import load_model

        model = load_model(str(TM_MODEL_PATH), compile=False)
        with open(TM_LABELS_PATH, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f if line.strip()]
        return model, labels
    except Exception:
        return None, []


def pruefe_etikett_oder_kleidung(image: Image.Image) -> tuple[str, float, bool]:
    """Gibt (Label, Wahrscheinlichkeit, Modell_aktiv) zurück."""
    model, labels = lade_tm_modell()
    if model is None or not labels:
        return "Waschetikett", 0.0, False

    img = ImageOps.exif_transpose(image.convert("RGB")).resize(
        (224, 224), Image.Resampling.BILINEAR
    )
    arr = (np.asarray(img, dtype=np.float32) / 127.5) - 1.0
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    prob = float(preds[idx])
    raw_label = labels[idx] if idx < len(labels) else str(idx)
    sauberes_label = raw_label.split(" ", 1)[1] if " " in raw_label else raw_label
    return sauberes_label, prob, True


# --- 4 TEXT-MINING-KATEGORIEN (KEYWORDS) ---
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

# Waschanweisungen & irrelevante Angaben ausblenden
STOER_PHRASEN = [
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
    """Wandelt einen 0-100 Score in 1 bis 5 Blätter um."""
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


def filtere_nur_material(raw_text: str) -> str:
    """Entfernt Waschangaben & Herkunft und behält nur relevante Materialangaben."""
    t = (raw_text or "").upper()
    t = re.sub(r"[^A-Z0-9%ÄÖÜŁŚŹŻĆŃ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    for muster in STOER_PHRASEN:
        t = re.sub(muster, " ", t)

    # Falls Prozent + Stoffbegriff vorkommt, gezielt Materialpaare extrahieren
    paare = re.findall(rf"\b(\d{{1,3}})\s*%?\s*({STOFF_MUSTER})\b", t)
    if paare:
        return " ".join([f"{p}% {stoff}" for p, stoff in paare])

    # Sonst nur einzelne Stoffbegriffe behalten
    worte = [w for w in t.split() if hat_wort(w, list(ALLE_STICHWOERTER))]
    return " ".join(worte)


def normalisiere_text(raw_text: str) -> str:
    t = (raw_text or "").upper()
    t = re.sub(r"[^A-Z0-9%ÄÖÜŁŚŹŻĆŃ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(rf"\b(\d{{1,3}})\s*(?:%|8|9|O|Q)?\s*({STOFF_MUSTER})\b", r"\1% \2", t)
    t = re.sub(r"%{2,}", "%", t)
    return filtere_nur_material(t)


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
    # Sanft glätten, damit Gewebestruktur nicht als Text fehlinterpretiert wird
    gray = gray.filter(ImageFilter.MedianFilter(size=3))
    gray = ImageEnhance.Contrast(gray).enhance(1.6)
    gray = ImageEnhance.Sharpness(gray).enhance(1.2)
    return gray


def text_aus_bild_lesen(image: Image.Image) -> str:
    vorbereitet = bild_vorbereiten(image)

    try:
        import pytesseract

        txt = pytesseract.image_to_string(
            vorbereitet,
            lang="deu+eng",
            config="--psm 4 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÜ0123456789%",
        )
        bereinigt = normalisiere_text(txt)
        if bereinigt:
            return bereinigt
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
            return normalisiere_text(" ".join(teile))
    except Exception:
        pass

    return ""


def text_mining_auswerten(raw_text: str) -> dict:
    t_norm = normalisiere_text(raw_text)

    if not t_norm:
        return {
            "name": "Kein Material erkannt",
            "score": 40,
            "kategorie": "Keine Angabe",
            "farbe": "#607d8b",
            "begruendung": "Keine Materialangabe erkannt. Du kannst den Text über ‚Gelesenen Text anzeigen‘ manuell eingeben.",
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
        score = max(35, min(68, 78 - int(poly_prozent * 0.5))) if poly_prozent > 0 else 48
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
        "name": f"Material geprüft: {t_norm[:35]}",
        "score": 45,
        "kategorie": "Kein Materialtreffer",
        "farbe": "#607d8b",
        "begruendung": f"Erkannte Angaben: '{t_norm[:100]}'. Keine der vier Materialkategorien eindeutig getroffen.",
    }


def rendern_score_karte(ergebnis: dict):
    blaetter_zahl, blaetter_symbole = score_zu_blaettern(ergebnis["score"])
    st.markdown(
        f"""
        <div class="result-card">
            <span class="score-pill" style="background-color: {ergebnis['farbe']}18; color: {ergebnis['farbe']};">
                ● {ergebnis['kategorie']}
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
    <span class="app-badge">TM-MODELL</span>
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
        <div class="scan-icon-circle">🏷️</div>
        <h3 style="margin:0 0 6px 0; color:#1b3026; font-size:1.15rem;">Waschetikett-Text auswerten</h3>
        <p style="margin:0; color:#5c7a6c; font-size:0.85rem;">
            Score & Blätter (1–5) erscheinen sofort; Waschangaben werden ausgeblendet und der Text erst per Button gezeigt.
        </p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Etikett-Foto hochladen",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    ist_kleidung = False
    has_image = False

    if uploaded_file is not None:
        has_image = True
        image = Image.open(uploaded_file)
        st.image(image, width="stretch")

        tm_label, tm_prob, tm_aktiv = pruefe_etikett_oder_kleidung(image)
        if tm_aktiv:
            st.caption(f"TM-Vorprüfung: {tm_label} ({tm_prob * 100:.0f}%)")
        else:
            st.caption(
                "Hinweis: `keras_model.h5` oder `labels.txt` unter `app_teachable/tm_model/` noch nicht gefunden – Fallback aktiv."
            )

        if tm_aktiv and "kleidung" in tm_label.lower() and tm_prob >= 0.65:
            ist_kleidung = True
            st.session_state.show_read_text = False
            st.session_state.show_evaluation = False
            st.warning(
                "Das sieht nach einem Kleidungsstück/Stoff aus – bitte fotografiere das Waschetikett, bevor wir den Score anzeigen oder im Verlauf speichern."
            )
        else:
            file_key = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.last_uploaded_name != file_key:
                with st.spinner("🔍 Lese Materialangaben vom Etikett..."):
                    erkannt = text_aus_bild_lesen(image)
                st.session_state.last_ocr_text = erkannt
                st.session_state.last_uploaded_name = file_key
                st.session_state.show_read_text = False
                st.session_state.show_evaluation = False

    if not ist_kleidung:
        if has_image:
            sofort_ergebnis = text_mining_auswerten(st.session_state.last_ocr_text)
            rendern_score_karte(sofort_ergebnis)

        st.markdown("<div style='margin-top: 12px;'></div>", unsafe_allow_html=True)
        if st.button("📄 Gelesenen Text anzeigen", width="stretch"):
            st.session_state.show_read_text = not st.session_state.show_read_text

        text_eingabe = st.session_state.last_ocr_text

        if st.session_state.show_read_text:
            st.markdown(
                "<p style='font-size:0.85rem; color:#1b3026; font-weight:700; margin-top:10px;'>Gelesene Materialangaben (bei Bedarf anpassbar):</p>",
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
                    ergebnis_verlauf = text_mining_auswerten(text_eingabe)
                    eintrag = {**ergebnis_verlauf, "text": normalisiere_text(text_eingabe)}
                    if (
                        not st.session_state.scan_history
                        or st.session_state.scan_history[0].get("text") != eintrag["text"]
                    ):
                        st.session_state.scan_history.insert(0, eintrag)

            if st.session_state.show_evaluation:
                ergebnis = text_mining_auswerten(text_eingabe)
                st.info(f"💡 **Auswertung:** {ergebnis['begruendung']}")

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
            <strong>EcoLens (TM-Modell)</strong> blendet Waschangaben aus, zeigt Score und Blätter-Bewertung (1–5) sofort und blendet den gelesenen Materialtext erst auf Knopfdruck ein.
        </p>
    </div>
    """,
        unsafe_allow_html=True,
    )

# ==========================================
# FIXIERTE BOTTOM NAVIGATION BAR (STABIL)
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

