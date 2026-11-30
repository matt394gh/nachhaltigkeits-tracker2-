
import streamlit as st
from PIL import Image, ImageOps, ImageEnhance
import re

# --- SEITEN-KONFIGURATION ---
st.set_page_config(
    page_title="EcoLens - Etiketten-Scanner",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- SESSION STATE INITIALISIERUNG ---
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "scan"
if "scan_history" not in st.session_state:
    st.session_state.scan_history = []
if "last_ocr_text" not in st.session_state:
    st.session_state.last_ocr_text = ""

# --- ECHTES MOBILE-APP CSS (HANDY-FRAME & BOTTOM NAV) ---
st.markdown("""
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
""", unsafe_allow_html=True)


def bild_vorbereiten(image: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(image.convert("RGB"))
    w, h = img.size
    if max(w, h) < 1200:
        scale = 1200 / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    gray = ImageOps.grayscale(img)
    gray = ImageEnhance.Contrast(gray).enhance(2.0)
    gray = ImageEnhance.Sharpness(gray).enhance(2.0)
    return gray


def text_aus_bild_lesen(image: Image.Image) -> str:
    """Versucht zuerst Tesseract, dann EasyOCR – gibt den erkannten Text zurück."""
    vorbereitet = bild_vorbereiten(image)

    # 1. Versuch: pytesseract (falls installiert)
    try:
        import pytesseract
        txt = pytesseract.image_to_string(vorbereitet, lang="deu+eng")
        if txt and txt.strip():
            return txt.strip()
    except Exception:
        pass

    # 2. Versuch: EasyOCR (falls installiert)
    try:
        import numpy as np
        import easyocr

        @st.cache_resource
        def _get_reader():
            return easyocr.Reader(["de", "en"], gpu=False, verbose=False)

        reader = _get_reader()
        teile = reader.readtext(np.array(vorbereitet), detail=0)
        if teile:
            return " ".join(teile).strip()
    except Exception:
        pass

    return ""


def analysiere_etikett_text(raw_text: str) -> dict:
    """Wertet den tatsächlichen Text des Etiketts (z. B. 100% Polyester vs. Cotton/Bio) aus."""
    t = (raw_text or "").upper()
    t_norm = re.sub(r"\s+", " ", t).strip()

    # Prozentangaben wie "100% POLYESTER" oder "80% COTTON" finden
    anteile = re.findall(r"(\d{1,3})\s*%\s*([A-ZÄÖÜ]+)", t_norm)
    anteile_text = ", ".join([f"{p}% {m}" for p, m in anteile])

    hat_bio = any(k in t_norm for k in ["BIO", "ORGANIC", "GOTS", "RECYCLED", "RECYCELT", "RPET", "TENCEL", "LYOCELL"])
    hat_polyester = any(k in t_norm for k in ["POLYESTER", "PET", "ELASTHAN", "ELASTANE", "LYCRA", "NYLON", "POLYAMID", "ACRYL", "ACRYLIC"])
    hat_baumwolle = any(k in t_norm for k in ["COTTON", "BAUMWOLLE", "COTON"])
    hat_wolle = any(k in t_norm for k in ["WOOL", "WOLLE", "MERINO", "KASCHMIR", "CASHMERE"])
    hat_leinen = any(k in t_norm for k in ["LINEN", "LEINEN", "HEMP", "HANF"])

    if not t_norm:
        return {
            "name": "Kein Text im Bild lesbar",
            "score": 40,
            "kategorie": "Text nicht erkannt",
            "farbe": "#607d8b",
            "begruendung": "Auf dem Foto konnte kein Text entziffert werden. Fotografiere das Etikett näher und bei gutem Licht oder trage den Text unten manuell ein."
        }

    # Reines oder überwiegendes Polyester / Kunstfaser (ohne Bio/Recycled)
    if hat_polyester and not hat_bio and not hat_baumwolle:
        return {
            "name": "100% Polyester / Kunstfaser",
            "score": 28,
            "kategorie": "Synthetik (Kritisch)",
            "farbe": "#c62828",
            "begruendung": f"Im Etikettentext wurde Polyester/Kunstfaser erkannt ({anteile_text or t_norm[:60]}). Erdölbasiert, nicht biologisch abbaubar und setzt beim Waschen Mikrofasern frei."
        }

    # Mischgewebe mit Polyester + Baumwolle/Wolle
    if hat_polyester and (hat_baumwolle or hat_wolle) and not hat_bio:
        return {
            "name": "Mischgewebe (Kunstfaser + Naturfaser)",
            "score": 38,
            "kategorie": "Mischgewebe (Eingeschränkt)",
            "farbe": "#ef6c00",
            "begruendung": f"Erkanntes Mischgewebe ({anteile_text or t_norm[:60]}). Der Kunstfaser-Anteil erschwert das Recycling und verursacht Mikroplastik."
        }

    # Bio / Nachhaltig zertifiziert
    if hat_bio or hat_leinen:
        return {
            "name": "Bio- / Nachhaltiges Textil",
            "score": 88,
            "kategorie": "Nachhaltig & Vorbildlich",
            "farbe": "#2e7d32",
            "begruendung": f"Nachhaltige Kennzeichnung erkannt ({anteile_text or t_norm[:60]}). Geringere Umweltbelastung durch Bio-Anbau oder ressourcenschonende Fasern."
        }

    # Baumwolle oder Wolle (konventionell)
    if hat_baumwolle or hat_wolle:
        faser_label = "Baumwolle" if hat_baumwolle else "Wolle"
        return {
            "name": f"Konventionelle {faser_label}",
            "score": 52,
            "kategorie": "Naturfaser (Mittelfeld)",
            "farbe": "#ef6c00",
            "begruendung": f"Naturfaser ({faser_label}) im Etikettentext erkannt ({anteile_text or t_norm[:60]}). Biologisch abbaubar, aber konventioneller Anbau benötigt oft viel Wasser bzw. Pflegeaufwand."
        }

    # Anderer erkannter Text
    return {
        "name": f"Etikett-Inhalt: {t_norm[:35]}",
        "score": 50,
        "kategorie": "Text ausgewertet",
        "farbe": "#2d4a3e",
        "begruendung": f"Folgender Text wurde auf dem Etikett gelesen und ausgewertet: '{t_norm[:100]}'."
    }


# --- TOP APP HEADER ---
st.markdown("""
<div class="app-header">
    <p class="app-title">🌿 EcoLens</p>
    <span class="app-badge">TEXT-ANALYSE</span>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SEITENINHALT JE NACH AKTIVEM TAB
# ==========================================
tab = st.session_state.active_tab

if tab == "scan":
    st.markdown("""
    <div class="scan-card">
        <div class="scan-icon-circle">🏷️</div>
        <h3 style="margin:0 0 6px 0; color:#1b3026; font-size:1.15rem;">Waschetikett-Text auswerten</h3>
        <p style="margin:0; color:#5c7a6c; font-size:0.85rem;">
            Lädt ein Etikett-Foto, liest den Text aus und bewertet den Inhalt (z. B. 100% Polyester vs. Cotton).
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Etikett-Foto hochladen", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)

        with st.spinner("🔍 Lese Text vom Etikett..."):
            erkannt = text_aus_bild_lesen(image)
            st.session_state.last_ocr_text = erkannt

    st.markdown("<p style='font-size:0.85rem; color:#1b3026; font-weight:700; margin-top:10px;'>Erkannter Etikett-Text (bei Bedarf anpassbar):</p>", unsafe_allow_html=True)
    text_eingabe = st.text_input(
        "Etikett-Text",
        value=st.session_state.last_ocr_text,
        placeholder="z. B. 100% Polyester oder 100% Cotton",
        label_visibility="collapsed"
    )
    st.session_state.last_ocr_text = text_eingabe

    if uploaded_file is not None or text_eingabe.strip():
        ergebnis = analysiere_etikett_text(text_eingabe)

        if text_eingabe.strip():
            eintrag = {**ergebnis, "text": text_eingabe.strip()}
            if not st.session_state.scan_history or st.session_state.scan_history[0].get("text") != eintrag["text"]:
                st.session_state.scan_history.insert(0, eintrag)

        st.markdown(f"""
        <div class="result-card">
            <span class="score-pill" style="background-color: {ergebnis['farbe']}18; color: {ergebnis['farbe']};">
                ● {ergebnis['kategorie']}
            </span>
            <h2 style="margin: 2px 0 4px 0; color: #1b3026; font-size: 1.25rem;">{ergebnis['name']}</h2>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Eco Score", f"{ergebnis['score']} / 100")
        with col2:
            st.metric("Textquelle", "OCR / Text")

        st.progress(max(0, min(100, ergebnis["score"])) / 100.0)
        st.info(f"💡 **Auswertung:** {ergebnis['begruendung']}")

elif tab == "history":
    st.markdown("<h3 style='color:#1b3026; margin-bottom:12px;'>🕒 Etiketten-Verlauf</h3>", unsafe_allow_html=True)
    if not st.session_state.scan_history:
        st.info("Noch keine Etiketten ausgewertet.")
    else:
        for item in st.session_state.scan_history:
            st.markdown(f"""
            <div class="result-card" style="padding: 14px 18px; margin-bottom: 10px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong style="color:#1b3026; font-size:1.05rem;">{item['name']}</strong><br>
                        <span style="color:#5c7a6c; font-size:0.8rem;">{item['kategorie']} – „{item.get('text', '')}“</span>
                    </div>
                    <div style="font-size:1.2rem; font-weight:800; color:{item['farbe']};">
                        {item['score']}/100
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        if st.button("🗑️ Verlauf leeren"):
            st.session_state.scan_history = []
            st.rerun()

elif tab == "info":
    st.markdown("<h3 style='color:#1b3026; margin-bottom:12px;'>🌱 Über EcoLens</h3>", unsafe_allow_html=True)
    st.markdown("""
    <div class="result-card">
        <p style="color:#23382d; font-size:0.92rem; line-height:1.5;">
            <strong>EcoLens</strong> wertet den Inhalt von Waschetiketten aus und unterscheidet zwischen Polyester/Kunstfasern, Mischgeweben, Naturfasern und Bio-Materialien.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# FIXIERTE BOTTOM NAVIGATION BAR (STABIL)
# ==========================================
st.markdown('<div class="bottom-nav-container">', unsafe_allow_html=True)
nav1, nav2, nav3 = st.columns(3)

with nav1:
    if st.button("📸 Scannen", use_container_width=True):
        st.session_state.active_tab = "scan"
        st.rerun()

with nav2:
    if st.button("🕒 Verlauf", use_container_width=True):
        st.session_state.active_tab = "history"
        st.rerun()

with nav3:
    if st.button("ℹ️ Info", use_container_width=True):
        st.session_state.active_tab = "info"
        st.rerun()

st.markdown('</div>', unsafe_allow_html=True)
