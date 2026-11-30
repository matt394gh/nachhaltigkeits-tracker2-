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
if "last_uploaded_name" not in st.session_state:
    st.session_state.last_uploaded_name = None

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


MATERIAL_STICHWOERTER = (
    "POLYESTER", "PET", "ELASTHAN", "ELASTANE", "LYCRA", "NYLON", "POLYAMID",
    "ACRYL", "ACRYLIC", "VISCOSE", "VISKOSE", "COTTON", "BAUMWOLLE", "COTON",
    "KATOEN", "BAWELNA", "BAVLNA", "PAMUT", "WOOL", "WOLLE", "MERINO",
    "KASCHMIR", "CASHMERE", "LINEN", "LEINEN", "HEMP", "HANF", "TENCEL",
    "LYOCELL", "BIO", "ORGANIC", "GOTS", "RECYCLED", "RECYCELT", "RPET"
)


def hat_wort(text_upper: str, woerter: list[str]) -> bool:
    """Sucht als eigenes Token (auch getrennt durch /, Komma, Schrägstrich), vermeidet 'BIO' in 'BIOLOGICAL'."""
    for w in woerter:
        if re.search(rf"(?<![A-ZÄÖÜŁŚŹŻĆŃ]){re.escape(w)}(?![A-ZÄÖÜŁŚŹŻĆŃ])", text_upper):
            return True
    return False


def enthaelt_stoffbegriff(text: str) -> bool:
    u = (text or "").upper()
    return hat_wort(u, list(MATERIAL_STICHWOERTER))


def bild_varianten(image: Image.Image) -> list[Image.Image]:
    """Erzeugt mehrere skalierte, kontrastreiche und leicht gedrehte Varianten für schräge Etiketten."""
    base = ImageOps.exif_transpose(image.convert("RGB"))
    w, h = base.size
    if max(w, h) < 1600:
        scale = 1600 / max(w, h)
        base = base.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    varianten = []
    for angle in (0, 12, -12, 22, -22):
        rotated = base if angle == 0 else base.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))
        gray = ImageOps.grayscale(rotated)
        high_contrast = ImageEnhance.Sharpness(ImageEnhance.Contrast(gray).enhance(2.4)).enhance(2.2)
        varianten.append(high_contrast)

        # Schwellwert-Variante (gut bei hellem Etikett und dunkler Schrift)
        bw = high_contrast.point(lambda x: 255 if x > 155 else 0)
        varianten.append(bw)

    return varianten


def _ocr_single_image(img: Image.Image) -> str:
    # 1. Versuch: pytesseract
    try:
        import pytesseract
        for cfg in ("--psm 6", "--psm 4", "--psm 11"):
            txt = pytesseract.image_to_string(img, lang="deu+eng", config=cfg)
            if txt and txt.strip():
                return txt.strip()
    except Exception:
        pass

    # 2. Versuch: EasyOCR
    try:
        import numpy as np
        import easyocr

        @st.cache_resource
        def _get_reader():
            return easyocr.Reader(["de", "en"], gpu=False, verbose=False)

        reader = _get_reader()
        teile = reader.readtext(np.array(img), detail=0)
        if teile:
            return " ".join(teile).strip()
    except Exception:
        pass

    return ""


def text_aus_bild_lesen(image: Image.Image) -> str:
    """Testet Varianten, bis ein sinnvoller Material-/Etikettentext erkannt wird."""
    bester_text = ""

    for variante in bild_varianten(image):
        txt = _ocr_single_image(variante)
        if not txt:
            continue
        sauber = re.sub(r"\s+", " ", txt).strip()
        if enthaelt_stoffbegriff(sauber):
            return sauber
        # Nur als Fallback merken, wenn Buchstaben/Zahlen statt reiner Satzzeichen drin sind
        alnum_count = sum(ch.isalnum() for ch in sauber)
        if alnum_count > sum(ch.isalnum() for ch in bester_text):
            bester_text = sauber

    return bester_text


def analysiere_etikett_text(raw_text: str) -> dict:
    t = (raw_text or "").upper()
    # Schrägstriche und Sonderzeichen durch Leerzeichen ersetzen, damit Wörter sauber getrennt sind
    t_getrennt = re.sub(r"[^A-Z0-9%ÄÖÜŁŚŹŻĆŃ]+", " ", t)
    t_norm = re.sub(r"\s+", " ", t_getrennt).strip()

    if not t_norm:
        return {
            "name": "Kein Text im Bild lesbar",
            "score": 40,
            "kategorie": "Text nicht erkannt",
            "farbe": "#607d8b",
            "begruendung": "Auf dem Foto konnte kein Text entziffert werden. Fotografiere das Etikett näher und bei gutem Licht oder trage den Text unten manuell ein."
        }

    # Prozentangaben wie "100% BAUMWOLLE" oder "70% BAUMWOLLE 30% POLYESTER" extrahieren
    treffer = re.findall(r"(\d{1,3})\s*%\s*([A-ZÄÖÜŁŚŹŻĆŃ]+)", t_norm)
    anteile_str = ", ".join([f"{p}% {m.title()}" for p, m in treffer])

    poly_prozent = 0
    baumwolle_prozent = 0
    for p_str, stoff in treffer:
        p = int(p_str)
        if hat_wort(stoff, ["POLYESTER", "PET", "ELASTHAN", "ELASTANE", "LYCRA", "NYLON", "POLYAMID", "ACRYL", "ACRYLIC"]):
            poly_prozent = max(poly_prozent, p)
        if hat_wort(stoff, ["COTTON", "BAUMWOLLE", "COTON", "KATOEN", "BAWELNA", "BAVLNA", "PAMUT"]):
            baumwolle_prozent = max(baumwolle_prozent, p)

    ist_bio = hat_wort(t_norm, ["BIO", "ORGANIC", "GOTS", "RECYCLED", "RECYCELT", "RPET"])
    ist_oeko_faser = hat_wort(t_norm, ["TENCEL", "LYOCELL", "HEMP", "HANF", "LINEN", "LEINEN"])
    ist_poly = hat_wort(t_norm, ["POLYESTER", "PET", "ELASTHAN", "ELASTANE", "LYCRA", "NYLON", "POLYAMID", "ACRYL", "ACRYLIC"])
    ist_baumwolle = hat_wort(t_norm, ["COTTON", "BAUMWOLLE", "COTON", "KATOEN", "BAWELNA", "BAVLNA", "PAMUT"])
    ist_wolle = hat_wort(t_norm, ["WOOL", "WOLLE", "MERINO", "KASCHMIR", "CASHMERE"])

    # 1. Bio / Nachhaltig zertifiziert
    if ist_bio:
        return {
            "name": "Bio- / Nachhaltig zertifiziertes Textil",
            "score": 88,
            "kategorie": "Nachhaltig & Vorbildlich",
            "farbe": "#2e7d32",
            "begruendung": f"Nachhaltige Kennzeichnung erkannt ({anteile_str or t_norm[:60]}). Geringere Umweltbelastung durch Bio-Anbau oder Recycling."
        }

    # 2. Reines Polyester / Kunstfaser
    if ist_poly and (poly_prozent >= 90 or (not ist_baumwolle and not ist_wolle)):
        return {
            "name": "100% Polyester / Kunstfaser",
            "score": 25,
            "kategorie": "Synthetik (Kritisch)",
            "farbe": "#c62828",
            "begruendung": f"Reine Kunstfaser erkannt ({anteile_str or 'Polyester'}). Erdölbasiert, nicht biologisch abbaubar und setzt beim Waschen Mikroplastik frei."
        }

    # 3. Mischgewebe (z. B. 70% Baumwolle, 30% Polyester)
    if ist_poly and (ist_baumwolle or ist_wolle):
        score = max(35, min(70, 80 - int(poly_prozent * 0.8))) if poly_prozent > 0 else 48
        return {
            "name": f"Mischgewebe ({anteile_str or 'Natur + Kunstfaser'})",
            "score": score,
            "kategorie": "Mischgewebe (Teilweise Kunstfaser)",
            "farbe": "#ef6c00",
            "begruendung": f"Mischgewebe erkannt ({anteile_str or t_norm[:60]}). Der Naturfaseranteil überwiegt zwar oft, der Kunstfaseranteil erschwert jedoch das sortenreine Recycling und verursacht Mikroplastik."
        }

    # 4. Naturfaser / Baumwolle / Wolle / Leinen / Tencel
    if ist_baumwolle or ist_wolle or ist_oeko_faser:
        if ist_oeko_faser:
            return {
                "name": f"Natur-/Cellulosefaser ({anteile_str or t_norm[:40]})",
                "score": 82,
                "kategorie": "Ressourcenschonende Faser",
                "farbe": "#2e7d32",
                "begruendung": f"Umweltschonende Faser erkannt ({anteile_str or t_norm[:60]}). Biologisch abbaubar und meist ressourcenschonender als Polyester."
            }
        faser = "Baumwolle" if ist_baumwolle else "Wolle"
        anteile_anzeige = anteile_str or ("100%" if "100" in t_norm else faser)
        return {
            "name": f"Konventionelle {faser} ({anteile_anzeige})",
            "score": 58,
            "kategorie": "Naturfaser (Mittelfeld)",
            "farbe": "#2e7d32" if "100%" in anteile_anzeige else "#ef6c00",
            "begruendung": f"Naturfaser ({faser}) im Etikettentext erkannt ({anteile_anzeige}). Biologisch abbaubar und ohne Kunstfaser, aber ohne Bio-Siegel im Anbau weniger nachhaltig als Bio-Baumwolle oder Leinen."
        }

    # Wenn nur Wirrwarr-Zeichen ohne erkennbare Stoffwörter erkannt wurden
    if not enthaelt_stoffbegriff(t_norm):
        return {
            "name": "Etikett-Text unklar erkannt",
            "score": 45,
            "kategorie": "Bitte Text prüfen",
            "farbe": "#ef6c00",
            "begruendung": f"Die OCR hat nur '{t_norm[:50]}' gelesen und keinen Stoffbegriff gefunden. Du kannst unten direkt z. B. '100% Baumwolle' eingeben oder ein geraderes Foto laden."
        }

    return {
        "name": f"Etikett-Text: {t_norm[:35]}",
        "score": 50,
        "kategorie": "Text ausgewertet",
        "farbe": "#2d4a3e",
        "begruendung": f"Ausgelesener Text: '{t_norm[:100]}'."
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
            Lädt ein Etikett-Foto, liest den Text aus und bewertet den Inhalt (z. B. 100% Polyester, Mischgewebe oder 100% Baumwolle).
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Etikett-Foto hochladen", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)

        file_key = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.last_uploaded_name != file_key:
            with st.spinner("🔍 Lese Text vom Etikett..."):
                erkannt = text_aus_bild_lesen(image)
            st.session_state.last_ocr_text = erkannt
            st.session_state.last_uploaded_name = file_key

    st.markdown("<p style='font-size:0.85rem; color:#1b3026; font-weight:700; margin-top:10px;'>Erkannter Etikett-Text (bei Bedarf anpassbar):</p>", unsafe_allow_html=True)
    text_eingabe = st.text_input(
        "Etikett-Text",
        value=st.session_state.last_ocr_text,
        placeholder="z. B. 100% Baumwolle oder 100% Polyester",
        label_visibility="collapsed"
    )
    st.session_state.last_ocr_text = text_eingabe

    if uploaded_file is not None or text_eingabe.strip():
        ergebnis = analysiere_etikett_text(text_eingabe)

        if text_eingabe.strip() and enthaelt_stoffbegriff(text_eingabe):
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
            <strong>EcoLens</strong> wertet den Inhalt von Waschetiketten aus und unterscheidet zwischen 100% Polyester, Mischgeweben, konventionellen Naturfasern und Bio-/Nachhaltigkeitskennzeichnungen.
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
