"""Pure helpers for the EcoLens Teachable Machine gate."""

import math

ETIKETT_SCHWELLE = 0.60


def etikett_index_finden(labels: list[str]) -> int | None:
    """Return the Etikett class index; accept the legacy TM label spelling."""
    for index, label in enumerate(labels):
        normalized = label.strip().lower()
        if normalized in {"etikett", "etiket", "label"}:
            return index
    return None


def freigegeben_nach_wahrscheinlichkeit(etikett_prob: float) -> bool:
    """Only the Etikett probability determines access to Florenz."""
    return math.isfinite(etikett_prob) and etikett_prob >= ETIKETT_SCHWELLE


def bewerte_wahrscheinlichkeiten(labels: list[str], probabilities) -> tuple[float, bool]:
    """Select Etikett probability by its label, never by the winning class."""
    index = etikett_index_finden(labels)
    if index is None or index >= len(probabilities):
        raise ValueError("Etikett-Klasse fehlt in den Modell-Ausgaben")
    probability = float(probabilities[index])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Ungültige Etikett-Wahrscheinlichkeit")
    return probability, freigegeben_nach_wahrscheinlichkeit(probability)


def modell_fehler_gate(message: str) -> dict:
    """Fail closed when the model is missing, invalid, or cannot predict."""
    return {
        "status": "stop",
        "freigegeben": False,
        "etikett_prob": 0.0,
        "top_label": "Modell nicht verfügbar",
        "top_prob": 0.0,
        "info": f"Prüfung nicht möglich: {message}",
    }


def florenz_nur_nach_freigabe(gate: dict, florenz_fn, image):
    """Invoke the supplied Florenz step only after a positive gate decision."""
    if not gate.get("freigegeben", False):
        return None
    return florenz_fn(image)
