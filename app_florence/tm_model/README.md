# EcoLens-Türsteher trainieren und aktualisieren

EcoLens erwartet ein **Google Teachable Machine Image Project** mit genau diesen zwei Klassen:

1. `Etikett` – ein Waschetikett ist im Bild erkennbar.
2. `Kleidung` – normale Kleidung oder ein anderes Motiv ohne erkennbares Waschetikett.

## Trainingsbilder sammeln

Nutze eigene, echte Fotos. Für einen ersten brauchbaren Versuch sollten beide Klassen möglichst ausgewogen sein und jeweils viele unterschiedliche Aufnahmen enthalten (als Startpunkt etwa 50–100 pro Klasse, mehr ist besser). Variiere Perspektive, Abstand, Licht, Farben, Kleidungsstücke, Hintergründe und Smartphones. Die Klasse `Kleidung` sollte auch typische Fehl-Uploads wie andere Gegenstände enthalten. Vermeide nahezu identische Serien und halte eine separate Gruppe von Fotos zum unabhängigen Prüfen zurück. Es liegen im Repository derzeit keine Trainingsbildsammlungen bei.

## In Teachable Machine trainieren

1. Öffne [Teachable Machine](https://teachablemachine.withgoogle.com/) und wähle **Get Started → Image Project → Standard image model**.
2. Benenne die Klassen exakt `Etikett` und `Kleidung` und lade die zugehörigen eigenen Bilder in die richtigen Klassen.
3. Trainiere das Modell mit **Train Model**. Prüfe danach die Vorschau mit neuen Fotos aus beiden Kategorien. Ergänze bei Verwechslungen passende reale Beispiele und trainiere erneut.
4. Wähle **Export Model → TensorFlow → Keras** und exportiere das Modell. Die App verwendet TensorFlow 2.22.0 mit `tf-keras` 2.22.0 im Legacy-Keras-Modus, weil dieser das Teachable-Machine-HDF5-Modell zuverlässig laden kann und mit dem aktuellen Streamlit-Protobuf-Bereich zusammenpasst. Diese Kombination sowie `numpy<2` sind in `requirements.txt` festgehalten. Der Modelloader nutzt `tensorflow.keras` und setzt `TF_USE_LEGACY_KERAS` vor dem ersten TensorFlow-Import.

## Export in EcoLens einfügen

Kopiere aus dem Export die beiden Dateien nach `app_florence/tm_model/` und ersetze dort die vorhandenen Dateien:

- `keras_model.h5`
- `labels.txt`

Die Labeldatei muss eine Zeile pro Ausgabeklasse enthalten, z. B. `0 Etikett` und `1 Kleidung`. Die Reihenfolge muss mit der Reihenfolge des Modellausgangs übereinstimmen; übernimm daher die vom Export erzeugte Datei. Starte Streamlit anschließend neu, damit der gecachte Modelloader neu lädt.

EcoLens prüft beim Laden, ob beide Klassen vorhanden sind und ob die Anzahl der Modellausgaben zur Labeldatei passt. Ohne gültiges Modell wird der Scan gestoppt; Florenz, OCR und Nachhaltigkeitsbewertung werden dann nicht ausgeführt. Freigabe gibt es ausschließlich bei einer Etikett-Wahrscheinlichkeit von mindestens 60 %.

Nach einer Änderung von `requirements.txt` muss Streamlit die App-Umgebung neu aufbauen. TensorFlow 2.22 stellt Linux-Wheels für Python 3.12 bis 3.14 bereit. Falls die App in Streamlit Community Cloud auf Python 3.15 eingestellt ist, wähle in den App-Einstellungen Python 3.14; die Python-Version lässt sich bei einer bestehenden App nur durch Löschen und erneutes Bereitstellen ändern.

## Vor dem Einsatz prüfen

Teste mit zurückgehaltenen, nicht zum Training verwendeten Fotos: Waschetiketten, Kleidung ohne sichtbares Etikett und andere Gegenstände. Prüfe auch unscharfe oder ungewöhnliche Fotos. Das Modell ist erst nach einem erfolgreichen Lauf dieser Tests und dem Einfügen des eigenen Exports aktualisiert.
