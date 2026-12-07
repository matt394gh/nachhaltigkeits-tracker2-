import unittest

from gate_logic import (
    bewerte_wahrscheinlichkeiten,
    etikett_index_finden,
    florenz_nur_nach_freigabe,
    freigegeben_nach_wahrscheinlichkeit,
    modell_fehler_gate,
)


class GateLogicTests(unittest.TestCase):
    def test_threshold_just_below_exact_and_above(self):
        self.assertFalse(freigegeben_nach_wahrscheinlichkeit(0.5999))
        self.assertTrue(freigegeben_nach_wahrscheinlichkeit(0.60))
        self.assertTrue(freigegeben_nach_wahrscheinlichkeit(0.6001))
        self.assertFalse(freigegeben_nach_wahrscheinlichkeit(float("nan")))
        self.assertFalse(freigegeben_nach_wahrscheinlichkeit(float("inf")))

    def test_uses_etikett_probability_even_when_other_class_is_higher(self):
        labels = ["Kleidung", "Etikett"]
        probability, approved = bewerte_wahrscheinlichkeiten(labels, [0.55, 0.45])
        self.assertEqual(probability, 0.45)
        self.assertFalse(approved)

    def test_finds_etikett_by_label_not_position(self):
        self.assertEqual(etikett_index_finden(["Kleidung", "Etikett"]), 1)

    def test_missing_etikett_class_is_invalid(self):
        with self.assertRaises(ValueError):
            bewerte_wahrscheinlichkeiten(["Kleidung"], [1.0])

    def test_missing_model_fails_closed(self):
        gate = modell_fehler_gate("keras_model.h5 fehlt")
        self.assertFalse(gate["freigegeben"])
        self.assertEqual(gate["status"], "stop")

    def test_rejected_gate_never_calls_florenz(self):
        calls = []
        result = florenz_nur_nach_freigabe(
            {"freigegeben": False}, lambda image: calls.append(image), object()
        )
        self.assertIsNone(result)
        self.assertEqual(calls, [])

    def test_approved_gate_calls_florenz(self):
        image = object()
        calls = []
        result = florenz_nur_nach_freigabe(
            {"freigegeben": True}, lambda passed: calls.append(passed) or "ok", image
        )
        self.assertEqual(result, "ok")
        self.assertEqual(calls, [image])


if __name__ == "__main__":
    unittest.main()
