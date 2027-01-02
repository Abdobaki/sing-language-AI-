import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import main
from app.buffer import SpellerBuffer
from app.features import extract_features
from app.predictor import Predictor
from scripts import collect_data, collect_sequences
from scripts.analysis import (FEATURES, STATIC, duplicate_log, forest, original_overlap,
                              pose_groups, prepare, read_csv)
from scripts.download_dataset import RAW, verify


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = read_csv(RAW)
        cls.clean = prepare(cls.raw, raw=True, static_only=True)
        cls.hand = cls.raw.iloc[0, :-1].to_numpy(float).reshape(21, 3)

    def test_source(self):
        verify()
        self.assertEqual(self.raw.shape, (2203, 64))
        self.assertEqual(self.raw.label.nunique(), 28)
        self.assertEqual(original_overlap(self.raw), (0, 441))

    def test_clean(self):
        self.assertEqual(self.clean.shape, (1846, 64))
        self.assertEqual(set(self.clean.label), set(STATIC))
        self.assertEqual(self.clean[FEATURES].nunique().eq(1).sum(), 3)
        self.assertFalse(self.clean.duplicated(FEATURES).any())
        pd.testing.assert_frame_equal(prepare(self.clean), self.clean)

    def test_features(self):
        x = extract_features(self.hand)
        np.testing.assert_allclose(x, extract_features(self.hand * 3 + 2), atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(x[36:39]), 1)
        self.assertIsNone(extract_features([self.hand]))
        self.assertIsNone(extract_features(np.zeros_like(self.hand)))
        self.assertIsNone(extract_features(np.full_like(self.hand, np.nan)))

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "input.csv"
            for invalid in [np.nan, np.inf]:
                data = self.raw.head().copy()
                data.iloc[0, 4] = invalid
                data.to_csv(file, index=False)
                with self.assertRaises(ValueError):
                    read_csv(file)
            data.drop(columns="x0").to_csv(file, index=False)
            with self.assertRaises(ValueError):
                read_csv(file)
        with self.assertRaises(ValueError):
            prepare(self.raw)

    def test_repeat_trace(self):
        sample = self.clean.iloc[[0, 1, 2, 0, 0]].reset_index(drop=True)
        self.assertEqual(duplicate_log(sample).row_gap.tolist(), [0, 3, 4])
        self.assertEqual(len(prepare(sample)), 3)
        sample.loc[4, "label"] = "B"
        with self.assertRaisesRegex(ValueError, "conflicting"):
            prepare(sample)

    def test_transitive_groups(self):
        X = np.zeros((4, 63))
        X[:, 3:] = np.array([0, .015, .03, .1])[:, None]
        groups = pose_groups(X)
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[2], groups[3])

    def test_predictor(self):
        data = self.clean.groupby("label").head(2)
        X = data[FEATURES].to_numpy()
        model = forest().fit(X, data.label)
        self.assertEqual(model[0].get_support().sum(), 60)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pkl"
            joblib.dump(model, path)
            pred, confidence = Predictor(path).predict(X[0])
            self.assertEqual(pred, model.predict(X[:1])[0])
            self.assertAlmostEqual(confidence, model.predict_proba(X[:1]).max())

    def test_collection(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(collect_data, "__file__",
                str(Path(folder) / "scripts" / "collect_data.py")), patch("sys.argv",
                ["collect_data.py", "--label", "A"]), patch.object(collect_data, "Camera") as camera, \
                patch.object(collect_data, "HandDetector") as detector, patch.object(collect_data, "cv2") as cv:
            detector.return_value.detect.return_value = [self.hand]
            cv.waitKey.side_effect = [ord("s"), ord("q")]
            collect_data.main()
            saved = read_csv(Path(folder) / "data" / "landmarks.csv")
            self.assertEqual(saved.label.tolist(), ["A"])
            np.testing.assert_allclose(saved[FEATURES].values[0], extract_features(self.hand))
            camera.return_value.release.assert_called_once()
            detector.return_value.close.assert_called_once()

    def test_sequence_does_not_replace_a_file(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(collect_sequences, "__file__",
                str(Path(folder) / "scripts" / "collect_sequences.py")), patch("sys.argv",
                ["collect_sequences.py", "--word", "Hello"]), patch.object(collect_sequences, "Camera"), \
                patch.object(collect_sequences, "HandDetector") as detector, patch.object(collect_sequences, "cv2") as cv:
            output = Path(folder) / "data" / "sequences" / "Hello"
            output.mkdir(parents=True)
            np.save(output / "1.npy", self.hand)
            detector.return_value.detect.return_value = [self.hand]
            cv.waitKey.side_effect = [ord("s"), -1] + [-1] * 29 + [ord("q")]
            collect_sequences.main()
            np.testing.assert_array_equal(np.load(output / "1.npy"), self.hand)
            self.assertEqual(np.load(output / "2.npy").shape, (30, 63))

    def test_two_hands(self):
        left, right = np.zeros((2, 21, 3))
        right[8, 0] = .3
        self.assertTrue(main.detect_crossed_hands([left, right]))
        self.assertFalse(main.detect_crossed_hands([left]))

    def test_spelling(self):
        with patch("app.buffer.time.time", side_effect=[100, 100, 101, 104, 105]):
            buf = SpellerBuffer(debounce_time=.8)
            self.assertEqual(buf.process("A", True), "")
            self.assertEqual(buf.process("A", True), "A")
            self.assertEqual(buf.process("", False), "A ")
            self.assertEqual(buf.process("", True, True), "A")


if __name__ == "__main__":
    unittest.main()
