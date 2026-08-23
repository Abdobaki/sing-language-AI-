import os
import joblib
import numpy as np
import warnings

# Suppress the scikit-learn parallel warning that floods the terminal during real-time inference
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")

class Predictor:
    """Loads a trained model and predicts sign letters from feature vectors."""

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "models",
                "sign_model.pkl",
            )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Run scripts/train_model.py first."
            )

        self.model = joblib.load(model_path)
        print(f"Model loaded from {model_path}")

    def predict(self, features):
        """Predict the sign letter and confidence from a 63-element feature vector.

        Args:
            features: numpy array of shape (63,).

        Returns:
            (letter, confidence) where confidence is a float [0, 1].
        """
        features_2d = features.reshape(1, -1)
        
        # Suppress warnings temporarily during prediction as well to be absolutely safe
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            letter = self.model.predict(features_2d)[0]
            probabilities = self.model.predict_proba(features_2d)[0]
            
        confidence = float(np.max(probabilities))
        return letter, confidence
