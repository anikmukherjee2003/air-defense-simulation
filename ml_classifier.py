"""
ml_classifier.py
Trains and serves a RandomForest threat classifier.
Generates synthetic training data from ThreatGenerator + FeatureExtractor.
"""

import numpy as np
import logging
from typing import Tuple, List, Optional
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os

from threat_generator import ThreatGenerator, THREAT_PROFILES
from feature_extractor import FeatureExtractor

logger = logging.getLogger(__name__)


class ThreatClassifier:
    """
    ML-based threat classifier using RandomForest.
    Auto-generates synthetic training data if not pre-trained.
    """

    def __init__(self, model_type: str = "random_forest"):
        """
        Args:
            model_type: 'random_forest' or 'gradient_boosting'.
        """
        self.label_encoder = LabelEncoder()
        self.feature_extractor = FeatureExtractor()
        self.model_type = model_type
        self.model: Optional[RandomForestClassifier] = None
        self.classes_: Optional[List[str]] = None
        self._is_trained = False

    def _build_model(self):
        if self.model_type == "gradient_boosting":
            return GradientBoostingClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.1, random_state=42
            )
        return RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1
        )

    def generate_training_data(self, n_samples_per_class: int = 300,
                                seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """
        Synthesize training data by simulating threats and extracting features.

        Returns:
            X: feature matrix (n, 10)
            y: string labels (n,)
        """
        gen = ThreatGenerator(seed=seed)
        X_list, y_list = [], []

        for threat_type in THREAT_PROFILES:
            for _ in range(n_samples_per_class):
                threat = gen.generate_threat(threat_type=threat_type)
                features = self.feature_extractor.extract(threat)
                X_list.append(features)
                y_list.append(threat_type)

        X = np.stack(X_list)
        y = np.array(y_list)
        return X, y

    def train(self, n_samples_per_class: int = 300, verbose: bool = True) -> dict:
        """
        Train the classifier on synthetic data.

        Returns:
            dict with training metrics.
        """
        logger.info("Generating synthetic training data...")
        X, y = self.generate_training_data(n_samples_per_class)
        y_enc = self.label_encoder.fit_transform(y)
        self.classes_ = list(self.label_encoder.classes_)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=0.2, stratify=y_enc, random_state=42
        )

        self.model = self._build_model()
        logger.info(f"Training {self.model_type} classifier on {len(X_train)} samples...")
        self.model.fit(X_train, y_train)
        self._is_trained = True

        y_pred = self.model.predict(X_test)
        report = classification_report(
            y_test, y_pred,
            target_names=self.classes_,
            output_dict=True
        )

        if verbose:
            print("\n=== Classifier Training Report ===")
            print(classification_report(y_test, y_pred, target_names=self.classes_))

        accuracy = float(report["accuracy"])
        logger.info(f"Classifier accuracy: {accuracy:.3f}")
        return {"accuracy": accuracy, "report": report}

    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        """
        Predict threat class and confidence.

        Args:
            features: np.ndarray of shape (10,) or (1, 10).

        Returns:
            (predicted_class: str, confidence: float)
        """
        if not self._is_trained:
            raise RuntimeError("Classifier is not trained. Call train() first.")

        if features.ndim == 1:
            features = features.reshape(1, -1)

        proba = self.model.predict_proba(features)[0]
        class_idx = int(np.argmax(proba))
        confidence = float(proba[class_idx])
        predicted_class = self.classes_[class_idx]
        return predicted_class, confidence

    def predict_batch(self, features_matrix: np.ndarray) -> List[Tuple[str, float]]:
        """Predict for a batch of feature vectors."""
        if not self._is_trained:
            raise RuntimeError("Classifier is not trained. Call train() first.")

        probas = self.model.predict_proba(features_matrix)
        results = []
        for proba in probas:
            class_idx = int(np.argmax(proba))
            results.append((self.classes_[class_idx], float(proba[class_idx])))
        return results

    def save(self, path: str = "classifier.joblib"):
        """Persist the trained model to disk."""
        joblib.dump({
            "model": self.model,
            "label_encoder": self.label_encoder,
            "classes": self.classes_,
            "model_type": self.model_type,
        }, path)
        logger.info(f"Classifier saved to {path}")

    def load(self, path: str = "classifier.joblib"):
        """Load a trained model from disk."""
        data = joblib.load(path)
        self.model = data["model"]
        self.label_encoder = data["label_encoder"]
        self.classes_ = data["classes"]
        self.model_type = data["model_type"]
        self._is_trained = True
        logger.info(f"Classifier loaded from {path}")
