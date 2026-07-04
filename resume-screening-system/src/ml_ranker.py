"""
ml_ranker.py — Gradient Boosting-based candidate ranking model.

Wraps a GradientBoostingRegressor trained on synthetic (or historical) data
to produce a final 0-100 score for each candidate and rank them.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Feature order must be consistent between training and inference
FEATURE_ORDER = [
    "semantic_similarity",
    "skill_overlap",
    "experience_score",
    "education_score",
    "composite_score",
]


class CandidateRanker:
    """
    ML-based candidate ranking using GradientBoostingRegressor.

    The model is trained on (feature_vector → label) pairs where labels are
    float scores in [0, 1] representing overall candidate quality.
    """

    def __init__(self) -> None:
        """Initialise the ranker with an untrained GBR model and a feature scaler."""
        from sklearn.ensemble import GradientBoostingRegressor  # type: ignore
        from sklearn.preprocessing import StandardScaler  # type: ignore

        self.model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            min_samples_split=5,
            subsample=0.8,
            random_state=42,
        )
        self.scaler = StandardScaler()
        self._is_trained = False

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    @staticmethod
    def _features_to_vector(nlp_scores_dict: Dict[str, float]) -> np.ndarray:
        """
        Convert the NLPScorer output dict to a fixed-length numpy feature vector.

        Feature order: [semantic_similarity, skill_overlap, experience_score,
                        education_score, composite_score]

        Args:
            nlp_scores_dict: Dict produced by NLPScorer.compute_composite_nlp_score().

        Returns:
            1-D numpy array of shape (5,).
        """
        vector = np.array(
            [nlp_scores_dict.get(feat, 0.0) for feat in FEATURE_ORDER],
            dtype=np.float64,
        )
        return vector

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, candidates_features_list: List[Dict[str, float]], labels: List[float]) -> None:
        """
        Train the ranking model on historical labelled data.

        Args:
            candidates_features_list: List of score dicts (from NLPScorer).
            labels: Corresponding float labels in [0, 1] — ground-truth quality scores.
        """
        if len(candidates_features_list) != len(labels):
            raise ValueError("candidates_features_list and labels must have the same length.")

        X = np.array([self._features_to_vector(d) for d in candidates_features_list])
        y = np.array(labels, dtype=np.float64)

        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self._is_trained = True
        logger.info("CandidateRanker trained on %d samples.", len(labels))

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_score(self, nlp_scores_dict: Dict[str, float]) -> float:
        """
        Predict the final quality score for a single candidate.

        Args:
            nlp_scores_dict: Score dict from NLPScorer.

        Returns:
            Float in [0, 100].
        """
        if not self._is_trained:
            # Fall back to scaled composite score if model hasn't been trained
            logger.warning("Model not trained; falling back to composite score × 100.")
            return round(nlp_scores_dict.get("composite_score", 0.0) * 100, 2)

        vec = self._features_to_vector(nlp_scores_dict).reshape(1, -1)
        vec_scaled = self.scaler.transform(vec)
        raw_score = float(self.model.predict(vec_scaled)[0])
        # Clamp to [0, 1] then scale to [0, 100]
        clamped = max(0.0, min(1.0, raw_score))
        return round(clamped * 100, 2)

    def rank_candidates(self, candidates_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rank a list of candidates by their predicted scores.

        Args:
            candidates_list: List of dicts, each with:
                - 'name' (str): Candidate identifier / filename.
                - 'nlp_scores' (dict): Output from NLPScorer.compute_composite_nlp_score().

        Returns:
            Sorted list (highest score first), each item augmented with:
                - 'rank' (int)
                - 'final_score' (float 0-100)
                - 'sub_scores' (dict)
        """
        scored = []
        for candidate in candidates_list:
            nlp_scores = candidate.get("nlp_scores", {})
            final_score = self.predict_score(nlp_scores)
            scored.append({
                "name": candidate.get("name", "Unknown"),
                "final_score": final_score,
                "sub_scores": nlp_scores,
                **{k: v for k, v in candidate.items() if k not in ("name", "nlp_scores")},
            })

        # Sort descending by final score
        scored.sort(key=lambda x: x["final_score"], reverse=True)

        # Assign ranks (ties share the same rank)
        rank = 1
        for i, item in enumerate(scored):
            if i > 0 and item["final_score"] < scored[i - 1]["final_score"]:
                rank = i + 1
            item["rank"] = rank

        return scored

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_model(self, filepath: str) -> None:
        """
        Serialise the trained model and scaler to a .joblib file.

        Args:
            filepath: Destination path (e.g. 'models/ranker.joblib').
        """
        try:
            import joblib  # type: ignore

            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            payload = {"model": self.model, "scaler": self.scaler, "trained": self._is_trained}
            joblib.dump(payload, filepath)
            logger.info("Model saved to %s", filepath)
        except Exception as exc:
            logger.error("Failed to save model: %s", exc)
            raise

    def load_model(self, filepath: str) -> None:
        """
        Load a previously saved model from a .joblib file.

        Args:
            filepath: Path to the saved .joblib file.
        """
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        try:
            import joblib  # type: ignore

            payload = joblib.load(filepath)
            self.model = payload["model"]
            self.scaler = payload["scaler"]
            self._is_trained = payload.get("trained", True)
            logger.info("Model loaded from %s", filepath)
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            raise

    # ------------------------------------------------------------------
    # Synthetic training data
    # ------------------------------------------------------------------

    @staticmethod
    def generate_synthetic_training_data(
        n_samples: int = 500,
    ) -> Tuple[List[Dict[str, float]], List[float]]:
        """
        Generate synthetic training data for bootstrapping the ML model.

        The ground-truth label is a noisy weighted combination of the input
        features — the same weights used in NLPScorer — so the model learns
        a meaningful signal without real labelled data.

        Args:
            n_samples: Number of synthetic samples to generate.

        Returns:
            Tuple of (feature_dicts, labels).
        """
        rng = np.random.default_rng(seed=42)

        feature_dicts = []
        labels = []

        for _ in range(n_samples):
            # Simulate realistic score distributions
            semantic_sim = float(np.clip(rng.beta(3, 3), 0.0, 1.0))
            skill_overlap = float(np.clip(rng.beta(2, 2), 0.0, 1.0))
            experience_score = float(np.clip(rng.beta(4, 2), 0.0, 1.0))
            education_score = float(rng.choice([0.25, 0.50, 0.75, 1.0], p=[0.1, 0.2, 0.3, 0.4]))

            composite = (
                0.35 * semantic_sim
                + 0.35 * skill_overlap
                + 0.15 * experience_score
                + 0.15 * education_score
            )

            # Ground-truth: composite + small noise, clamped to [0, 1]
            noise = float(rng.normal(0, 0.03))
            label = float(np.clip(composite + noise, 0.0, 1.0))

            feature_dicts.append({
                "semantic_similarity": semantic_sim,
                "skill_overlap": skill_overlap,
                "experience_score": experience_score,
                "education_score": education_score,
                "composite_score": composite,
            })
            labels.append(label)

        return feature_dicts, labels
