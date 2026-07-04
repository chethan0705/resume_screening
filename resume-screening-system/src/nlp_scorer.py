"""
nlp_scorer.py — NLP-based scoring of candidates against a job description.

Computes:
  - Semantic similarity via SentenceTransformer embeddings
  - Skill overlap (Jaccard + critical-skill bonus)
  - Experience alignment
  - Education alignment
  - A weighted composite score
"""

import logging
import math
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Education levels mapped to a numeric scale for comparison
EDUCATION_SCALE: Dict[str, int] = {
    "unknown": 0,
    "high school": 1,
    "associate": 2,
    "bachelor's": 3,
    "master's": 4,
    "phd": 5,
}

# Skills considered "critical" receive a bonus weight in skill matching
CRITICAL_SKILLS = {
    "python", "java", "machine learning", "deep learning", "aws", "gcp",
    "docker", "kubernetes", "sql", "tensorflow", "pytorch", "rest api",
    "microservices", "postgresql", "ci/cd",
}

# Scoring weights for composite score
WEIGHTS = {
    "semantic_similarity": 0.35,
    "skill_overlap": 0.35,
    "experience_score": 0.15,
    "education_score": 0.15,
}


class NLPScorer:
    """
    Computes multi-dimensional NLP-based scores comparing a candidate's
    extracted features to a job description's requirements.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """
        Initialise the NLP scorer.

        Args:
            model_name: SentenceTransformer model identifier. Defaults to
                        'all-MiniLM-L6-v2' (fast, 80MB, strong performance).
        """
        self.model_name = model_name
        self.model = self._load_model(model_name)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    @staticmethod
    def _load_model(model_name: str):
        """Load SentenceTransformer model with a graceful fallback."""
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            logger.info("Loading SentenceTransformer model '%s'…", model_name)
            return SentenceTransformer(model_name)
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. Semantic similarity will use TF-IDF fallback."
            )
            return None
        except Exception as exc:
            logger.warning("Failed to load SentenceTransformer: %s. Using TF-IDF fallback.", exc)
            return None

    # ------------------------------------------------------------------
    # Individual scoring components
    # ------------------------------------------------------------------

    def compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        Compute cosine similarity between sentence embeddings of two texts.

        Falls back to TF-IDF cosine similarity if SentenceTransformer is
        unavailable.

        Args:
            text1: First text (e.g. resume summary).
            text2: Second text (e.g. job description).

        Returns:
            Float in [0.0, 1.0].
        """
        if not text1 or not text2:
            return 0.0

        if self.model is not None:
            return self._sentence_transformer_similarity(text1, text2)
        return self._tfidf_similarity(text1, text2)

    def _sentence_transformer_similarity(self, text1: str, text2: str) -> float:
        """Compute cosine similarity using SentenceTransformer embeddings."""
        try:
            embeddings = self.model.encode([text1, text2], convert_to_numpy=True)
            vec1, vec2 = embeddings[0], embeddings[1]
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            if norm1 == 0 or norm2 == 0:
                return 0.0
            similarity = float(np.dot(vec1, vec2) / (norm1 * norm2))
            # Clamp to [0, 1] — cosine similarity can be slightly negative for
            # unrelated texts; we treat negative as 0 for scoring purposes.
            return max(0.0, min(1.0, similarity))
        except Exception as exc:
            logger.error("SentenceTransformer encoding failed: %s", exc)
            return self._tfidf_similarity(text1, text2)

    @staticmethod
    def _tfidf_similarity(text1: str, text2: str) -> float:
        """Compute cosine similarity using TF-IDF vectors (fallback)."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
            from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

            vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
            tfidf_matrix = vectorizer.fit_transform([text1, text2])
            sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
            return float(sim[0][0])
        except Exception as exc:
            logger.error("TF-IDF fallback failed: %s", exc)
            return 0.0

    def compute_skill_overlap_score(
        self,
        candidate_skills: List[str],
        jd_skills: List[str],
    ) -> float:
        """
        Compute a skill match score combining Jaccard similarity with a bonus
        for matching critical skills.

        Score = 0.7 * jaccard + 0.3 * critical_match_ratio

        Args:
            candidate_skills: Skills extracted from the candidate's resume.
            jd_skills: Skills required by the job description.

        Returns:
            Float in [0.0, 1.0].
        """
        if not jd_skills:
            return 1.0  # No requirements specified → no penalty

        cand_set = set(s.lower() for s in candidate_skills)
        jd_set = set(s.lower() for s in jd_skills)

        intersection = cand_set & jd_set
        union = cand_set | jd_set

        jaccard = len(intersection) / len(union) if union else 0.0

        # Critical skill bonus
        required_critical = jd_set & CRITICAL_SKILLS
        if required_critical:
            matched_critical = intersection & CRITICAL_SKILLS
            critical_ratio = len(matched_critical) / len(required_critical)
        else:
            critical_ratio = 1.0  # No critical skills required

        combined = 0.7 * jaccard + 0.3 * critical_ratio
        return min(1.0, combined)

    @staticmethod
    def compute_experience_score(
        candidate_years: float,
        required_years: float,
    ) -> float:
        """
        Score how well the candidate's experience level matches the requirement.

        Scoring logic:
          - Exact or above by ≤2 years → full marks (1.0), slight over-experience cap
          - Under required → linearly penalised (score = candidate/required)
          - Significantly over-experienced (>4 years above) → capped at 0.95
            to model potential "overqualified" flag

        Args:
            candidate_years: Years of experience in the resume.
            required_years: Years required by the job description.

        Returns:
            Float in [0.0, 1.0].
        """
        if required_years <= 0:
            return 1.0  # No requirement → full score

        if candidate_years <= 0:
            return 0.0

        ratio = candidate_years / required_years

        if ratio < 1.0:
            # Under-qualified: linear penalty
            return round(ratio * 0.9, 4)  # slight additional discount
        elif ratio <= 1.5:
            # At or slightly above requirement — best zone
            return 1.0
        elif ratio <= 2.0:
            # Moderately over-experienced
            return 0.98
        else:
            # Significantly over-experienced
            return 0.95

    @staticmethod
    def compute_education_score(
        candidate_edu_level: str,
        required_edu_level: str,
    ) -> float:
        """
        Score the candidate's education relative to the job requirement.

        Scoring:
          - Meets or exceeds requirement → 1.0 (with slight decay for over-qualification)
          - One level below → 0.75
          - Two levels below → 0.50
          - Three or more levels below → 0.25

        Args:
            candidate_edu_level: Candidate's education level string.
            required_edu_level: Required education level string.

        Returns:
            Float in [0.0, 1.0].
        """
        candidate_key = candidate_edu_level.lower().strip()
        required_key = required_edu_level.lower().strip()

        # Normalise common aliases
        alias_map = {
            "bachelors": "bachelor's",
            "bachelor": "bachelor's",
            "masters": "master's",
            "master": "master's",
            "doctorate": "phd",
            "doctoral": "phd",
            "hs": "high school",
        }
        candidate_key = alias_map.get(candidate_key, candidate_key)
        required_key = alias_map.get(required_key, required_key)

        c_val = EDUCATION_SCALE.get(candidate_key, 0)
        r_val = EDUCATION_SCALE.get(required_key, 0)

        if r_val == 0:
            return 1.0  # No requirement

        diff = c_val - r_val

        if diff >= 0:
            # Meets or exceeds
            return 1.0
        elif diff == -1:
            return 0.75
        elif diff == -2:
            return 0.50
        else:
            return 0.25

    def compute_composite_nlp_score(
        self,
        candidate_features: Dict[str, Any],
        jd_features: Dict[str, Any],
    ) -> Dict[str, float]:
        """
        Compute a weighted composite NLP score for one candidate vs one JD.

        Weights:
            semantic_similarity : 0.35
            skill_overlap       : 0.35
            experience_score    : 0.15
            education_score     : 0.15

        Args:
            candidate_features: Output dict from ResumeParser.parse().
            jd_features: Output dict from ResumeParser.parse() on the JD.

        Returns:
            Dict containing:
                - semantic_similarity (float 0-1)
                - skill_overlap       (float 0-1)
                - experience_score    (float 0-1)
                - education_score     (float 0-1)
                - composite_score     (float 0-1)
        """
        # --- Semantic similarity ---
        cand_text = candidate_features.get("raw_text", "")
        jd_text = jd_features.get("raw_text", "")
        semantic_sim = self.compute_semantic_similarity(cand_text, jd_text)

        # --- Skill overlap ---
        cand_skills = candidate_features.get("skills", [])
        jd_skills = jd_features.get("skills", [])
        skill_overlap = self.compute_skill_overlap_score(cand_skills, jd_skills)

        # --- Experience ---
        cand_years = float(candidate_features.get("experience_years", 0))
        jd_years = float(jd_features.get("experience_years", 0))
        exp_score = self.compute_experience_score(cand_years, jd_years)

        # --- Education ---
        cand_edu = candidate_features.get("education_level", "Unknown")
        jd_edu = jd_features.get("education_level", "Unknown")
        edu_score = self.compute_education_score(cand_edu, jd_edu)

        # --- Composite ---
        composite = (
            WEIGHTS["semantic_similarity"] * semantic_sim
            + WEIGHTS["skill_overlap"] * skill_overlap
            + WEIGHTS["experience_score"] * exp_score
            + WEIGHTS["education_score"] * edu_score
        )
        composite = round(min(1.0, max(0.0, composite)), 4)

        return {
            "semantic_similarity": round(semantic_sim, 4),
            "skill_overlap": round(skill_overlap, 4),
            "experience_score": round(exp_score, 4),
            "education_score": round(edu_score, 4),
            "composite_score": composite,
        }
