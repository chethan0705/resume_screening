"""
parser.py — Resume and job description parsing with NLP-based feature extraction.

Uses spaCy for named entity recognition and custom regex/vocabulary for skill
detection, contact info extraction, and structured feature output.
"""

import re
import os
import logging
from typing import Any, Dict, List, Optional

from .utils import (
    clean_text,
    extract_years_experience,
    extract_education_level,
    load_text_from_file,
    normalize_skills,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Comprehensive skills vocabulary (~80+ skills)
# ---------------------------------------------------------------------------
SKILLS_VOCABULARY: List[str] = [
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "ruby", "php", "swift", "kotlin", "scala", "r", "matlab", "bash",
    # Databases
    "sql", "nosql", "mongodb", "postgresql", "mysql", "redis", "cassandra",
    "dynamodb", "sqlite", "oracle", "elasticsearch",
    # Cloud
    "aws", "gcp", "azure", "cloud", "ec2", "s3", "lambda", "eks", "gke",
    # Containers & Orchestration
    "docker", "kubernetes", "helm", "istio", "containerd",
    # CI/CD & DevOps
    "ci/cd", "jenkins", "github actions", "gitlab ci", "argocd", "circleci",
    "devops", "terraform", "ansible", "cloudformation", "pulumi",
    # Frontend
    "react", "angular", "vue", "next.js", "html", "css", "tailwind",
    # Backend Frameworks
    "node.js", "fastapi", "django", "flask", "spring", "express",
    # APIs & Architecture
    "rest api", "graphql", "microservices", "grpc", "websockets",
    # ML / AI
    "machine learning", "deep learning", "nlp", "computer vision",
    "tensorflow", "pytorch", "scikit-learn", "keras", "xgboost", "lightgbm",
    # Data
    "pandas", "numpy", "data analysis", "data visualization", "tableau",
    "power bi", "excel", "spark", "hadoop", "kafka", "airflow", "dbt",
    "pyspark", "matplotlib", "seaborn",
    # Tools
    "git", "linux", "networking", "security", "testing", "tdd",
    # Soft skills
    "communication", "leadership", "teamwork", "problem-solving", "agile",
    "scrum", "mentoring", "collaboration",
    # Misc
    "monitoring", "prometheus", "grafana", "elk", "datadog",
]

# Sort by length descending so multi-word skills match before sub-tokens
SKILLS_VOCABULARY_SORTED = sorted(SKILLS_VOCABULARY, key=len, reverse=True)

# Education keywords for additional context
EDUCATION_KEYWORDS = [
    "computer science", "software engineering", "data science", "information technology",
    "electrical engineering", "mathematics", "statistics", "physics", "information systems",
    "artificial intelligence", "machine learning", "cybersecurity", "network engineering",
]


class ResumeParser:
    """
    Parses resumes (or job descriptions) and extracts structured features.

    Features extracted:
        - raw_text
        - skills (list)
        - experience_years (float)
        - education_level (str)
        - education_keywords (list)
        - job_titles (list)
        - organizations (list)
        - email (str)
        - phone (str)
        - name_candidate (str)
    """

    def __init__(self) -> None:
        """Load spaCy model and NLTK stopwords."""
        self.nlp = self._load_spacy_model()
        self.stop_words = self._load_stopwords()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_spacy_model():
        """Load the spaCy 'en_core_web_sm' model with graceful fallback."""
        try:
            import spacy  # type: ignore
            return spacy.load("en_core_web_sm")
        except OSError:
            logger.warning(
                "spaCy model 'en_core_web_sm' not found. "
                "Run: python -m spacy download en_core_web_sm"
            )
            try:
                import spacy  # type: ignore
                return spacy.blank("en")
            except Exception as exc:
                logger.error("Could not load any spaCy model: %s", exc)
                return None

    @staticmethod
    def _load_stopwords() -> set:
        """Load NLTK English stopwords with fallback to a minimal built-in set."""
        try:
            import nltk  # type: ignore
            try:
                from nltk.corpus import stopwords
                return set(stopwords.words("english"))
            except LookupError:
                nltk.download("stopwords", quiet=True)
                from nltk.corpus import stopwords
                return set(stopwords.words("english"))
        except Exception as exc:
            logger.warning("NLTK stopwords unavailable (%s). Using minimal set.", exc)
            return {
                "i", "me", "my", "we", "our", "you", "he", "she", "it", "they",
                "this", "that", "a", "an", "the", "and", "but", "or", "in",
                "on", "at", "to", "for", "of", "with", "by", "from", "is",
                "are", "was", "were", "be", "been", "have", "has", "had",
            }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, text_or_filepath: str) -> Dict[str, Any]:
        """
        Parse a resume or job description and return structured features.

        Args:
            text_or_filepath: Either the raw text content or a file path
                              to a .txt, .pdf, or .docx file.

        Returns:
            Dict with keys: raw_text, skills, experience_years,
            education_level, education_keywords, job_titles,
            organizations, email, phone, name_candidate.
        """
        # Load text
        raw_text = self._resolve_text(text_or_filepath)

        # Run spaCy pipeline
        doc = self.nlp(raw_text) if self.nlp is not None else None

        # Extract features
        skills = self.extract_skills(raw_text)
        experience_years = extract_years_experience(raw_text)
        education_level = extract_education_level(raw_text)
        education_keywords = self._extract_education_keywords(raw_text)
        email, phone = self.extract_contact_info(raw_text)

        job_titles: List[str] = []
        organizations: List[str] = []
        name_candidate: str = ""

        if doc is not None:
            entities = self.extract_entities(doc)
            job_titles = entities.get("job_titles", [])
            organizations = entities.get("organizations", [])
            name_candidate = entities.get("person", "")

        return {
            "raw_text": raw_text,
            "skills": skills,
            "experience_years": experience_years,
            "education_level": education_level,
            "education_keywords": education_keywords,
            "job_titles": job_titles,
            "organizations": organizations,
            "email": email,
            "phone": phone,
            "name_candidate": name_candidate,
        }

    def extract_skills(self, text: str) -> List[str]:
        """
        Detect skills from text using the predefined vocabulary.

        Uses a normalized text scan so multi-word skills (e.g. "machine learning",
        "rest api") are matched correctly before shorter sub-terms.

        Args:
            text: Raw or cleaned resume/JD text.

        Returns:
            Deduplicated list of matched skill strings.
        """
        text_lower = clean_text(text)
        found: List[str] = []

        for skill in SKILLS_VOCABULARY_SORTED:
            # Build a word-boundary-aware pattern
            # Escape special regex chars in skill name
            escaped = re.escape(skill)
            pattern = r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])"
            if re.search(pattern, text_lower):
                found.append(skill)

        return normalize_skills(found)

    def extract_entities(self, doc) -> Dict[str, Any]:
        """
        Extract named entities from a spaCy Doc object.

        Returns:
            Dict with 'person' (str), 'organizations' (list), 'job_titles' (list).
        """
        persons: List[str] = []
        organizations: List[str] = []
        # spaCy doesn't have a JOB_TITLE entity by default in sm model;
        # we collect PERSON entities as candidate names and ORG as organizations.

        for ent in doc.ents:
            if ent.label_ == "PERSON":
                persons.append(ent.text.strip())
            elif ent.label_ == "ORG":
                organizations.append(ent.text.strip())

        # The first PERSON entity is typically the candidate's name in a resume
        name = persons[0] if persons else self._extract_name_heuristic(doc.text)

        # Deduplicate organizations
        seen = set()
        unique_orgs = []
        for org in organizations:
            if org.lower() not in seen:
                seen.add(org.lower())
                unique_orgs.append(org)

        return {
            "person": name,
            "organizations": unique_orgs[:10],  # cap at 10
            "job_titles": [],  # Extended NER models would populate this
        }

    def extract_contact_info(self, text: str) -> tuple:
        """
        Extract email address and phone number from text using regex.

        Args:
            text: Raw text.

        Returns:
            Tuple of (email: str, phone: str). Empty string if not found.
        """
        email = self._extract_email(text)
        phone = self._extract_phone(text)
        return email, phone

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_text(text_or_filepath: str) -> str:
        """Return raw text — loading from file if a valid path is given."""
        if os.path.isfile(text_or_filepath):
            try:
                return load_text_from_file(text_or_filepath)
            except Exception as exc:
                logger.error("Failed to load file %s: %s", text_or_filepath, exc)
                return ""
        return text_or_filepath

    @staticmethod
    def _extract_email(text: str) -> str:
        """Extract the first email address found in text."""
        pattern = r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"
        match = re.search(pattern, text)
        return match.group(0) if match else ""

    @staticmethod
    def _extract_phone(text: str) -> str:
        """Extract the first phone number found in text."""
        pattern = (
            r"(?:\+?1[\s\-.]?)?"            # optional country code
            r"(?:\(?\d{3}\)?[\s\-.]?)"       # area code
            r"\d{3}[\s\-.]?\d{4}"            # local number
        )
        match = re.search(pattern, text)
        return match.group(0).strip() if match else ""

    @staticmethod
    def _extract_name_heuristic(text: str) -> str:
        """
        Best-effort name extraction: take the first non-empty line that looks
        like a proper name (2–4 capitalized words, no special chars).
        """
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            words = line.split()
            if 2 <= len(words) <= 4 and all(
                re.match(r"^[A-Z][a-zA-Z\-']+$", w) for w in words
            ):
                return line
        return ""

    @staticmethod
    def _extract_education_keywords(text: str) -> List[str]:
        """Return any education-domain keywords found in text."""
        text_lower = text.lower()
        return [kw for kw in EDUCATION_KEYWORDS if kw in text_lower]
