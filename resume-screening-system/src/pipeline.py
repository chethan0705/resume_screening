"""
pipeline.py — End-to-end resume screening pipeline.

Orchestrates ResumeParser → NLPScorer → CandidateRanker to produce a ranked
list of candidates with explanations and a human-readable report.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Union

from .parser import ResumeParser
from .nlp_scorer import NLPScorer
from .ml_ranker import CandidateRanker

logger = logging.getLogger(__name__)


class ScreeningPipeline:
    """
    Full resume screening and ranking pipeline.

    Usage::

        pipeline = ScreeningPipeline()
        results = pipeline.screen_candidates(
            resume_paths_or_texts=["data/sample_resumes/candidate_1.txt", ...],
            jd_text_or_filepath="data/sample_job_descriptions/jd_software_engineer.txt",
        )
        print(pipeline.generate_report(results, jd_features))
    """

    def __init__(self) -> None:
        """Instantiate sub-components and train the ranker on synthetic data."""
        logger.info("Initialising ScreeningPipeline…")
        self.parser = ResumeParser()
        self.scorer = NLPScorer()
        self.ranker = CandidateRanker()
        self._bootstrap_ranker()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _bootstrap_ranker(self) -> None:
        """Train the CandidateRanker on synthetic data (cold-start solution)."""
        logger.info("Bootstrapping CandidateRanker with synthetic training data…")
        try:
            feature_dicts, labels = CandidateRanker.generate_synthetic_training_data(n_samples=500)
            self.ranker.fit(feature_dicts, labels)
        except Exception as exc:
            logger.warning("Could not train ranker: %s. Falling back to composite score.", exc)

    # ------------------------------------------------------------------
    # Job description parsing
    # ------------------------------------------------------------------

    def parse_job_description(self, jd_text_or_filepath: str) -> Dict[str, Any]:
        """
        Parse a job description and extract structured requirements.

        Adds convenience keys on top of the standard parser output:
            - required_skills        (list) — alias of 'skills'
            - required_experience_years (float)
            - required_education_level  (str)

        Args:
            jd_text_or_filepath: Raw JD text or path to a .txt/.pdf/.docx file.

        Returns:
            Augmented feature dict.
        """
        logger.info("Parsing job description…")
        jd_features = self.parser.parse(jd_text_or_filepath)

        # Convenience aliases for clarity in the rest of the pipeline
        jd_features["required_skills"] = jd_features.get("skills", [])
        jd_features["required_experience_years"] = jd_features.get("experience_years", 0.0)
        jd_features["required_education_level"] = jd_features.get("education_level", "Unknown")

        return jd_features

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def screen_candidates(
        self,
        resume_paths_or_texts: List[str],
        jd_text_or_filepath: str,
    ) -> Dict[str, Any]:
        """
        Run the full screening pipeline on a list of resumes against a JD.

        Steps:
            1. Parse the job description.
            2. Parse each resume.
            3. Compute NLP scores for each candidate.
            4. Rank candidates using the ML ranker.

        Args:
            resume_paths_or_texts: List of file paths or raw text strings.
            jd_text_or_filepath: JD file path or raw text.

        Returns:
            Dict with:
                - 'jd_features'      (dict)
                - 'ranked_results'   (list of ranked candidate dicts)
                - 'total_candidates' (int)
        """
        # Step 1: Parse JD
        jd_features = self.parse_job_description(jd_text_or_filepath)
        logger.info(
            "JD parsed — required skills: %s | required exp: %.1f yrs | education: %s",
            jd_features["required_skills"][:5],
            jd_features["required_experience_years"],
            jd_features["required_education_level"],
        )

        # Step 2 & 3: Parse resumes + score
        candidates_for_ranking: List[Dict[str, Any]] = []

        for idx, resume_input in enumerate(resume_paths_or_texts, start=1):
            candidate_name = self._resolve_candidate_name(resume_input, idx)
            logger.info("Processing candidate %d/%d: %s", idx, len(resume_paths_or_texts), candidate_name)

            try:
                resume_features = self.parser.parse(resume_input)
            except Exception as exc:
                logger.error("Failed to parse resume '%s': %s", candidate_name, exc)
                continue

            # Prefer parsed name over filename
            if resume_features.get("name_candidate"):
                candidate_name = resume_features["name_candidate"]

            nlp_scores = self.scorer.compute_composite_nlp_score(resume_features, jd_features)

            candidates_for_ranking.append({
                "name": candidate_name,
                "nlp_scores": nlp_scores,
                "resume_features": resume_features,
                "source": resume_input if isinstance(resume_input, str) else f"input_{idx}",
            })

        # Step 4: Rank
        ranked_results = self.ranker.rank_candidates(candidates_for_ranking)

        return {
            "jd_features": jd_features,
            "ranked_results": ranked_results,
            "total_candidates": len(ranked_results),
        }

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    def generate_report(
        self,
        ranked_results: List[Dict[str, Any]],
        jd_features: Dict[str, Any],
    ) -> str:
        """
        Produce a human-readable text report of the ranked candidates.

        Args:
            ranked_results: Output of CandidateRanker.rank_candidates().
            jd_features: Parsed JD features dict.

        Returns:
            Formatted report string.
        """
        jd_skills = set(s.lower() for s in jd_features.get("required_skills", []))
        jd_exp = jd_features.get("required_experience_years", 0.0)
        jd_edu = jd_features.get("required_education_level", "Unknown")

        lines = [
            "=" * 70,
            "        RESUME SCREENING & RANKING REPORT",
            "=" * 70,
            f"  Job Requirements:",
            f"    Required Skills     : {', '.join(sorted(jd_skills)[:8]) or 'N/A'}{'…' if len(jd_skills) > 8 else ''}",
            f"    Required Experience : {jd_exp:.0f}+ years",
            f"    Required Education  : {jd_edu}",
            f"  Total Candidates Screened: {len(ranked_results)}",
            "=" * 70,
            "",
        ]

        for result in ranked_results:
            rank = result.get("rank", "?")
            name = result.get("name", "Unknown")
            score = result.get("final_score", 0.0)
            sub = result.get("sub_scores", {})
            resume_features = result.get("resume_features", {})
            source = result.get("source", "")

            cand_skills = set(s.lower() for s in resume_features.get("skills", []))
            matched_skills = sorted(cand_skills & jd_skills)
            missing_skills = sorted(jd_skills - cand_skills)
            cand_years = resume_features.get("experience_years", 0.0)
            cand_edu = resume_features.get("education_level", "Unknown")

            skill_match_pct = (
                len(matched_skills) / len(jd_skills) * 100 if jd_skills else 0.0
            )

            lines += [
                f"  Rank #{rank}  |  {name}",
                f"  {'─' * 60}",
                f"  Source File    : {os.path.basename(source) if os.path.isfile(str(source)) else source}",
                f"  Final Score    : {score:.1f} / 100",
                f"  Skill Match    : {skill_match_pct:.0f}%  ({len(matched_skills)}/{len(jd_skills)} required skills)",
                f"  Experience     : {cand_years:.0f} years  (required: {jd_exp:.0f}+)",
                f"  Education      : {cand_edu}",
                "",
                f"  Sub-Scores:",
                f"    Semantic Similarity : {sub.get('semantic_similarity', 0)*100:.1f}%",
                f"    Skill Overlap       : {sub.get('skill_overlap', 0)*100:.1f}%",
                f"    Experience Score    : {sub.get('experience_score', 0)*100:.1f}%",
                f"    Education Score     : {sub.get('education_score', 0)*100:.1f}%",
                f"    Composite NLP Score : {sub.get('composite_score', 0)*100:.1f}%",
                "",
                f"  Top Matched Skills : {', '.join(matched_skills[:8]) or 'None'}",
                f"  Missing Skills     : {', '.join(missing_skills[:8]) or 'None'}",
                "=" * 70,
                "",
            ]

        lines.append("  END OF REPORT")
        lines.append("=" * 70)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_candidate_name(resume_input: str, idx: int) -> str:
        """
        Derive a display name from the resume input (file basename or index).
        """
        if os.path.isfile(str(resume_input)):
            basename = os.path.basename(resume_input)
            return os.path.splitext(basename)[0].replace("_", " ").title()
        return f"Candidate {idx}"
