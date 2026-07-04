"""
main.py — CLI entry point for the Resume Screening and Ranking System.

Usage examples:
    # Screen resumes against a software engineer JD
    python main.py \\
        --job-description data/sample_job_descriptions/jd_software_engineer.txt \\
        --resumes data/sample_resumes/candidate_1.txt data/sample_resumes/candidate_2.txt

    # Screen all 5 sample resumes and save the report
    python main.py \\
        --job-description data/sample_job_descriptions/jd_software_engineer.txt \\
        --resumes data/sample_resumes/candidate_1.txt \\
                  data/sample_resumes/candidate_2.txt \\
                  data/sample_resumes/candidate_3.txt \\
                  data/sample_resumes/candidate_4.txt \\
                  data/sample_resumes/candidate_5.txt \\
        --output report.txt \\
        --verbose
"""

import argparse
import logging
import os
import sys
import time
from typing import List, Optional

# Ensure the src package is importable when running from the project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import ScreeningPipeline


def build_parser() -> argparse.ArgumentParser:
    """Construct and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="resume-screen",
        description="Resume Screening & Ranking System — rank candidates against a job description.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python main.py -j data/sample_job_descriptions/jd_software_engineer.txt \\
                 -r data/sample_resumes/candidate_1.txt data/sample_resumes/candidate_2.txt

  # Full run with output file and verbose mode
  python main.py -j data/sample_job_descriptions/jd_data_scientist.txt \\
                 -r data/sample_resumes/*.txt \\
                 -o report.txt --verbose
        """,
    )

    parser.add_argument(
        "-j", "--job-description",
        required=True,
        metavar="JD_PATH",
        help="Path to a job description file (.txt, .pdf, .docx) or raw JD text.",
    )
    parser.add_argument(
        "-r", "--resumes",
        required=True,
        nargs="+",
        metavar="RESUME_PATH",
        help="One or more resume file paths (.txt, .pdf, .docx).",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        metavar="OUTPUT_PATH",
        help="Optional path to save the screening report (e.g. report.txt).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed sub-scores for each candidate.",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set the logging verbosity (default: WARNING).",
    )
    return parser


def validate_inputs(jd_path: str, resume_paths: List[str]) -> None:
    """
    Validate that input files exist.  Raises SystemExit with a clear message
    if any path is invalid.
    """
    # JD validation: accept raw text (long strings) or existing files
    if not os.path.isfile(jd_path) and len(jd_path) < 50:
        print(f"[ERROR] Job description file not found: {jd_path}", file=sys.stderr)
        sys.exit(1)

    missing = [p for p in resume_paths if not os.path.isfile(p)]
    if missing:
        for p in missing:
            print(f"[ERROR] Resume file not found: {p}", file=sys.stderr)
        sys.exit(1)


def configure_logging(level: str) -> None:
    """Set up root logger with the given level."""
    logging.basicConfig(
        level=getattr(logging, level, logging.WARNING),
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )


def print_verbose_scores(ranked_results: list) -> None:
    """Print detailed per-candidate sub-scores to stdout."""
    print("\n" + "─" * 70)
    print("  DETAILED SUB-SCORES")
    print("─" * 70)
    headers = ["Rank", "Name", "Final", "Semantic", "Skill", "Exp.", "Edu."]
    print(f"  {'Rank':<5} {'Name':<25} {'Final':>6} {'Semantic':>9} {'Skill':>7} {'Exp.':>6} {'Edu.':>6}")
    print("  " + "─" * 65)
    for r in ranked_results:
        sub = r.get("sub_scores", {})
        print(
            f"  #{r['rank']:<4} {r['name']:<25} "
            f"{r['final_score']:>5.1f}  "
            f"{sub.get('semantic_similarity',0)*100:>7.1f}%  "
            f"{sub.get('skill_overlap',0)*100:>5.1f}%  "
            f"{sub.get('experience_score',0)*100:>4.1f}%  "
            f"{sub.get('education_score',0)*100:>4.1f}%"
        )
    print()


def main() -> None:
    """Main entry point — parse args, run pipeline, output report."""
    arg_parser = build_parser()
    args = arg_parser.parse_args()

    configure_logging(args.log_level)
    logger = logging.getLogger(__name__)

    # ------------------------------------------------------------------ #
    # Validate inputs
    # ------------------------------------------------------------------ #
    validate_inputs(args.job_description, args.resumes)

    print("\n" + "=" * 70)
    print("  RESUME SCREENING & RANKING SYSTEM")
    print("=" * 70)
    print(f"  Job Description : {args.job_description}")
    print(f"  Resumes         : {len(args.resumes)} file(s)")
    print("=" * 70 + "\n")

    # ------------------------------------------------------------------ #
    # Run pipeline
    # ------------------------------------------------------------------ #
    t_start = time.time()

    print("  [1/3] Initialising pipeline (loading NLP models)…")
    pipeline = ScreeningPipeline()

    print(f"  [2/3] Screening {len(args.resumes)} candidate(s)…")
    results = pipeline.screen_candidates(
        resume_paths_or_texts=args.resumes,
        jd_text_or_filepath=args.job_description,
    )

    print("  [3/3] Generating report…\n")
    report = pipeline.generate_report(
        ranked_results=results["ranked_results"],
        jd_features=results["jd_features"],
    )

    elapsed = time.time() - t_start

    # ------------------------------------------------------------------ #
    # Output
    # ------------------------------------------------------------------ #
    print(report)

    if args.verbose:
        print_verbose_scores(results["ranked_results"])

    # Summary line
    print(f"\n  Completed in {elapsed:.1f}s  |  {results['total_candidates']} candidates screened.")

    # Save report
    if args.output:
        try:
            out_dir = os.path.dirname(os.path.abspath(args.output))
            os.makedirs(out_dir, exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(report)
                if args.verbose:
                    # Append verbose table to file as well
                    f.write("\n\nDETAILED SUB-SCORES\n")
                    f.write("─" * 70 + "\n")
                    for r in results["ranked_results"]:
                        sub = r.get("sub_scores", {})
                        f.write(
                            f"  #{r['rank']} {r['name']} | Final: {r['final_score']:.1f} | "
                            f"Semantic: {sub.get('semantic_similarity',0)*100:.1f}% | "
                            f"Skill: {sub.get('skill_overlap',0)*100:.1f}% | "
                            f"Exp: {sub.get('experience_score',0)*100:.1f}% | "
                            f"Edu: {sub.get('education_score',0)*100:.1f}%\n"
                        )
            print(f"\n  Report saved to: {args.output}")
        except Exception as exc:
            print(f"\n  [WARNING] Could not save report: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
