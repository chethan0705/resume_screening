# Resume Screening & Ranking System

An AI-powered pipeline that automatically screens resumes against a job description, scores candidates across multiple dimensions, and ranks them using a Gradient Boosting ML model — all in a single CLI command.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    RESUME SCREENING SYSTEM                      │
│                                                                 │
│  Input: Resume files (.txt/.pdf/.docx) + Job Description       │
│            │                       │                           │
│            ▼                       ▼                           │
│  ┌─────────────────┐   ┌─────────────────────┐                 │
│  │  ResumeParser   │   │   ResumeParser (JD) │                 │
│  │  (src/parser.py)│   │   (src/parser.py)   │                 │
│  │                 │   │                     │                 │
│  │ • spaCy NER     │   │ • Skill extraction  │                 │
│  │ • Skill vocab   │   │ • Experience req.   │                 │
│  │ • Contact regex │   │ • Education req.    │                 │
│  └────────┬────────┘   └──────────┬──────────┘                 │
│           │  candidate_features   │  jd_features               │
│           └──────────┬────────────┘                            │
│                      ▼                                          │
│          ┌───────────────────────┐                             │
│          │      NLPScorer        │                             │
│          │  (src/nlp_scorer.py)  │                             │
│          │                       │                             │
│          │ • Semantic similarity │  (SentenceTransformers)     │
│          │ • Skill overlap       │  (Jaccard + critical bonus) │
│          │ • Experience score    │  (ratio-based)              │
│          │ • Education score     │  (level scale)              │
│          │ • Composite score     │  (weighted 0-1)             │
│          └───────────┬───────────┘                             │
│                      │  scores dict                            │
│                      ▼                                          │
│          ┌───────────────────────┐                             │
│          │    CandidateRanker    │                             │
│          │  (src/ml_ranker.py)   │                             │
│          │                       │                             │
│          │ • GradientBoosting    │  (sklearn)                  │
│          │ • StandardScaler      │                             │
│          │ • 0–100 final score   │                             │
│          └───────────┬───────────┘                             │
│                      │  ranked list                            │
│                      ▼                                          │
│          ┌───────────────────────┐                             │
│          │  ScreeningPipeline   │                              │
│          │  (src/pipeline.py)   │                              │
│          │                      │                              │
│          │ • Orchestration      │                              │
│          │ • Report generation  │                              │
│          └───────────┬──────────┘                              │
│                      │                                         │
│                      ▼                                         │
│         Output: Ranked Report + Scores                         │
└─────────────────────────────────────────────────────────────────┘
```

---

## Features

- **Multi-format resume ingestion** — `.txt`, `.pdf` (PyPDF2 + pdfminer fallback), `.docx`
- **80+ skill vocabulary** covering languages, frameworks, cloud, ML, databases, soft skills
- **spaCy NER** for candidate name, employer, and organization extraction
- **Semantic similarity** via `sentence-transformers` (all-MiniLM-L6-v2) — understands meaning, not just keywords
- **Multi-dimensional scoring** — semantic, skill overlap, experience, education
- **Gradient Boosting ML ranker** trained on synthetic data (no labelled data needed to start)
- **Critical-skill bonus** — prioritises high-importance skills (Python, AWS, TensorFlow, etc.)
- **CLI entry point** with verbose mode and file output
- **Interactive Jupyter notebook** with visualizations
- **Extensible** — swap in any SentenceTransformer model, retrain on real labelled data

---

## Project Structure

```
resume-screening-system/
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
├── main.py                          # CLI entry point
├── data/
│   ├── sample_resumes/
│   │   ├── candidate_1.txt          # Senior Software Engineer (8 yrs)
│   │   ├── candidate_2.txt          # Data Scientist (5 yrs)
│   │   ├── candidate_3.txt          # Junior Developer (1 yr)
│   │   ├── candidate_4.txt          # DevOps/Cloud Engineer (6 yrs)
│   │   └── candidate_5.txt          # Full-Stack Developer (4 yrs)
│   └── sample_job_descriptions/
│       ├── jd_software_engineer.txt # Senior SWE role
│       └── jd_data_scientist.txt    # Data Scientist role
├── src/
│   ├── __init__.py
│   ├── utils.py                     # Text cleaning, extraction helpers
│   ├── parser.py                    # Resume/JD parsing + NER
│   ├── nlp_scorer.py                # Multi-dimensional NLP scoring
│   ├── ml_ranker.py                 # GBR ranking model
│   └── pipeline.py                  # End-to-end orchestration
├── models/
│   └── .gitkeep                     # Saved models go here
└── notebooks/
    └── demo.ipynb                   # Interactive demo
```

---

## Installation

### Prerequisites

- Python 3.9 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/example/resume-screening-system.git
cd resume-screening-system

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Download the spaCy English model
python -m spacy download en_core_web_sm

# 5. (Optional) Verify installation
python -c "from src.pipeline import ScreeningPipeline; print('All imports OK')"
```

> **Note on torch/transformers:** The `sentence-transformers` library downloads the `all-MiniLM-L6-v2` model (~80MB) on first use. Ensure you have internet access for the first run. Subsequent runs use the cached model.

---

## Usage

### CLI — Basic

```bash
# Screen all 5 sample resumes against the Software Engineer JD
python main.py \
    --job-description data/sample_job_descriptions/jd_software_engineer.txt \
    --resumes data/sample_resumes/candidate_1.txt \
              data/sample_resumes/candidate_2.txt \
              data/sample_resumes/candidate_3.txt \
              data/sample_resumes/candidate_4.txt \
              data/sample_resumes/candidate_5.txt
```

### CLI — Full Options

```bash
python main.py \
    -j data/sample_job_descriptions/jd_data_scientist.txt \
    -r data/sample_resumes/candidate_1.txt \
       data/sample_resumes/candidate_2.txt \
       data/sample_resumes/candidate_3.txt \
       data/sample_resumes/candidate_4.txt \
       data/sample_resumes/candidate_5.txt \
    --output reports/data_scientist_results.txt \
    --verbose \
    --log-level INFO
```

### CLI — Help

```bash
python main.py --help
```

### Python API

```python
from src.pipeline import ScreeningPipeline

pipeline = ScreeningPipeline()

results = pipeline.screen_candidates(
    resume_paths_or_texts=[
        "data/sample_resumes/candidate_1.txt",
        "data/sample_resumes/candidate_2.txt",
    ],
    jd_text_or_filepath="data/sample_job_descriptions/jd_software_engineer.txt",
)

report = pipeline.generate_report(
    ranked_results=results["ranked_results"],
    jd_features=results["jd_features"],
)
print(report)

# Access individual scores
for candidate in results["ranked_results"]:
    print(f"#{candidate['rank']} {candidate['name']}: {candidate['final_score']:.1f}/100")
    print("  Sub-scores:", candidate["sub_scores"])
```

### Jupyter Notebook

```bash
jupyter notebook notebooks/demo.ipynb
```

---

## Module Descriptions

| Module | Purpose |
|---|---|
| `src/utils.py` | Text normalization, regex extractors for experience/education, multi-format file loader |
| `src/parser.py` | `ResumeParser` — uses spaCy NER + skills vocabulary to extract structured features from any resume or JD |
| `src/nlp_scorer.py` | `NLPScorer` — computes four scoring dimensions and combines them into a composite 0-1 score |
| `src/ml_ranker.py` | `CandidateRanker` — GradientBoostingRegressor that maps score vectors to a final 0-100 ranking score |
| `src/pipeline.py` | `ScreeningPipeline` — orchestrates all components end-to-end and generates the human-readable report |
| `main.py` | Argparse CLI with `--job-description`, `--resumes`, `--output`, `--verbose` flags |

---

## How Scoring Works

### Scoring Dimensions

```
┌─────────────────────────────────────────────────────────────────┐
│  COMPOSITE NLP SCORE  =  Weighted Sum of 4 Dimensions          │
│                                                                 │
│  Semantic Similarity   ×  0.35  (35%)                          │
│  Skill Overlap         ×  0.35  (35%)                          │
│  Experience Score      ×  0.15  (15%)                          │
│  Education Score       ×  0.15  (15%)                          │
│                                                                 │
│  → CandidateRanker (GBR) → Final Score 0–100                   │
└─────────────────────────────────────────────────────────────────┘
```

#### 1. Semantic Similarity (35%)
Uses `sentence-transformers` (`all-MiniLM-L6-v2`) to encode both the full resume text and the full JD text into dense embedding vectors, then computes cosine similarity. This captures *meaning* — a resume mentioning "built distributed systems" will still match a JD asking for "microservices architecture" even without exact keyword overlap.

#### 2. Skill Overlap (35%)
A modified Jaccard similarity with a critical-skill bonus:
```
score = 0.7 × (|intersection| / |union|) + 0.3 × (matched_critical / required_critical)
```
Critical skills (Python, AWS, Docker, TensorFlow, SQL, etc.) are weighted more heavily to ensure the most important job requirements are reflected in the score.

#### 3. Experience Score (15%)
Ratio-based scoring with bands:
- At or slightly above requirement (≤ 1.5×): **1.0**
- 1.5–2× above: **0.98**
- >2× above (potentially overqualified): **0.95**
- Below requirement: `candidate_years / required_years × 0.9` (linear penalty)

#### 4. Education Score (15%)
Levels mapped to a numeric scale (HS=1, Associate=2, Bachelor's=3, Master's=4, PhD=5). Score based on the difference:
- Meets or exceeds: **1.0**
- One level below: **0.75**
- Two levels below: **0.50**
- Three+ levels below: **0.25**

### ML Ranker
The `GradientBoostingRegressor` takes the 5-feature vector `[semantic_sim, skill_overlap, experience_score, education_score, composite_score]` and outputs a refined final score in [0, 100]. Without real labelled data, it's bootstrapped on 500 synthetic samples whose labels are generated from the same weighted formula + small Gaussian noise. This lets the GBR learn non-linear interactions (e.g., a candidate who is exceptional on skills but barely meets experience may still rank highly).

---

## Model Choices and Tradeoffs

### Why SentenceTransformers over TF-IDF?

| | TF-IDF | SentenceTransformers |
|---|---|---|
| Representation | Sparse bag-of-words | Dense contextual embeddings |
| Semantic understanding | No — keyword frequency only | Yes — captures meaning & synonyms |
| "microservices" ≈ "distributed systems" | ✗ | ✓ |
| Speed | Very fast | Moderate (~0.1s per doc) |
| Memory | ~MB | ~80MB (model size) |
| **Verdict** | Good for exact keyword match | **Better for resume screening** |

TF-IDF is kept as a fallback when `sentence-transformers` is not installed.

### Why GradientBoosting over Logistic Regression / Random Forest?

- **vs Logistic Regression:** GBR captures non-linear interactions between features (e.g., the interaction between high skill overlap and borderline experience is handled better by trees).
- **vs Random Forest:** GBR typically achieves lower bias with comparable variance on small-to-medium tabular datasets. The sequential boosting process focuses learning on hard examples.
- **Tradeoff:** GBR is slower to train than LR but inference is fast (microseconds per candidate). On 5 features, training 200 trees takes <1 second.

### spaCy NER Tradeoffs

- `en_core_web_sm` (small, ~12MB) is used for balance between speed and accuracy.
- Pro: Fast, no GPU needed, good PERSON/ORG extraction.
- Con: Doesn't have a native JOB_TITLE entity. Job title extraction uses the organizational context heuristic.
- Alternative: `en_core_web_lg` (~560MB) gives better NER accuracy for ambiguous names.

### Cold-Start Problem with Synthetic Training Data

Real recruiter-labelled data (ground-truth candidate quality scores) is rarely available. The system solves the cold-start problem by generating 500 synthetic training samples where the label is:

```python
label = 0.35*semantic + 0.35*skill + 0.15*exp + 0.15*edu + N(0, 0.03)
```

This gives the GBR a meaningful signal to learn from. As real hiring decisions accumulate, the model can be retrained with `ranker.fit(real_features, real_labels)` for progressively better accuracy.

---

## Sample Output

```
======================================================================
        RESUME SCREENING & RANKING REPORT
======================================================================
  Job Requirements:
    Required Skills     : agile, aws, ci/cd, docker, git, kubernetes…
    Required Experience : 5+ years
    Required Education  : Bachelor's
  Total Candidates Screened: 5
======================================================================

  Rank #1  |  James Anderson
  ────────────────────────────────────────────────────────────────
  Source File    : candidate_1.txt
  Final Score    : 87.4 / 100
  Skill Match    : 85%  (11/13 required skills)
  Experience     : 8 years  (required: 5+)
  Education      : Bachelor's

  Sub-Scores:
    Semantic Similarity : 82.3%
    Skill Overlap       : 88.1%
    Experience Score    : 95.0%
    Education Score     : 100.0%
    Composite NLP Score : 87.1%

  Top Matched Skills : agile, aws, ci/cd, docker, git, kubernetes, microservices, postgresql
  Missing Skills     : gcp, java
======================================================================

  Rank #2  |  Marcus Johnson
  ────────────────────────────────────────────────────────────────
  Source File    : candidate_4.txt
  Final Score    : 79.2 / 100
  Skill Match    : 77%  (10/13 required skills)
  Experience     : 6 years  (required: 5+)
  Education      : Bachelor's
  ...
======================================================================
```

---

## Future Improvements

1. **Active Learning Loop** — Allow recruiters to label screened candidates; retrain the GBR model automatically as more data accumulates, progressively reducing reliance on synthetic data.

2. **Finer-Grained NER** — Integrate a domain-specific NER model (e.g., fine-tuned on resumes) to extract job titles, technologies, and tenure directly from work history sections.

3. **LLM-Based Summarization** — Use an LLM (GPT-4, Llama-3) to generate a 2-3 sentence candidate summary explaining *why* they ranked where they did in plain language.

4. **Resume Section Segmentation** — Parse resumes into sections (Education, Work Experience, Skills, Projects) for more targeted feature extraction, rather than treating the full text uniformly.

5. **Bias Auditing** — Add fairness metrics to detect and flag potential demographic bias in the ranking (e.g., name-based or institution-based disparities).

6. **Async Batch Processing** — Support large batches (100+ resumes) via async I/O and multi-process NLP inference for production-scale throughput.

7. **Web UI** — A lightweight FastAPI + React frontend for drag-and-drop resume uploads, JD entry, and visual ranking dashboard.

8. **ATS Integration** — REST API wrapper to integrate with Greenhouse, Lever, or Workday as a screening plugin.

9. **Multi-Language Support** — Extend spaCy and SentenceTransformer model selection to support non-English resumes.

10. **Explainability Dashboard** — SHAP values for each candidate to show exactly which features drove their score up or down.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

## Contributing

Pull requests welcome. Please ensure all new code includes type hints, docstrings, and passes `flake8` and `mypy` checks.
