# Test Report

Dataset under test: `data/college_faq.csv`

## Automated offline checks

Run `pytest -q`. The tests use fake components and verify data cleaning,
retrieved-context handoff, and exact fallback behavior without a model download
or Groq API call. These are unit checks, not measurements of live LLM output.

## Retrieval spot check

Using `all-MiniLM-L6-v2` with FAISS and a `0.34` cosine-similarity cutoff, the
12 questions below were checked for whether an expected source row appeared in
the top three results (or whether an unrelated weather question was rejected).
All 12 retrieval decisions passed. This checks retrieval only; it does not
replace checking generated answers for factual grounding.

## Live question set

Run these questions in the Streamlit app after configuring `GROQ_API_KEY`.
For submission, replace each **Actual answer** with the exact observed response
and mark **Grounded?** after checking the displayed source rows. No live Groq
answers are claimed in this starter report because no API key is included.

| # | User question | Expected answer | Actual answer | Grounded? |
|---|---|---|---|---|
| 1 | What undergraduate programs are offered? | B.Tech in Computer Science, Electrical Engineering, and Mechanical Engineering. | Not run (requires Groq API key). | Pending |
| 2 | Which programs can students study? | The three B.Tech programs, MBA, and MCA. | Not run (requires Groq API key). | Pending |
| 3 | What is the admission process? | Submit the online application and academic records; eligible B.Tech applicants are shortlisted by entrance score. | Not run (requires Groq API key). | Pending |
| 4 | What do I need to qualify for B.Tech Computer Science? | 10+2 with Physics and Mathematics and the published minimum marks requirement. | Not run (requires Groq API key). | Pending |
| 5 | Does the college have student housing? | Yes, separate on-campus hostels are available, subject to room availability. | Not run (requires Groq API key). | Pending |
| 6 | What is included in the residence halls? | Furnished rooms, Wi-Fi, common study room, laundry, and 24-hour security. | Not run (requires Groq API key). | Pending |
| 7 | How does the school help students get jobs? | Career counseling, resume workshops, interview preparation, and campus recruitment events. | Not run (requires Groq API key). | Pending |
| 8 | What facilities are on campus? | Library, computer and science labs, sports grounds, cafeteria, and health center. | Not run (requires Groq API key). | Pending |
| 9 | Does it provide scholarships for international students? | The FAQ does not specify whether international-student scholarships are available. | Not run (requires Groq API key). | Pending |
| 10 | What is the weather today? | I could not find this information in the provided dataset. | Not run (requires Groq API key). | Pending |
| 11 | What is the college's last-year placement rate? | The FAQ says it does not publish a placement rate. | Not run (requires Groq API key). | Pending |
| 12 | How can I request a transcript? | Through the registrar's online request form. | Not run (requires Groq API key). | Pending |

The threshold may need calibration against your environment's embedding model
and question set. Do not mark an answer grounded solely because it sounds
plausible; confirm that its claims are supported by the retrieved FAQ rows.
