# Use of AI tools in this project

The course requires documenting the prompts given to AI tools. This project was done with
**Claude (Anthropic)** as a coding and writing assistant. This file lists what it was asked,
what it produced, and what was checked by hand.

## How the assistant was used

| Area | What the assistant did | What I checked / decided |
|---|---|---|
| Literature review (stage 1) | Searched and summarised papers on voice anti-spoofing (ASVspoof, CodecFake, SSL front-ends) and drafted the review in Hebrew | Read the summaries against the papers; chose the scope |
| Experiment design (stage 2) | Proposed the protocol (speaker-disjoint CV, nested CV, EER with bootstrap CI), hypotheses H1-H4 and the shortcut checks | Approved the plan; asked for the hypotheses to be testable |
| Dataset | Wrote `build_dataset.py`; replaced M-AILABS (unreachable) with LibriSpeech dev-clean | Ran it on my computer; checked counts and listened to clips |
| Code | Wrote `features.py`, `run_experiments.py`, `run_stage4.py`, `augment.py`, `train_final.py`, `predict.py` | Ran every script on my computer; results come from these runs, not from the assistant |
| Results & report | Turned the CSV outputs into tables, charts, the stage-3 report and the presentation | Checked the numbers in the report against `results/*.csv` |

## Main prompts (in the order they were given, translated from Hebrew where needed)

1. "Let's do this project together" + the project description and grading rubric.
2. "Move on to stage 2" (experiment design).
3. "Advance as far as possible: build the dataset (`train.csv`) from the sources listed."
4. "Create a public GitHub repository; change the README to English."
5. "We finished the run in the terminal, what now?" (with the run log; M-AILABS DNS error -> LibriSpeech substitute).
6. "For Monday I need to come to class with baseline results."
7. "I want all of this written in Hebrew in a document called 'Stage 1: review'."
8. "Prepare me for what to present tomorrow ... demo." / "How do I explain the graphs?"
9. "Are we on track? We are in week 9."
10. "Let's work on the write-up and the presentation." / "Put everything in Drive."
11. "Finish the project completely" -> stage 4 (robustness, augmentation, fusion), competition model and prediction script, this file.

## Rules I followed

* No AI-generated numbers: every result in the report is produced by the scripts in this
  repository on the real data, and the CSV files are committed.
* Audio data is not in the repository (course-only licence).
* Where the assistant's first version of a script was wrong (e.g. pandas 3 string arrays,
  processes killed mid-run -> resumable `--cache/--budget`), the fix is in the git history.
