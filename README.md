# HumanAware: A Human-Centred, Uncertainty-Aware Symptom Checker with Confidence-Gated Guidance

[![Tests](https://github.com/swampfire3/symptom-checker/actions/workflows/tests.yml/badge.svg)](https://github.com/swampfire3/symptom-checker/actions/workflows/tests.yml)

HumanAware is a student project that demonstrates a tree-based classifier behind a Flask interface. Training compares several models and saves a random-forest bundle by default. On top of the ranked labels it adds a confidence-gated, editorial "which specialist" panel that abstains when the model is unsure. **It is not a medical device and must not be used to diagnose, treat, or rule out illness.**

## Quickstart

The fastest way is the run script for your system. On first use it creates `.venv`, installs the pinned packages, and trains the model (a few minutes); after that it starts the app straight away at http://127.0.0.1:5000. Both need Python 3.12 or newer.

| System | Run |
| --- | --- |
| Windows | Double-click `run_windows.bat`, or run `run_windows.bat` in Command Prompt or PowerShell |
| Linux or macOS | `./run_linux.sh` (or `bash run_linux.sh`); set `PYTHON=python3.13` to choose an interpreter |

Press Ctrl+C in the window to stop the app. To do the steps yourself instead:

```bash
git clone https://github.com/swampfire3/symptom-checker.git
cd symptom-checker
make setup     # create .venv and install the pinned dependencies
make train     # write models/symptom_disease_model.joblib
make run       # serve http://127.0.0.1:5000
```

`make test` runs the suite and `make help` lists the targets. The Make targets assume a POSIX shell (Linux, macOS, or WSL); on native Windows, run the equivalent commands in the next two sections. The dataset is included in `data/raw/`; the trained model is generated locally and is not committed.

## Requirements and setup

Use Python 3.12 or newer (CI tests Python 3.12 and 3.14). `requirements.lock`
pins the exact versions that were tested together, and `requirements.txt`
declares the supported ranges. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -r requirements.lock
```

## Dataset format

The four CSVs are included in `data/raw/`; see `data/raw/README.md` for attribution. The trainer expects a wide text format:

- one `Disease` target column;
- symptom columns named `Symptom_1` through `Symptom_17`;
- one symptom name per cell (for example `high_fever` or `skin rash`);
- empty cells used as padding for rows with fewer than 17 symptoms.

Symptom text is normalized to lowercase underscore-separated names, empty padding is ignored, and duplicate disease/symptom rows are removed before evaluation. Source files stay unchanged. The dataset is third-party content used under **CC BY-SA 4.0**; attribution, file hashes, change notes, and ShareAlike obligations are recorded in `DATASET_ATTRIBUTION.md`. `tests/test_dataset_files.py` fails if a tracked file changes without its recorded hash being updated.

## Train and evaluate

```bash
python train_model.py
```

The script runs a duplicate and supporting-file audit, compares four candidates with repeated stratified cross-validation, evaluates the selected model on a held-out subset, and saves:

- `models/symptom_disease_model.joblib` — the model bundle;
- `models/metrics.json` — cross-validation and holdout metrics.

Candidates are a single decision tree (the teaching baseline), a random forest (the default), logistic regression, and Jaccard K-nearest-neighbours. Useful options:

```bash
python train_model.py --model auto          # choose the highest cross-validation score
python train_model.py --model tree          # train the single-tree baseline
python train_model.py --cv-folds 5 --cv-repeats 5 --seed 42
python train_model.py --evaluate-only       # run metrics without saving a bundle
python train_model.py --data data/raw/other.csv
```

### Current benchmark

The source CSV contains 4,920 rows but only **304 unique disease/symptom combinations** because 4,616 rows are duplicates. On those 304 unique rows, with 5-fold cross-validation repeated 5 times (seed 42):

| Model | Cross-validation accuracy |
|---|---:|
| Random forest (default) | 1.000 ± 0.000 |
| Logistic regression | 1.000 ± 0.000 |
| KNN, Jaccard, k=1 | 1.000 ± 0.000 |
| Decision tree baseline, depth 12 | 0.238 ± 0.040 |

The 20% holdout (61 rows) also scores 1.000 accuracy and 1.000 macro F1 with seed 42. These numbers show that the unique symptom sets in this dataset are separable. **They do not show clinical accuracy.** See `MODEL_CARD.md` for evaluation details and limitations.

## Run the web app

Train the model first (see above); without a bundle the page shows a setup message instead of predictions. The predictor reloads the bundle when the file changes, so `make train` can run while the server is up.

```bash
flask --app app run --debug
```

Open the local address Flask prints. The symptom list is loaded from the model's feature names, and form input is checked against that list. Results rank the model's three highest-scoring labels and show each score; these are uncalibrated model outputs, not medical probabilities.

Above that list, the page shows one of four care-suggestion states:

- **specialty** — the top score cleared the gate, so the page names the mapped specialty;
- **emergency** — the top label is one this project routes to urgent care;
- **uncertain** — the score is below the gate, so no specialty is named;
- **unavailable** — the bundle is not the calibrated random-forest build, so care guidance is withheld.

The panel never claims a diagnosis or referral, and it abstains most of the time on short symptom lists. `src/specialties.py` holds the gate, `src/care.py` holds the interface copy, and `docs/reliability.md` explains the thresholds.

The results also draw on the dataset's supporting CSVs, through `src/disease_info.py`:

- **What is…?** — each ranked label has a collapsible description.
- **General tips** — the dataset's precautions for the top label, shown only in the **specialty** state. Only tips on an explicit allow list of general care (seeing a clinician, rest, fluids, hygiene, simple positions) are shown; medicines, vaccines, home or herbal remedies, and diet rules never are, even if added to the CSV later.
- **Download PDF report** — below every result. It posts the selected symptoms to `POST /report`, which re-runs the same check and returns an A4 PDF (`symptom-report-YYYY-MM-DD.pdf`) with the disclaimer, symptoms entered, care result, ranked labels, explanation, and descriptions. Tips and severity appear under the same rules as on the page; follow-up suggestions are left out. The PDF is built in memory with [fpdf2](https://py-pdf.github.io/fpdf2/) and nothing is saved on the server.
- **Did you also have…?** — only in the **uncertain** state, and never when the top label is an urgent-care condition: up to three unselected symptoms, one per top candidate, that would raise that candidate's score the most (each candidate is scored with one extra symptom added, in one batched call). Each has an **Add** button that re-runs the check; it works without JavaScript. Personal-history items such as alcohol history or unsterile injections are never suggested.
- **Why this label?** — for the top label, each selected symptom's contribution in percentage points, found by re-scoring with that one symptom removed (leave-one-out). Blue bars push the label up, peach bars pull it down. It describes how the model reacts, not medical reasoning, and is collapsed on urgent-care results.
- **Symptom severity** — a 7-step meter set by the highest dataset weight (1–7) among the selected symptoms: 1–3 low, 4–5 moderate, 6–7 high, with a per-symptom breakdown. It is not a triage score. It is hidden in the **emergency** state, and when the top label is an urgent-care condition that scored below the emergency gate, so a "low" band never sits beside an urgent-care message.

The page also has a symptom search box, a removable tray of selected symptoms, and a Catppuccin dark/light theme toggle (stored under `humanaware-theme` in `localStorage`). Search and the tray are progressive enhancements: the checkboxes, form, and results work without JavaScript. Validation errors stay on the page so selections can be corrected. Debug mode is for local development only.

For a JSON response:

```bash
curl -s http://127.0.0.1:5000/predict \
  -H 'Content-Type: application/json' \
  -d '{"symptoms":["high_fever","cough"]}'
```

The response keeps `prediction` as the top label for compatibility and adds `predictions`, a ranked list of up to three `{"label", "probability"}` entries, plus `care`. The `care` object contains `kind` (`specialty`, `emergency`, `uncertain`, or `unavailable`), the gated `label`, `probability`, and `specialty` (when one applies), a `reason` code, display-ready `title` and `message` text, and the `caveat` disclaimer, so JSON clients can show the same educational framing as the page.

Three more keys carry the supporting information: `descriptions` maps each ranked label to its description; `precautions` is `{"label", "items", "note"}` or `null` when the gate withholds tips; and `severity` is `{"level", "max_weight", "total", "scored", "unscored", "note"}` or `null` when no selected symptom has a weight or the top label is an urgent-care condition. `explanation` is `{"label", "score", "contributions"}`, where each contribution is `{"symptom", "delta", "without", "width"}` (`delta` is on the 0–1 score scale), or `null` when the model gives no probabilities. `followups` is a list of `{"symptom", "label", "probability", "gain"}` in the uncertain state (except for urgent-care labels), otherwise `null`. The supporting CSVs are optional display data: if one is missing or unreadable, or the model was trained on a different dataset (its recorded SHA-256 does not match `data/raw/dataset.csv`), these keys are empty or `null` and the check still succeeds.

## Model dashboard

Open `/dashboard` (linked from the checker's header) to see how the model in use was trained and tested. Everything on the page is read from the saved bundle, so it always matches the model the checker is using:

- **Dataset audit** — CSV rows, duplicates removed, unique patterns, diseases, and symptoms;
- **Model comparison** — cross-validation accuracy for every candidate, with the chosen model highlighted and a table view;
- **Holdout test** — accuracy, macro F1, rows tested, misclassified rows, and per-disease precision, recall, and F1;
- **Confusion matrix** — a heatmap of true against predicted labels;
- **Most important symptoms** — the top 15 random-forest feature importances (hidden for models that do not expose them).

Without a trained bundle the page shows the same setup message as the checker.

For a one-page run sheet to share with teammates, see [`docs/DEMO.md`](docs/DEMO.md).

## Tests

```bash
pytest
```

GitHub Actions runs the same test suite on Python 3.12 and 3.14 for every push to `master` and every pull request.

## Project map

- `app.py`: Flask pages (checker and dashboard) and prediction endpoint.
- `src/preprocessing.py`: dataset checks, normalization, and duplicate audits.
- `src/modeling.py`: candidate models, cross-validation, holdout evaluation, and bundle validation.
- `src/predictor.py`: model loading, input conversion, and top-3 probability support.
- `src/specialties.py`: editorial condition-to-specialty mapping and the confidence gate.
- `src/care.py`: interface copy for each care-gate outcome.
- `src/disease_info.py`: descriptions, filtered precautions, and severity from the supporting CSVs.
- `src/report.py`: builds the PDF report for `POST /report`.
- `src/followup.py`: "Did you also have…?" suggestions for uncertain results.
- `src/explain.py`: leave-one-out explanation of the top label.
- `src/dashboard.py`: view data for the `/dashboard` page, read from the saved bundle.
- `scripts/reliability_eval.py`: regenerates the care-layer reliability tables.
- `docs/reliability.md`: measured coverage, accuracy, and the chosen thresholds.
- `docs/DEMO.md`: one-page run sheet for teammates and reviewers.
- `train_model.py`: audit, benchmark, evaluate, and save workflow.
- `templates/` and `static/`: browser interface and styling.
- `tests/`: preprocessing, modeling, bundle, CLI, care-gate, rendering, and request-validation checks.
- `data/raw/`: tracked source CSVs and their attribution note.
- `models/`: generated bundle and metrics; ignored by Git.
- `.github/workflows/tests.yml`: GitHub Actions test workflow.
- `CONTRIBUTING.md`: setup, branch, pull-request, and commit conventions.
- `MODEL_CARD.md`: intended use, evaluation, and limitations.

## Team workflow

Use feature branches and pull requests. `master` is protected: changes must pass the GitHub Actions test workflow and resolve review conversations before merging. Keep generated model files, virtual environments, secrets, and unvetted data out of commits. Teammates should follow the same Python/dependency setup and document any dataset-specific preprocessing changes.

See `CONTRIBUTING.md` for setup, branch, pull-request, and commit conventions.

## Licensing

- **Code** — MIT; see `LICENSE`. This covers the Python source, tests, templates, static assets, CI configuration, and `requirements.txt`.
- **Documentation** — CC BY-NC-SA 4.0; see `LICENSE-DOCS`. This covers the Markdown documentation and the prose inside it.
- **Dependencies** — installed from PyPI under their own licenses and not vendored here. `fpdf2`, used for the PDF report, is LGPL-3.0 and is used unmodified.
- **Dataset** — third-party content under CC BY-SA 4.0, not owned by this project; see `DATASET_ATTRIBUTION.md` for attribution and obligations.

The documentation license is noncommercial. It does not make the model clinically valid, and the disclaimer below still applies to any use.

## Important limitations

This prototype only predicts labels represented by the chosen dataset. The dataset is small and highly duplicated, and its unique symptom patterns are unrealistically separable. Real symptoms and medical conditions are more complex than a checkbox dataset. The output is an educational model result—not medical guidance. For real health concerns, contact a qualified professional; seek emergency care for urgent symptoms.
