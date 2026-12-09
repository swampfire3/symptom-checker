# Educational Symptom Checker — Demo Run Sheet

**For teammates and reviewers · about 5 minutes**

A Flask demo that ranks dataset disease labels from selected symptoms and adds a confidence-gated care suggestion. It is an educational project, **not a medical device**.

Repo: <https://github.com/swampfire3/symptom-checker>

## 1. Prerequisites

- Python **3.12+**
- `git` and `make` (Linux, macOS, or WSL)
- No Node.js or build step is required

## 2. Setup

```bash
git clone https://github.com/swampfire3/symptom-checker.git
cd symptom-checker
make setup     # create .venv and install pinned dependencies
make train     # write models/symptom_disease_model.joblib
make run       # serve http://127.0.0.1:5000
```

Open **<http://127.0.0.1:5000>** and stop the server with `Ctrl+C`.

The dataset is included. The trained model is generated locally and is not committed, so `make train` is required on a fresh clone.

## 3. Try these inputs

Search the symptom list, tick the boxes, and submit. The UI displays title-cased names; the JSON API uses underscores.

| What to show | Symptoms | Expected result |
|---|---|---|
| Specialty suggestion | `Pus Filled Pimples` | Acne 66% → Dermatology |
| Strong specialty | `Bladder Discomfort` + `Continuous Feel Of Urine` | Urinary tract infection 81% → Urology |
| Emergency route | `Breathlessness` + `Sweating` | Heart attack 77% → urgent care |
| Emergency route | `Headache` + `Weakness Of One Body Side` | Paralysis (brain hemorrhage) 72% |
| Abstention | `High Fever` + `Cough` | Bronchial Asthma 36% → no specialty |
| Over-flag demo | `Headache` alone | Paralysis (brain hemorrhage) 30% → urgent care |

The `Headache` case is useful for discussion: the emergency threshold is deliberately sensitive, so the demo over-flags.

## 4. Reading the result

The care panel shows one of four states:

- **Specialist to read about** — top score at least 0.60, mapped specialty named
- **Urgent care may be appropriate** — emergency label at least 0.30
- **Not enough confidence for a care suggestion** — below the gate or unmapped
- **Care suggestions are unavailable for this model** — bundle is not the calibrated forest

These are editorial mappings for learning, **not referrals or medical advice**.

Below the panel:

- **General tips** — filtered dataset precautions, only in the specialist state (try the Urology case)
- **Symptom severity** — 7-step meter from the highest dataset weight among the selected symptoms; hidden whenever the top label is an urgent-care condition
- **Download PDF report** — at the bottom of any result. Try it on the Urology case: the PDF has the disclaimer, symptoms, result, scores, explanation, tips, severity, and descriptions. On the urgent-care case it leaves out tips and severity, as the page does
- **Did you also have…?** — on uncertain results only. Try `High Fever` + `Cough` (Bronchial Asthma 36%), then click **Add** on `Mucoid Sputum`: it jumps to 62% and Pulmonology appears
- **What is…?** — expand under any ranked label for its description
- **Why …?** — each symptom's push on the top label, found by removing it and re-scoring. Try `High Fever` + `Cough` + `Headache` + `Vomiting`: headache pushes toward brain hemorrhage (+15) while fever (−13) and cough (−8) pull away from it

## 5. Model dashboard

Click **Model dashboard →** in the header (or open <http://127.0.0.1:5000/dashboard>). Good talking points:

- **304 of 4,920 rows are unique**: why duplicates are removed before splitting
- **Decision tree at ~24% vs the others at 100%**: one shallow tree cannot separate 41 diseases
- **Confusion matrix is a clean diagonal**: the holdout made no mistakes, which says more about the dataset than about real-world accuracy
- **Flat feature importance**: no single symptom dominates, which is why one or two symptoms give low-confidence results

## 6. API check

```bash
curl -s -X POST http://127.0.0.1:5000/predict \
  -H 'Content-Type: application/json' \
  -d '{"symptoms": ["breathlessness", "sweating"]}'
```

The response contains `prediction`, ranked `predictions`, and a `care` object with `kind`, `title`, `message`, and `caveat`.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| "Model not trained yet" on the page | Run `make train` |
| Port 5000 already in use | `.venv/bin/flask --app app run --port 5055` |
| No JavaScript | Checkboxes, form, validation, and results still work; search, tray, and theme toggle are hidden |
| Native Windows | Follow the manual commands in the README instead of `make` |
| Want to verify the code | `make test` → 186 tests |

## Safety note

This is a student demonstration built on a public synthetic dataset. It must not be used to diagnose, treat, or rule out illness. No real-patient validation has been performed, and the specialty mapping has not been clinically reviewed.
