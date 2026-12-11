# Model card: HumanAware

HumanAware: A Human-Centred, Uncertainty-Aware Symptom Checker with Confidence-Gated Guidance.

## Overview

- **Purpose:** classroom demonstration of a machine-learning workflow behind a web interface.
- **Not a medical device.** The output is not a diagnosis, triage decision, or treatment recommendation.
- **Default model:** random forest with 100 trees, balanced class weights, and random seed 42.
- **Input:** 131 binary symptom features derived from the dataset's text symptom columns.
- **Output:** one of 41 disease labels. The web interface shows the three highest-scoring labels with their model scores, plus the display-only add-ons described under *Interface add-ons*.

## Intended use

Intended for demonstrating data checks, model comparison, evaluation, artifact saving, and a small Flask interface. It must not be used by patients, clinicians, or anyone else to make health decisions. No real-patient validation has been performed.

## Data

- Four CSVs whose structure matches the Kaggle dataset **Disease Symptom Prediction**, uploaded by `itachi9604`.
- The Kaggle listing's **CC BY-SA 4.0** is the project's confirmed license for these files. Attribution, hashes, and change notes are in `DATASET_ATTRIBUTION.md`. The four files are tracked in `data/raw/`, and a test fails if one changes without its recorded hash.
- The primary CSV has 4,920 rows and 41 disease classes. Only **304 disease/symptom combinations are unique**; 4,616 rows are duplicates.
- Each class is represented by 5–10 unique symptom combinations.
- Preprocessing trims disease labels, normalizes symptom text, treats empty cells as padding, and creates binary features. Duplicate rows are removed before any split. Source files are not rewritten.

## Evaluation

The model is evaluated only on the 304 unique rows, never on duplicate copies.

- **Cross-validation:** 5-fold stratified cross-validation repeated 5 times, seed 42.
- **Holdout:** 20% stratified holdout (61 rows), seed 42, after deduplication.

| Model | Cross-validation accuracy |
|---|---:|
| Random forest (default) | 1.000 ± 0.000 |
| Logistic regression | 1.000 ± 0.000 |
| KNN, Jaccard, k=1 | 1.000 ± 0.000 |
| Decision tree baseline, depth 12 | 0.238 ± 0.040 |

Holdout accuracy is 1.000 and macro F1 is 1.000 for the random forest with these settings.

These scores mean every unique symptom combination in this dataset maps cleanly to one disease label. That is a property of the dataset, not evidence of real-world diagnostic performance. The scores are not a claim of clinical validity.

## Care suggestions

The web interface adds an educational care-suggestion panel above the ranked labels. It is an editorial lookup table plus a confidence gate, not a referral service.

- Every one of the 41 dataset labels maps to a specialty, for example Migraine → Neurology.
- `Heart attack` and `Paralysis (brain hemorrhage)` are routed to an urgent-care message instead of a routine specialty. Emergency routing deliberately uses a lower score bar than routine specialties, so it over-flags; the panel says so.
- A specialty is named only when the top score is at least 0.60. Emergency labels use 0.30. Below the gate the panel says there is not enough confidence and names no specialty.
- The thresholds were measured on the random-forest bundle only. For any other model build the interface withholds care guidance rather than apply cut-offs that do not describe that model's scores.
- Every state is labelled as an educational mapping, not a referral or medical advice.

On 2,672 deliberately sparse inputs the gate abstained 84.8% of the time, and all 249 specialty suggestions it made matched the true dataset label. Emergency flags caught 62 of 74 true emergencies with 95 false alarms. These numbers describe gate behaviour on this constructed dataset, not clinical performance. See `docs/reliability.md`.

The mapping and the interface copy were written for this project and have not been reviewed by clinicians.

## Interface add-ons

These features sit on top of the model. None of them changes a prediction or the care gate, and all of them apply the gate's outcome rather than overriding it.

- **Descriptions** (`src/disease_info.py`): the dataset's description of each ranked label. Shown for every result; they explain what a label means and make no claim about the user.
- **General tips:** the dataset's precautions for the top label, shown **only when the gate names a specialty**. Only tips on an explicit allow list of general care (seeing a clinician, rest, fluids, hygiene, simple positions) are shown, because the source list was not clinically reviewed; medicines, vaccines, home or herbal remedies, and diet rules never appear. 37 of 41 labels keep at least one tip.
- **Symptom severity:** the highest dataset weight (1–7) among the selected symptoms, banded low / moderate / high. It is the dataset's weight, not a triage score. It is hidden whenever the top label is an urgent-care condition, so a "low" band never sits beside an urgency message.
- **Why this label?** (`src/explain.py`): leave-one-out contributions. Each selected symptom is removed in turn, and the drop in the top label's score is its contribution. All variants are scored in one batched call. This describes how the model reacts to the input, not medical reasoning, and contributions do not sum to the total because symptoms interact inside the forest.
- **Did you also have…?** (`src/followup.py`): on uncertain results only (and never for urgent-care labels), the unselected symptom that would most raise each of the top three labels' scores. Personal-history and risk-factor features (for example extra-marital contacts or unsterile injections) are never suggested, and the copy asks users to tick only symptoms they actually have.
- **Model dashboard** (`/dashboard`, `src/dashboard.py`): the dataset audit, cross-validation comparison, holdout metrics, confusion matrix, and random-forest feature importances, read from the saved bundle. Importance is spread thinly (the top symptom carries about 1.8%), which is consistent with low confidence on short symptom lists.
- **PDF report** (`POST /report`, `src/report.py`): a printable record of one check, built in memory from the same result as the page, with the same gates. Nothing is stored.

The supporting CSVs are optional display data. If one is missing or unreadable, or the model was trained on a different dataset than the bundled one, the related add-ons show nothing and the check still succeeds.

## Limitations

- The dataset appears highly templated: 94% of rows are duplicates, and each unique symptom set belongs to a single disease.
- Real patients can share symptoms across conditions; this dataset contains no such ambiguity.
- Severity weights, symptom duration, demographics, vital signs, and test results are not used as model inputs. Severity weights are only displayed.
- The model itself has no "unknown" or "not enough information" outcome; abstention comes only from the care gate in the interface.
- Random-forest probabilities are not calibrated for medical decision-making.
- Class labels and symptom names come from the dataset and may contain typos.
- Leave-one-out explanations and follow-up suggestions are model-behaviour tools. They inherit every weakness of the model and the dataset, and should not be read as clinical reasoning or as a questionnaire.
- The tips allow list and the excluded follow-up features are editorial choices made for this project, not a clinical review.
- There is no external validation, fairness analysis, or clinical review.
- The dataset is third-party content under CC BY-SA 4.0, so any redistributed copy must keep the attribution, license link, change notes, and ShareAlike terms recorded in `DATASET_ATTRIBUTION.md`.

## Safety and legal notes

- Keep the medical disclaimer visible wherever predictions are shown.
- Do not deploy this as a public health tool.
- Do not collect or store real user symptom data for this demo. The PDF report is built per request and not saved.
- Do not describe the model as accurate, validated, or diagnostic.

## Retraining

```bash
python train_model.py
python train_model.py --model auto
python train_model.py --evaluate-only
pytest
```

Generated artifacts are written to `models/`, which is intentionally untracked. The metrics document includes the dataset SHA-256, row counts, model names, library versions, and both evaluation reports.
