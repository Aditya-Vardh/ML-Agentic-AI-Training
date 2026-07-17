# Resume-JD Matcher (Day 19 — Deep Neural Network)

Siamese BiLSTM model that compares a resume and a job description
and predicts Weak / Medium / Strong match.

## How it works

1. `src/preprocessing.py` — loads `data/train.jsonl`, builds resume-JD
   pairs (matched pair = Strong, unmatched pair = Weak), cleans the
   text, tokenizes it, pads it, and splits into train/test.
2. `src/model.py` — one shared BiLSTM encoder reads both texts, then
   the two vectors are compared (absolute difference, elementwise
   product, cosine similarity) and passed through a small dense
   classifier.
3. `src/train.py` — trains the model and saves it to `models/`.
4. `src/evaluate.py` — plots accuracy, evaluates on the test set,
   prints a classification report, saves a confusion matrix to `outputs/`.
5. `src/predict.py` — scores a new resume/JD pair with the trained model.
6. `src/explain.py` — simple keyword-based common/missing skill report
   to go alongside the DNN prediction.

There's also `Resume_JD_Matcher.ipynb` at the project root — a single
notebook version of the whole pipeline, meant to be run top to bottom
in Google Colab (upload `data/train.jsonl` or mount Drive first).

## Project structure

```
resume_jd_dnn_project/
├── Resume_JD_Matcher.ipynb
├── README.md
├── requirements.txt
├── data/
│   └── train.jsonl
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── explain.py
├── models/          (created after training)
└── outputs/         (accuracy plot + confusion matrix)
```

## Running it

```bash
pip install -r requirements.txt
python -m src.evaluate     # runs preprocessing -> training -> evaluation
python -m src.predict      # runs the full pipeline + one sample prediction
```

## Note on labels

The raw dataset only gives matched/unmatched resume-JD pairs, so the
model is trained on classes 0 (Weak) and 2 (Strong) — there's no
natural "Medium Match" pair to train on directly. Softmax still has 3
output units so the model can express Medium Match at prediction time
on real, in-between resumes, but there is no dedicated Medium training
signal. Flagged as future work below.

## Future scope

- Add real "Medium Match" training samples
- Try a transformer-based encoder (e.g. BERT) instead of BiLSTM
- Build a proper skill ontology instead of a fixed keyword list
- Resume ranking across multiple candidates for one JD
