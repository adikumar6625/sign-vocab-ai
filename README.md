# Incremental Sign Vocabulary Learning

[Visit the Streamlit demo](https://adikumar6625-sign-vocabulary-streamlit--srcstreamlit-app-v7d7jk.streamlit.app/) (sign-in required).

Sign Vocab AI recognizes 20 isolated, one-handed static gestures from a webcam. It learns a new label from 50 examples by adding class prototypes to the saved model. Existing prototype vectors stay available for prediction after a restart.

MediaPipe extracts 21 hand landmarks. The classifier centers them on the wrist, scales them by palm size, and compares the resulting 63 values with learned prototypes. The live app displays **unknown** when the closest match exceeds its distance cutoff.

## Run the demo

Use Python 3.14. Run these commands in PowerShell from the project root.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r deploy/streamlit/requirements.txt scikit-learn==1.9.1
.\.venv\Scripts\python.exe -m streamlit run src/streamlit_app.py --server.address=127.0.0.1
```

Before starting, place the MediaPipe `hand_landmarker.task` file in the project root. Use the local training file at `data/processed/landmarks.csv` to initialize the model, or supply an existing model at `models/live_prototypes_normalized.pkl`. The raw landmark data and trained models are kept separately from the public repository.

Open **Live camera**, click **START**, and allow camera access. To teach a sign, enter a new label under **Add New Sign**, click **Start capture**, and show the pose until the counter reaches **50/50**. Click **Save sign**, then try the new gesture and an earlier one. The local app saves the updated vocabulary to disk.

## Dataset and evaluation

The dataset contains **1,200 training samples** and **400 held-out test samples** across 20 gestures. Each gesture has 20 test samples. The 12 added gestures have distinct recorded signer IDs for training and testing. The earlier eight have no signer IDs in the CSVs.

| Full-data model | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| Random Forest | 99.00% | 99.01% |
| Constructive prototypes | 96.00% | 95.88% |
| MLP | 90.00% | 88.27% |

In the separate incremental experiment, vocabulary grew from 5 to 20 gestures across five class orders and four sample budgets. All 60 expansions met the forgetting target, with a worst old-sign accuracy drop of **3.5 percentage points**. The short 20-sign laptop benchmark measured **30.09 FPS** at 640 × 480.

## Reproduce the results

Place the training CSV and `data/processed/test_landmarks.csv` in the project before running the benchmarks.

```powershell
.\.venv\Scripts\python.exe src/incremental_model.py
.\.venv\Scripts\python.exe src/compare_models.py
.\.venv\Scripts\python.exe src/benchmark_efficiency.py --webcam
```

- [Setup and reproduction guide](output/project-submission/Setup_and_Reproduction.txt)
- [Dataset fields, class counts, and capture instructions](output/project-submission/Dataset_Notes.txt)
- [Experiment results and confusion matrices](results/)
