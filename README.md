# NetSentry IDS

A Streamlit mini project for five-class network intrusion detection on precomputed NSL-KDD connection features.

## Run

In this folder, run `Start-NetSentry.cmd` and open http://127.0.0.1:8501. The first visit trains the benchmark models and caches them in memory. Opening the balancing experiment for the first time trains the models again with oversampling disabled.

For a clean checkout, use Python 3.12 or 3.13 and install dependencies first.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

## Demonstrate
 
1. Open **Live detection**, choose **Detected attack**, run prediction, then reveal the actual family.
2. Repeat using **Missed attack** to show a genuine false negative from the benchmark.
3. Open **Model evaluation**. Compare the three classifiers and pick a cell from the confusion matrix to explain.
4. Open **Balancing experiment**. Compare rare-class recall, macro F1 and false alarms with SMOTENC on and off.
5. Open **CSV inference**, classify the built-in sample or upload the downloaded CSV, and export predictions.
6. Use **Viva guide** for the five-minute script and methodology.

The live demo runs inference on saved connection features. Example scenarios are curated from the labeled test split. The model scores are uncalibrated. Benchmark scores describe the legacy test split and do not establish deployment or zero-day performance.

## Reproduce the experiment

All models use the same NSL-KDD 20% training subset, official test split, training-fitted preprocessing and model settings. In the balanced run, training classes with fewer than 500 examples are raised to 500 with SMOTENC. The benchmark-wide default is chosen by macro F1, so its displayed test score is comparative. The Flask API remains available through `python app.py`.

## Streamlit Community Cloud

Use the repository root, `streamlit_app.py` as entrypoint, and Python 3.12 or 3.13. Commit the included benchmark splits, dependencies and theme. The Windows dependency cache under `vendor/` is ignored. Community Cloud installs dependencies from `requirements.txt`. See the [deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Dataset

- Canadian Institute for Cybersecurity, University of New Brunswick, [ISCX NSL-KDD dataset](https://www.unb.ca/cic/datasets/nsl.html).
- M. Tavallaee, E. Bagheri, W. Lu and A. A. Ghorbani, [A Detailed Analysis of the KDD CUP 99 Data Set](https://doi.org/10.1109/CISDA.2009.5356528), CISDA 2009.
- Included files: [NSL-KDD mirror](https://github.com/Jehuty4949/NSL_KDD), KDDTrain+_20Percent.txt and KDDTest+.txt.

