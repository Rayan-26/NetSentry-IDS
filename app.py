import csv
import io
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
FEATURES = """duration protocol_type service flag src_bytes dst_bytes land wrong_fragment urgent hot num_failed_logins logged_in num_compromised root_shell su_attempted num_root num_file_creations num_shells num_access_files num_outbound_cmds is_host_login is_guest_login count srv_count serror_rate srv_serror_rate rerror_rate srv_rerror_rate same_srv_rate diff_srv_rate srv_diff_host_rate dst_host_count dst_host_srv_count dst_host_same_srv_rate dst_host_diff_srv_rate dst_host_same_src_port_rate dst_host_srv_diff_host_rate dst_host_serror_rate dst_host_srv_serror_rate dst_host_rerror_rate dst_host_srv_rerror_rate""".split()
CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]
FAMILIES = {
    "Normal": "normal",
    "DoS": "back land neptune pod smurf teardrop apache2 mailbomb processtable udpstorm",
    "Probe": "ipsweep nmap portsweep satan mscan saint",
    "R2L": "ftp_write guess_passwd imap multihop phf spy warezclient warezmaster sendmail named snmpgetattack snmpguess xlock xsnoop worm",
    "U2R": "buffer_overflow loadmodule perl rootkit httptunnel ps sqlattack xterm",
}
LABELS = {name: CLASSES.index(family) for family, names in FAMILIES.items() for name in names.split()}
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024


def read_split(filename):
    frame = pd.read_csv(ROOT / "data" / filename, header=None, names=FEATURES + ["label", "difficulty"])
    labels = frame["label"].map(LABELS)
    if labels.isna().any():
        raise ValueError(f"Unmapped NSL-KDD labels: {frame.loc[labels.isna(), 'label'].unique()}")
    return frame[FEATURES], labels.to_numpy(dtype=int)


@lru_cache(maxsize=2)
def train(balance=True):
    train_rows, y_train = read_split("train.txt")
    test_rows, y_test = read_split("test.txt")
    encoder = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    x_train = encoder.fit_transform(train_rows)
    x_test = encoder.transform(test_rows)
    if not balance:
        x_balanced, y_balanced = x_train, y_train
        balancing = "Original training distribution"
    else:
        balancing = "Random oversampling on training split"
        try:
            from imblearn.over_sampling import SMOTENC
        except ImportError:
            rng = np.random.default_rng(42)
            indices = [
                rng.choice(np.flatnonzero(y_train == label), size=max(count, 500), replace=count < 500)
                for label, count in enumerate(np.bincount(y_train))
            ]
            indices = rng.permutation(np.concatenate(indices))
            x_balanced, y_balanced = x_train[indices], y_train[indices]
        else:
            sampling = {i: 500 for i, count in enumerate(np.bincount(y_train)) if count < 500}
            source = train_rows.astype({name: float for name in NUMERIC})
            source[NUMERIC] = encoder.named_transformers_["numeric"].transform(source[NUMERIC])
            resampled, y_balanced = SMOTENC(categorical_features=CATEGORICAL, sampling_strategy=sampling, k_neighbors=3, random_state=42).fit_resample(source, y_train)
            resampled[NUMERIC] = encoder.named_transformers_["numeric"].inverse_transform(resampled[NUMERIC])
            x_balanced = encoder.transform(resampled)
            balancing = "SMOTENC on training split"
    models = {
        "forest": ("Random Forest", RandomForestClassifier(n_estimators=75, random_state=42, n_jobs=2)),
        "neural": ("Neural Network", MLPClassifier(hidden_layer_sizes=(48, 24), max_iter=35, early_stopping=True, random_state=42)),
    }
    try:
        from xgboost import XGBClassifier
    except ImportError:
        models["boost"] = ("Histogram Gradient Boosting", HistGradientBoostingClassifier(max_iter=45, random_state=42))
    else:
        models["boost"] = ("XGBoost", XGBClassifier(n_estimators=65, max_depth=5, n_jobs=2, random_state=42))
    metrics = []
    with threadpool_limits(limits=2):
        for key, (name, model) in models.items():
            model.fit(x_balanced, y_balanced)
            predicted = model.predict(x_test)
            precision, recall, f1, support = precision_recall_fscore_support(y_test, predicted, labels=range(5), zero_division=0)
            matrix = confusion_matrix(y_test, predicted, labels=range(5))
            metrics.append(dict(key=key, name=name, accuracy=accuracy_score(y_test, predicted),
                precision=float(precision.mean()), recall=float(recall.mean()), f1=float(f1.mean()),
                normal_fpr=float(matrix[0, 1:].sum() / matrix[0].sum()),
                missed_attack_rate=float(matrix[1:, 0].sum() / matrix[1:].sum()),
                matrix=matrix.tolist(), per_class=[
                    dict(label=label, precision=float(p), recall=float(r), f1=float(f), support=int(s))
                    for label, p, r, f, s in zip(CLASSES, precision, recall, f1, support)
                ]))
    metrics.sort(key=lambda item: item["f1"], reverse=True)
    report = dict(dataset="NSL-KDD", training=len(y_train), test=len(y_test), balancing=balancing,
                  classes=CLASSES, metrics=metrics, default=metrics[0]["key"])
    return report, encoder, models, test_rows, y_test


def classify(frame, key, balance=True):
    _, encoder, models, _, _ = train(balance)
    model = models[key][1]
    probabilities = model.predict_proba(encoder.transform(frame))
    return [dict(prediction=CLASSES[int(np.argmax(row))], score=float(np.max(row)),
                 scores=dict(zip(CLASSES, row.astype(float).tolist()))) for row in probabilities]


@app.get("/")
def home():
    return send_file(ROOT / "index.html")


@app.get("/api/metrics")
def benchmark():
    return jsonify(train()[0])


@app.get("/api/replay")
def replay():
    report, _, models, frame, labels = train()
    key = request.args.get("model", report["default"])
    offset = request.args.get("offset", 0, type=int)
    if key not in models or offset < 0:
        return jsonify(error="Choose a supported model and a nonnegative offset."), 400
    offset %= len(frame)
    indices = (np.arange(12) + offset) * 271 % len(frame)
    rows = frame.iloc[indices]
    results = classify(rows, key)
    for result, index, row in zip(results, indices, rows.itertuples()):
        result.update(id=f"NSL-{index + 1:05d}", actual=CLASSES[labels[index]],
                      protocol=row.protocol_type, service=row.service, source_bytes=row.src_bytes,
                      destination_bytes=row.dst_bytes)
    return jsonify(rows=results, next_offset=(offset + 12) % len(frame))


@app.get("/api/template")
def template():
    frame = train()[3]
    return app.response_class(frame.sample(10, random_state=42).to_csv(index=False), mimetype="text/csv",
                              headers={"Content-Disposition": "attachment; filename=nsl-kdd-template.csv"})


def read_feature_csv(content):
    if len(content) > 1024 * 1024:
        raise ValueError("CSV exceeds 1 MB.")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    if reader.fieldnames is None or sorted(reader.fieldnames) != sorted(FEATURES):
        raise ValueError("Use the template CSV with all 41 feature columns.")
    records = []
    for row in reader:
        if len(records) == 1000:
            raise ValueError("Upload at most 1,000 rows.")
        if None in row or any(value is None or not value.strip() for value in row.values()):
            raise ValueError("Each row must have 41 nonempty values.")
        records.append(row)
    if not records:
        raise ValueError("Include at least one data row.")
    frame = pd.DataFrame(records, columns=FEATURES)
    frame[NUMERIC] = frame[NUMERIC].astype(float)
    if not np.isfinite(frame[NUMERIC]).all().all() or (frame[NUMERIC].abs() > 1e15).any().any():
        raise ValueError("Numeric features must be finite and within range.")
    return frame


@app.post("/api/classify")
def upload():
    report, _, models, _, _ = train()
    key = request.form.get("model", report["default"])
    file = request.files.get("file")
    if key not in models or file is None:
        return jsonify(error="Choose a supported model and upload a CSV."), 400
    try:
        frame = read_feature_csv(file.read())
    except (ValueError, csv.Error) as error:
        return jsonify(error=str(error)), 400
    return jsonify(rows=[dict(row=i, **result) for i, result in enumerate(classify(frame, key), 1)])


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="CSV upload exceeds 1 MB."), 413


if __name__ == "__main__":
    report = train()[0]
    print(f"Ready: {report['dataset']} | {report['test']:,} held-out records", flush=True)
    app.run(host="127.0.0.1", port=int(os.getenv("IDS_PORT", "5085")))


