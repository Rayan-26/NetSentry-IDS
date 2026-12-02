import csv

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app import CLASSES, classify, read_feature_csv, train

st.set_page_config(page_title="NetSentry IDS", page_icon=":material/security:", layout="wide")
st.caption("NETWORK SECURITY · ML MINI PROJECT")
st.title("NetSentry IDS")
st.markdown("Classify a recorded network connection live, inspect mistakes, and measure whether balancing helps rare attacks.")
page = st.segmented_control("Demo view", ["Live detection", "Model evaluation", "Balancing experiment", "CSV inference", "Viva guide"], default="Live detection", selection_mode="single", label_visibility="collapsed") or "Live detection"


@st.cache_resource(max_entries=2, show_spinner="Training models and evaluating the held-out split…")
def benchmark(balance):
    return train(balance)


@st.cache_data(max_entries=3)
def replay_examples(model):
    report, encoder, models, flows, actual = benchmark(True)
    prediction = models[model][1].predict(encoder.transform(flows))
    masks = [
        (actual == 0) & (prediction == 0),
        (actual > 0) & (prediction == actual),
        (actual > 0) & (prediction == 0),
        (actual == 0) & (prediction > 0),
    ]
    return [np.flatnonzero(mask).tolist() for mask in masks]


def percent(value):
    return f"{value:.1%}"


def predictions(frame, key):
    return pd.DataFrame([
        {"Verdict": result["prediction"], "Model score": result["score"], **result["scores"]}
        for result in classify(frame, key)
    ])


def score_chart(scores):
    plot = pd.DataFrame({"Family": CLASSES, "Model score": [scores[name] for name in CLASSES]})
    chart = alt.Chart(plot).mark_bar(cornerRadiusEnd=5).encode(
        x=alt.X("Model score:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Family:N", sort=CLASSES), tooltip=["Family", alt.Tooltip("Model score:Q", format=".1%")],
    )
    st.altair_chart(chart, height=220, width="stretch", alt="Model scores for all five connection families")


if page == "Viva guide":
    st.header("Five-minute demonstration")
    st.markdown("""
1. **Live detection.** Run a correctly detected attack. Explain the difference between the observed features, the model verdict and the label revealed afterward.
2. **Inspect a mistake.** Choose *Missed attack* and reveal the actual family. Explain why an attack predicted Normal is a false negative.
3. **Model evaluation.** Compare accuracy and macro F1, then read a confusion-matrix cell. The row is the actual family and the column is the predicted family.
4. **Balancing experiment.** Compare SMOTENC off and on for one model. Report how rare-class recall and false alarms moved on the same test split.
5. **CSV inference.** Run the built-in example, or download and upload the sample yourself. Export the resulting predictions.
""")
    with st.expander("Method and limitations", expanded=True):
        st.markdown("""
- **Data:** NSL-KDD 20% training subset and official held-out test split. Results describe a legacy benchmark.
- **Pipeline:** Scale numeric features and one-hot encode categorical features with training-fitted transformers. Optionally oversample minority training classes with SMOTENC. Fit Random Forest, XGBoost, and a feedforward neural network.
- **Evaluation:** Use identical model settings and test rows for both balancing configurations. Macro F1 gives each class equal weight. The benchmark is also used to choose the demo default, so these results are comparative.
- **Demo scope:** Saved, precomputed connection features are classified on demand. The model scores are uncalibrated. The app uses no live packet capture, and the experiment does not establish zero-day detection performance.
""")
    st.link_button("NSL-KDD dataset and citation", "https://www.unb.ca/cic/datasets/nsl.html")
    st.stop()

report, _, _, test_flows, actual = benchmark(True)
models = {item["key"]: item for item in report["metrics"]}
key = st.selectbox("Detection model", list(models), format_func=lambda name: models[name]["name"], index=list(models).index(report["default"]))
selected = models[key]

if page == "Live detection":
    st.header("Live detection")
    st.caption("Each run classifies a saved NSL-KDD test record. Error scenarios are curated for demonstration.")
    examples = replay_examples(key)
    scenarios = ["Correct normal", "Detected attack", "Missed attack", "False alarm"]
    with st.container(border=True):
        scenario = st.segmented_control("Example", scenarios, default=scenarios[1], selection_mode="single") or scenarios[1]
        options = examples[scenarios.index(scenario)]
        if not options:
            st.info("This model has no held-out examples for this scenario.")
            st.stop()
        sample = st.number_input("Example number", min_value=1, max_value=min(30, len(options)), value=1, key=f"{key}-{scenario}")
        index = options[sample - 1]
        flow = test_flows.iloc[[index]]
        st.dataframe(flow[["protocol_type", "service", "flag", "src_bytes", "dst_bytes"]].rename(columns={
            "protocol_type": "Protocol", "service": "Service", "flag": "Flag",
            "src_bytes": "Bytes sent", "dst_bytes": "Bytes received",
        }), hide_index=True, alt="Recorded connection features")
        run_key = (key, index)
        if st.button("Run prediction", type="primary", icon=":material/play_arrow:"):
            st.session_state["prediction"] = (run_key, classify(flow, key)[0])
    saved = st.session_state.get("prediction")
    if saved and saved[0] == run_key:
        result = saved[1]
        with st.container(horizontal=True):
            st.metric("Model verdict", result["prediction"], border=True)
            st.metric("Top model score", percent(result["score"]), border=True)
            st.metric("Held-out record", f"NSL-{index + 1:05}", border=True)
        if st.toggle("Reveal actual label", key=f"reveal-{key}-{index}"):
            label = CLASSES[int(actual[index])]
            if result["prediction"] == label:
                st.success(f"Actual family: {label}. The verdict matches.")
            else:
                st.warning(f"Actual family: {label}. The model predicted {result['prediction']}.")
        score_chart(result["scores"])

elif page == "Model evaluation":
    st.header("Model evaluation")
    st.caption(f"{report['training']:,} training records · {report['test']:,} held-out records · {report['balancing']}")
    with st.container(horizontal=True):
        for label, name in [("Accuracy", "accuracy"), ("Macro F1", "f1"), ("False alarms", "normal_fpr"), ("Missed attacks", "missed_attack_rate")]:
            st.metric(label, percent(selected[name]), border=True)
    summary = pd.DataFrame([{
        "Model": item["name"], "Accuracy": percent(item["accuracy"]), "Macro precision": percent(item["precision"]),
        "Macro recall": percent(item["recall"]), "Macro F1": percent(item["f1"]),
    } for item in report["metrics"]])
    st.dataframe(summary, hide_index=True, alt="Comparison of the three models on the held-out split")
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        st.caption("Rows are actual families. Columns are predicted families.")
        matrix = pd.DataFrame(selected["matrix"], index=CLASSES, columns=CLASSES).rename_axis("Actual")
        counts = matrix.reset_index().melt(id_vars="Actual", var_name="Predicted", value_name="Flows")
        grid = alt.Chart(counts).encode(x=alt.X("Predicted:N", sort=CLASSES), y=alt.Y("Actual:N", sort=CLASSES))
        heatmap = grid.mark_rect(cornerRadius=4).encode(
            color=alt.Color("Flows:Q", scale=alt.Scale(type="sqrt", scheme="tealblues"), legend=None),
            tooltip=["Actual", "Predicted", "Flows"],
        )
        labels = grid.mark_text(fontWeight="bold").encode(
            text=alt.Text("Flows:Q", format=","), color=alt.condition("datum.Flows > 3000", alt.value("#101820"), alt.value("#f5f8ff")),
        )
        st.altair_chart(heatmap + labels, height=255, width="stretch", alt="Confusion matrix by actual and predicted family")
    with right:
        st.subheader("Per-class results")
        st.caption("Support is the number of labeled test records.")
        family = pd.DataFrame(selected["per_class"]).rename(columns=str.capitalize)
        for column in ["Precision", "Recall", "F1"]:
            family[column] = family[column].map(percent)
        st.dataframe(family.rename(columns={"Label": "Family"}), hide_index=True, alt="Precision, recall, F1 and support by family")
    st.caption("False alarms are Normal flows flagged as attacks. Missed attacks are attack flows classified as Normal.")

elif page == "Balancing experiment":
    st.header("Does oversampling help rare attacks?")
    st.caption("Compare the same model settings and test rows. SMOTENC changes only the training distribution.")
    baseline_report, *_ = benchmark(False)
    baseline = next(item for item in baseline_report["metrics"] if item["key"] == key)
    if not report["balancing"].startswith("SMOTENC"):
        st.error("Install imbalanced-learn to run the SMOTENC experiment.")
        st.stop()
    rows = []
    for label, name in [("Macro F1", "f1"), ("False alarm rate", "normal_fpr"), ("Missed attack rate", "missed_attack_rate")]:
        rows.append((label, baseline[name], selected[name]))
    for label in ("R2L", "U2R"):
        before = next(item for item in baseline["per_class"] if item["label"] == label)
        after = next(item for item in selected["per_class"] if item["label"] == label)
        rows.append((f"{label} recall", before["recall"], after["recall"]))
    view = pd.DataFrame([{
        "Measure": label, "SMOTENC off": percent(before), "SMOTENC on": percent(after),
        "Change": f"{(after - before) * 100:+.2f} pp",
    } for label, before, after in rows])
    st.dataframe(view, hide_index=True, alt="Measured effects of training-only SMOTENC")
    plot = pd.DataFrame(rows, columns=["Measure", "Off", "On"]).melt(id_vars="Measure", var_name="SMOTENC", value_name="Rate")
    chart = alt.Chart(plot).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Measure:N", sort=[item[0] for item in rows], axis=alt.Axis(labelAngle=0)),
        xOffset="SMOTENC:N", y=alt.Y("Rate:Q", axis=alt.Axis(format="%")),
        color=alt.Color("SMOTENC:N", scale=alt.Scale(domain=["Off", "On"], range=["#8799bd", "#43d7b2"])),
        tooltip=["Measure", "SMOTENC", alt.Tooltip("Rate:Q", format=".2%")],
    )
    st.altair_chart(chart, height=275, width="stretch", alt="Side-by-side balancing results for the selected model")
    st.caption("Higher recall and macro F1 are better. Lower false alarm and missed attack rates are better.")

elif page == "CSV inference":
    st.header("CSV inference")
    st.caption("Submit up to 1,000 rows with the 41 NSL-KDD feature columns. Scores are computed on submission.")
    indices = [int(np.flatnonzero(actual == family)[0]) for family in range(len(CLASSES))]
    example = test_flows.iloc[indices]
    st.download_button("Download sample CSV", example.to_csv(index=False), "netsentry-example.csv", "text/csv", on_click="ignore")
    with st.form("upload"):
        source = st.radio("Input source", ["Built-in sample", "Uploaded CSV"])
        file = st.file_uploader("Connection features", type=["csv"], max_upload_size=1)
        submitted = st.form_submit_button("Classify flows", type="primary")
    if submitted:
        st.session_state.pop("batch", None)
        try:
            if source == "Uploaded CSV" and file is None:
                raise ValueError("Choose a CSV or select the built-in sample.")
            frame = example if source == "Built-in sample" else read_feature_csv(file.getvalue())
            results = predictions(frame, key)
            results.insert(0, "Row", range(1, len(results) + 1))
            st.session_state["batch"] = (key, results)
        except (ValueError, csv.Error) as error:
            st.error(str(error))
    batch = st.session_state.get("batch")
    if batch and batch[0] == key:
        results = batch[1]
        st.success(f"{len(results):,} flows classified with {selected['name']}.")
        st.dataframe(results.assign(**{"Model score": results["Model score"].map(percent)})[["Row", "Verdict", "Model score"]],
                     hide_index=True, alt="CSV predictions and top model scores")
        st.download_button("Export predictions", results.to_csv(index=False), "netsentry-predictions.csv", "text/csv", on_click="ignore")

