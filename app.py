"""Flask backend for the Customer Segmentation System."""

import base64
import io
import os
import time
from datetime import datetime
from typing import Dict, Optional

# Avoid scikit-learn KMeans MKL memory leak warning on Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file
from sklearn.preprocessing import StandardScaler

from config import CHART_DIR, DEFAULT_CLUSTERS, SAMPLE_DATASET_PATH, UPLOAD_FOLDER
from database.db import (
    clear_and_insert_customers,
    get_customer_count,
    get_latest_run,
    init_db,
    load_customers_df,
    log_segmentation_run,
    update_customer_segments,
)
from ml.segmentation import (
    CLUSTER_FEATURES,
    analyze_purchase_patterns,
    build_segment_summary,
    compute_elbow_and_silhouette,
    perform_segmentation,
    validate_and_clean_dataframe,
)
from ml.visualization import build_plotly_charts, generate_static_charts

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit


def _bootstrap_initial_data() -> None:
    """Initialize SQLite and load + segment sample data if DB is empty."""
    init_db()
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(CHART_DIR, exist_ok=True)

    if get_customer_count() == 0 and os.path.exists(SAMPLE_DATASET_PATH):
        raw_df = pd.read_csv(SAMPLE_DATASET_PATH)
        clean_df, _ = validate_and_clean_dataframe(raw_df)
        clear_and_insert_customers(clean_df)
        result = perform_segmentation(clean_df, n_clusters=DEFAULT_CLUSTERS)
        update_customer_segments(result["df"])
        log_segmentation_run(
            n_clusters=result["n_clusters"],
            silhouette=result["silhouette_score"],
            inertia=result["inertia"],
            total_customers=len(result["df"]),
            features_used=result["features_used"],
        )


def _build_dashboard_payload(elbow_metrics: Optional[Dict] = None) -> Dict:
    """Assemble full dashboard JSON payload from current SQLite state."""
    df = load_customers_df()
    if df.empty:
        return {
            "customers": [],
            "segment_summary": [],
            "purchase_patterns": {"kpis": {}, "categories": [], "age_groups": [], "gender_breakdown": [], "insights": []},
            "charts": {},
            "static_charts": {},
            "latest_run": None,
            "is_segmented": False,
        }

    df["Avg_Order_Value"] = np.where(
        df["Purchase_Frequency"] > 0,
        df["Total_Spending"] / df["Purchase_Frequency"],
        0.0,
    ).round(2)

    is_segmented = bool(df["Cluster_ID"].notna().all() and df["Segment_Name"].notna().all())

    segment_summary = []
    if is_segmented:
        df["Cluster_ID"] = df["Cluster_ID"].astype(int)
        segment_summary = build_segment_summary(df)

    if elbow_metrics is None and len(df) >= 3:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df[CLUSTER_FEATURES].astype(float).values)
        _, elbow_metrics = compute_elbow_and_silhouette(X_scaled)

    purchase_patterns = analyze_purchase_patterns(df)
    charts = build_plotly_charts(df, segment_summary, purchase_patterns, elbow_metrics)
    static_files = generate_static_charts(df)
    cache_ts = int(time.time())
    static_charts = {k: f"{v}?v={cache_ts}" for k, v in static_files.items()}

    customers_records = df.replace({np.nan: None}).to_dict(orient="records")

    return {
        "customers": customers_records,
        "segment_summary": segment_summary,
        "purchase_patterns": purchase_patterns,
        "charts": charts,
        "static_charts": static_charts,
        "latest_run": get_latest_run(),
        "elbow_metrics": elbow_metrics,
        "is_segmented": is_segmented,
    }


@app.route("/")
def index():
    """Render the main Customer Segmentation Dashboard."""
    return render_template("index.html")


@app.route("/api/dashboard", methods=["GET"])
def api_dashboard():
    """Return current customer dataset, KPIs, segments, and charts."""
    try:
        payload = _build_dashboard_payload()
        return jsonify({"status": "success", "data": payload})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/segment", methods=["POST"])
def api_segment():
    """Run K-Means clustering on stored customers and persist results."""
    try:
        body = request.get_json(silent=True) or {}
        raw_k = body.get("n_clusters", DEFAULT_CLUSTERS)

        n_clusters = None
        if raw_k not in (None, "auto", "Auto", ""):
            n_clusters = int(raw_k)

        df = load_customers_df()
        if df.empty:
            return jsonify({"status": "error", "message": "No customer data available."}), 400

        result = perform_segmentation(df, n_clusters=n_clusters)
        update_customer_segments(result["df"])
        log_segmentation_run(
            n_clusters=result["n_clusters"],
            silhouette=result["silhouette_score"],
            inertia=result["inertia"],
            total_customers=len(result["df"]),
            features_used=result["features_used"],
        )

        payload = _build_dashboard_payload(elbow_metrics=result["elbow_metrics"])
        return jsonify(
            {
                "status": "success",
                "message": (
                    f"K-Means clustering completed with {result['n_clusters']} segments "
                    f"(Silhouette Score: {result['silhouette_score']:.3f})."
                ),
                "data": payload,
            }
        )
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Upload a CSV customer dataset, validate it, and store in SQLite."""
    try:
        if "file" not in request.files:
            return jsonify({"status": "error", "message": "No file part in request."}), 400

        file = request.files["file"]
        if not file or file.filename == "":
            return jsonify({"status": "error", "message": "Please select a CSV file."}), 400

        if not file.filename.lower().endswith(".csv"):
            return jsonify({"status": "error", "message": "Only .csv files are supported."}), 400

        raw_df = pd.read_csv(file.stream)
        clean_df, warnings = validate_and_clean_dataframe(raw_df)

        auto_segment = request.form.get("auto_segment", "true").lower() == "true"
        clear_and_insert_customers(clean_df)

        elbow_metrics = None
        if auto_segment:
            result = perform_segmentation(clean_df, n_clusters=None)
            update_customer_segments(result["df"])
            log_segmentation_run(
                n_clusters=result["n_clusters"],
                silhouette=result["silhouette_score"],
                inertia=result["inertia"],
                total_customers=len(result["df"]),
                features_used=result["features_used"],
            )
            elbow_metrics = result["elbow_metrics"]

        payload = _build_dashboard_payload(elbow_metrics=elbow_metrics)
        msg = f"Uploaded {len(clean_df)} customer records successfully."
        if warnings:
            msg += " " + " ".join(warnings)
        if not auto_segment:
            msg += " Click 'Perform Segmentation' to cluster the new dataset."

        return jsonify({"status": "success", "message": msg, "data": payload})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/reset-sample", methods=["POST"])
def api_reset_sample():
    """Reset the SQLite database back to the built-in sample dataset."""
    try:
        if not os.path.exists(SAMPLE_DATASET_PATH):
            return jsonify({"status": "error", "message": "Sample dataset not found."}), 404

        raw_df = pd.read_csv(SAMPLE_DATASET_PATH)
        clean_df, _ = validate_and_clean_dataframe(raw_df)
        clear_and_insert_customers(clean_df)
        result = perform_segmentation(clean_df, n_clusters=DEFAULT_CLUSTERS)
        update_customer_segments(result["df"])
        log_segmentation_run(
            n_clusters=result["n_clusters"],
            silhouette=result["silhouette_score"],
            inertia=result["inertia"],
            total_customers=len(result["df"]),
            features_used=result["features_used"],
        )
        payload = _build_dashboard_payload(elbow_metrics=result["elbow_metrics"])
        return jsonify(
            {
                "status": "success",
                "message": f"Restored sample dataset ({len(clean_df)} customers) and segmented into {result['n_clusters']} groups.",
                "data": payload,
            }
        )
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/sample-csv", methods=["GET"])
def api_sample_csv():
    """Download the built-in sample dataset CSV."""
    return send_file(
        SAMPLE_DATASET_PATH,
        mimetype="text/csv",
        as_attachment=True,
        download_name="sample_customers.csv",
    )


@app.route("/api/download/customers-csv", methods=["GET"])
def api_download_customers_csv():
    """Download current customer records with cluster & segment columns as CSV."""
    df = load_customers_df()
    if df.empty:
        return jsonify({"status": "error", "message": "No customer data to export."}), 400

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    mem = io.BytesIO(buf.getvalue().encode("utf-8"))
    mem.seek(0)
    return send_file(
        mem,
        mimetype="text/csv",
        as_attachment=True,
        download_name="customer_segmentation_results.csv",
    )


@app.route("/api/download/summary-csv", methods=["GET"])
def api_download_summary_csv():
    """Download segment-level summary table as CSV."""
    payload = _build_dashboard_payload()
    summary = payload.get("segment_summary", [])
    if not summary:
        return jsonify({"status": "error", "message": "Run segmentation before exporting summary."}), 400

    sum_df = pd.DataFrame(summary)
    buf = io.StringIO()
    sum_df.to_csv(buf, index=False)
    mem = io.BytesIO(buf.getvalue().encode("utf-8"))
    mem.seek(0)
    return send_file(
        mem,
        mimetype="text/csv",
        as_attachment=True,
        download_name="segment_summary_report.csv",
    )


@app.route("/api/download/report", methods=["GET"])
def api_download_report():
    """Generate and download a self-contained HTML analysis report."""
    payload = _build_dashboard_payload()
    if not payload["customers"]:
        return jsonify({"status": "error", "message": "No customer data available."}), 400

    def _encode_png(filename: str) -> str:
        path = os.path.join(CHART_DIR, filename)
        if not os.path.exists(path):
            return ""
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    html_report = render_template(
        "report.html",
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        kpis=payload["purchase_patterns"]["kpis"],
        segments=payload["segment_summary"],
        categories=payload["purchase_patterns"]["categories"],
        insights=payload["purchase_patterns"]["insights"],
        latest_run=payload["latest_run"],
        corr_img=_encode_png("correlation_heatmap.png"),
        dist_img=_encode_png("segment_distributions.png"),
    )

    mem = io.BytesIO(html_report.encode("utf-8"))
    mem.seek(0)
    return send_file(
        mem,
        mimetype="text/html",
        as_attachment=True,
        download_name="customer_segmentation_analysis_report.html",
    )


_bootstrap_initial_data()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
