# Customer Segmentation System (SegmentIQ)

A complete, responsive **Customer Segmentation & Purchase Pattern Analysis** web application built with **Python, Flask, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Bootstrap 5, and SQLite**.

---

## Project Objective

Group customers into meaningful behavioral and demographic segments using **K-Means Clustering**, analyze purchase history and category preferences, visualize patterns through interactive charts, and export analytical reports.

---

## Key Features

1. **K-Means Customer Clustering (`scikit-learn`)**
   - Standardized feature scaling (`StandardScaler`) across **Age**, **Annual Income**, **Spending Score**, **Purchase Frequency**, and **Total Spending**.
   - Supports manual cluster selection (`K = 2..8`) or **Auto (Optimal K)** via **Silhouette Score** maximization.
   - Evaluates **Elbow Method (WCSS Inertia)** and **Silhouette Score** across candidate cluster counts.
   - Automatically assigns descriptive segment names and marketing recommendations from cluster centroids.

2. **Purchase Pattern Analysis (`pandas`, `numpy`)**
   - Calculates Total Revenue, Average Spending, Purchase Frequency, Average Order Value (AOV), and feature correlations.
   - Breaks down customer preferences by **Preferred Category**, **Age Group**, and **Gender**.
   - Auto-generates key analytical insights.

3. **Interactive & Statistical Data Visualization**
   - **Plotly**: Segment Distribution Pie/Donut chart, Customer Groups Bar + Average Spending chart, 2D Income vs. Spending Score Cluster Scatter, 3D Cluster Plot, Purchase Frequency vs. Total Spending, Category Revenue Bar, Age Group Analysis, and Elbow/Silhouette Curve.
   - **Matplotlib & Seaborn**: Feature Correlation Matrix Heatmap and Segment Spending & Category Distribution plots.

4. **Full Dashboard & Reporting Workflow (`Flask` + `SQLite` + `Bootstrap 5`)**
   - Upload custom customer CSV datasets (with automatic validation & optional auto-clustering).
   - Store and query customer records & segmentation run history in **SQLite**.
   - Search, filter by segment or category, and paginate through the Customer Details Table.
   - Download **Full Analysis Report (HTML)**, **Segmented Customers (CSV)**, **Segment Summary (CSV)**, or the **Sample Dataset Template (CSV)**.

---

## Project Structure

```text
WORK 2/
├── app.py                      # Main Flask application & REST API routes
├── config.py                   # Configuration paths & ML defaults
├── requirements.txt            # Python package dependencies
├── README.md                   # Installation & usage instructions
├── data/
│   └── sample_customers.csv    # Built-in 200-customer sample dataset
├── database/
│   ├── __init__.py
│   └── db.py                   # SQLite schema & database helper functions
├── ml/
│   ├── __init__.py
│   ├── segmentation.py         # Data cleaning, K-Means clustering, purchase analysis
│   └── visualization.py        # Plotly interactive charts + Matplotlib/Seaborn PNGs
├── static/
│   ├── css/
│   │   └── style.css           # Custom responsive dashboard styling
│   ├── js/
│   │   └── dashboard.js        # Frontend API calls, Plotly rendering, table filters
│   └── charts/                 # Generated Matplotlib/Seaborn PNG images
└── templates/
    ├── index.html              # Responsive Bootstrap 5 dashboard UI
    └── report.html             # Self-contained printable HTML analysis report
```

---

## Installation & Setup Instructions

### 1. Prerequisites
- **Python 3.10+** (verified with Python 3.14)
- `pip` package manager

### 2. Install Dependencies
Open a terminal inside the project folder (`WORK 2`) and run:

```bash
# Optional: create and activate a virtual environment
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python app.py
```

If you are using Anaconda on Windows (for example `C:\Users\<username>\anaconda3\python.exe`):
```powershell
& "C:\Users\dhanu\anaconda3\python.exe" app.py
```

### 4. Open in Browser
Visit:
```text
http://127.0.0.1:5000
```

---

## CSV Upload Format

Uploaded `.csv` files must contain these columns:
- `Customer_ID`
- `Name`
- `Gender`
- `Age`
- `Annual_Income`
- `Spending_Score`
- `Purchase_Frequency`
- `Total_Spending`
- `Preferred_Category`

Optional columns: `City`, `Last_Purchase_Days`. You can download `data/sample_customers.csv` directly from the dashboard as a template.
