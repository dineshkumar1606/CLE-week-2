# Customer Segmentation Microservice (RFM + K-Means + PCA)

An end-to-end unsupervised machine learning microservice that groups customers into distinct behavioral personas using **RFM Analysis** (Recency, Frequency, Monetary), **K-Means Clustering**, and **2D PCA** projection. Built with **Scikit-Learn**, **FastAPI**, and a minimal **Streamlit** frontend.

---

## Project Architecture

The application follows a decoupled three-layer architecture:

1. **Offline Training (`train_model.py`):**
   * Generates/loads customer RFM metrics (`recency_days`, `frequency`, `monetary_value`).
   * Applies a `PowerTransformer` (Yeo-Johnson) to reduce skewness and a `StandardScaler` so all features carry equal weight in Euclidean distance calculations.
   * Fits **K-Means ($K=4$)** on the full 3D scaled space to discover customer segments.
   * Fits **PCA (2 components)** separately to project customers onto a 2D map for visualization (retaining ~95.9% of total variance).
   * Ranks clusters deterministically to map numeric IDs to business personas (**VIP Loyalist**, **Core Regular**, **At-Risk Shopper**, **Low-Engagement / Casual**).
   * Computes a 95th-percentile Euclidean distance cutoff for **outlier detection** and serializes the entire artifact to `segmentation_artifact.joblib`.

2. **Backend API (`backend.py`):**
   * Loads `segmentation_artifact.joblib` into RAM **once** on startup via FastAPI's `lifespan` context manager.
   * Validates incoming data with **Pydantic** and exposes endpoints for single-customer scoring, bulk CSV segmentation, and cluster profile inspection.

3. **Frontend UI (`frontend.py`):**
   * A clean, three-tab **Streamlit** dashboard communicating with FastAPI over HTTP (`requests`).
   * Includes visual aids for mentors/stakeholders: a **Centroid Distance Fit Check** bar chart, a **Batch Persona Distribution** chart, and **Average RFM Profile** comparisons.

---

## Folder Structure

```text
customer-segmentation/
├── requirements.txt               # Python dependencies
├── train_model.py                 # Offline RFM + K-Means + PCA training script
├── segmentation_artifact.joblib   # Saved pipeline, models, profiles & threshold (generated)
├── backend.py                     # FastAPI REST microservice
├── frontend.py                    # Minimal Streamlit web interface
├── sample_customers.csv           # Sample dataset for testing bulk CSV uploads
└── README.md                      # Project documentation
```

---

## Setup & Installation

### 1. Navigate to the Project Directory
```bash
cd customer-segmentation
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv

# macOS / Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
pip install matplotlib
```

---

## How to Run

### Step 1: Train and Save the ML Artifact
Run the training script once to generate `segmentation_artifact.joblib`:
```bash
python train_model.py
```

### Step 2: Start the FastAPI Backend
Open a terminal and launch the API server:
```bash
fastapi dev backend.py
```
* **API Base URL:** `http://127.0.0.1:8000`
* **Interactive Swagger UI:** `http://127.0.0.1:8000/docs`

### Step 3: Start the Streamlit Frontend
Open a second terminal (with your virtual environment activated) and run:
```bash
streamlit run frontend.py
```
* **Web UI URL:** `http://localhost:8501`

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Checks server status and confirms whether `segmentation_artifact.joblib` is loaded. |
| `GET` | `/segments/profiles` | Returns centroid averages, recommended actions, and the 95th-percentile outlier threshold for all clusters. |
| `POST` | `/segment/predict` | Scores a single customer's RFM JSON payload and returns persona, centroid distance, outlier flag, 2D PCA coordinates, and recommended action. |
| `POST` | `/segment/batch` | Accepts a `.csv` file (`recency_days`, `frequency`, `monetary_value`), runs vectorized predictions, and returns a downloadable segmented CSV. |

### Example Request (`POST /segment/predict`)
```json
{
  "recency_days": 12,
  "frequency": 15,
  "monetary_value": 2400.50
}
```

### Example Response
```json
{
  "cluster_id": 2,
  "persona": "VIP Loyalist",
  "confidence_distance": 0.421,
  "is_outlier": false,
  "pca_coordinates": {
    "x": 1.852,
    "y": -0.341
  },
  "recommended_action": "Offer early access to new products and exclusive loyalty rewards"
}
```

---

## Key ML Engineering Concepts Demonstrated

* **Pipeline Integrity:** Bundling `PowerTransformer`, `StandardScaler`, `KMeans`, and `PCA` inside one `joblib` artifact ensures incoming API requests undergo the exact same preprocessing as training data.
* **Why K-Means Runs Before PCA:** Clustering operates on the full 3D scaled RFM space to avoid losing information; PCA is fitted separately solely to project points onto 2D `(x, y)` coordinates for visualization.
* **Centroid Distance & Outlier Detection:** Because K-Means forces every point into its nearest cluster, measuring Euclidean distance against the 95th-percentile training cutoff flags anomalous customers (`is_outlier: true`).

---

## Tech Stack

* **Machine Learning:** Scikit-Learn (`PowerTransformer`, `StandardScaler`, `KMeans`, `PCA`), NumPy, Pandas, Joblib
* **Backend:** FastAPI, Pydantic, Uvicorn
* **Frontend & Visualization:** Streamlit, Matplotlib, Requests
