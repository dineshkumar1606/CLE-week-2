import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler


def generate_synthetic_rfm(n_samples: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_samples // 4

    vip = pd.DataFrame({
        "recency_days": rng.integers(1, 20, n),
        "frequency": rng.integers(12, 35, n),
        "monetary_value": rng.uniform(1800, 6000, n),
    })
    loyal = pd.DataFrame({
        "recency_days": rng.integers(15, 60, n),
        "frequency": rng.integers(5, 14, n),
        "monetary_value": rng.uniform(600, 1900, n),
    })
    at_risk = pd.DataFrame({
        "recency_days": rng.integers(90, 240, n),
        "frequency": rng.integers(3, 10, n),
        "monetary_value": rng.uniform(400, 1500, n),
    })
    casual = pd.DataFrame({
        "recency_days": rng.integers(40, 150, n),
        "frequency": rng.integers(1, 4, n),
        "monetary_value": rng.uniform(30, 350, n),
    })

    df = pd.concat([vip, loyal, at_risk, casual], ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def build_persona_profiles(df: pd.DataFrame, labels: np.ndarray) -> dict:
    temp = df.copy()
    temp["cluster_id"] = labels
    summary = temp.groupby("cluster_id")[["recency_days", "frequency", "monetary_value"]].mean()

    # Rank clusters to assign deterministic personas regardless of K-Means ID order
    summary["score"] = (
        summary["monetary_value"].rank(pct=True)
        + summary["frequency"].rank(pct=True)
        - summary["recency_days"].rank(pct=True)
    )
    ordered_ids = summary.sort_values("score", ascending=False).index.tolist()

    persona_templates = [
        ("VIP Loyalist", "Offer early access to new products and exclusive loyalty rewards"),
        ("Core Regular", "Encourage higher order value with personalized bundles"),
        ("At-Risk Shopper", "Trigger a win-back campaign with a time-limited discount"),
        ("Low-Engagement / Casual", "Nurture with low-friction onboarding and welcome offers"),
    ]

    profiles = {}
    for rank, cid in enumerate(ordered_ids):
        name, action = persona_templates[rank]
        row = summary.loc[cid]
        profiles[int(cid)] = {
            "cluster_id": int(cid),
            "persona": name,
            "recommended_action": action,
            "avg_recency_days": round(float(row["recency_days"]), 1),
            "avg_frequency": round(float(row["frequency"]), 1),
            "avg_monetary_value": round(float(row["monetary_value"]), 2),
        }
    return profiles


def main():
    df = generate_synthetic_rfm()
    features = ["recency_days", "frequency", "monetary_value"]
    X = df[features]

    # PowerTransformer reduces skewness in spend; StandardScaler gives equal weight to R, F, M
    preprocessor = Pipeline([
        ("power", PowerTransformer(method="yeo-johnson")),
        ("scaler", StandardScaler()),
    ])
    X_scaled = preprocessor.fit_transform(X)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_scaled)

    # Calculate 95th percentile centroid distance as a simple outlier/drift threshold
    distances = np.linalg.norm(X_scaled - kmeans.cluster_centers_[labels], axis=1)
    outlier_threshold = float(np.percentile(distances, 95))

    profiles = build_persona_profiles(df, labels)

    artifact = {
        "features": features,
        "preprocessor": preprocessor,
        "kmeans": kmeans,
        "pca": pca,
        "profiles": profiles,
        "outlier_threshold": round(outlier_threshold, 3),
    }

    joblib.dump(artifact, "segmentation_artifact.joblib")
    print("Saved segmentation_artifact.joblib")
    for cid, info in profiles.items():
        print(f"Cluster {cid} -> {info['persona']} (R={info['avg_recency_days']}, F={info['avg_frequency']}, M=${info['avg_monetary_value']})")


if __name__ == "__main__":
    main()