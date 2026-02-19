"""
Entry point to run the full pipeline: load data, preprocess, label, train, evaluate.
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

from config import ensure_artifacts_dir
from preprocessing import preprocess, get_feature_columns
from label_generation import add_labels
from train import run_training
from evaluate import evaluate_on_data, run_classification_report, load_model_and_encoder

try:
    from fetch_live_data import fetch_delhi_aqi, fetch_latest_single_reading
    LIVE_DATA_AVAILABLE = True
except ImportError:
    LIVE_DATA_AVAILABLE = False
    print("Warning: Live data fetching not available. Install openaq: pip install openaq")


def load_data(path: str) -> pd.DataFrame:
    """
    Load dataset from CSV. Expected columns: date, PM (pm2_5/PM25, pm10/PM10),
    gaseous pollutants (co, no, no2, o3, so2, nh3). Optional: wind_dir,
    wind_speed, fire_count.

    Args:
        path: Path to CSV file.

    Returns:
        DataFrame with raw observations.
    """
    df = pd.read_csv(path)
    required = ["date"]
    pm_cols = ["pm2_5", "PM25", "pm25"]
    pm10_cols = ["pm10", "PM10"]
    has_pm = any(c in df.columns for c in pm_cols) and any(c in df.columns for c in pm10_cols)
    if not has_pm:
        raise ValueError("CSV must have PM columns (pm2_5/PM25 and pm10/PM10)")
    return df


def run_pipeline(
    data_path: str = None,
    evaluate: bool = True,
    use_live_data: bool = False,
) -> pd.DataFrame:
    """
    Run full pipeline: load -> preprocess -> generate labels -> train -> evaluate.

    Args:
        data_path: Path to CSV with date, PM25, PM10, wind_dir, wind_speed,
                   fire_count. Ignored if use_live_data=True.
        evaluate: If True, run evaluation (classification report + importance plot).
        use_live_data: If True, fetch data from OpenAQ API instead of CSV.

    Returns:
        Preprocessed DataFrame with features and labels (for inspection).
    """
    ensure_artifacts_dir()
    if use_live_data:
        if not LIVE_DATA_AVAILABLE:
            raise ImportError(
                "Live data fetching requires openaq package. "
                "Install with: pip install openaq python-dotenv"
            )
        print("\n=== Fetching Live Data from WAQI API ===")
        try:
            df = fetch_delhi_aqi(hours_back=168, use_historical_fallback=True)
            print(f"Fetched {len(df)} records from WAQI\n")
        except Exception as e:
            print(f"Error fetching live data: {e}")
            print("Falling back to CSV data...")
            if data_path is None:
                raise ValueError(
                    "Live data fetch failed and no CSV path provided. "
                    "Please provide data_path or fix API configuration."
                )
            df = load_data(data_path)
            df, _ = preprocess(df) # Only preprocess if falling back to raw CSV
            
        # For live data, predict directly (predict() handles its own preprocessing)
        from predict import predict, predict_proba
        from evaluate import load_model_and_encoder
        _, encoder = load_model_and_encoder()
        predictions = predict(df)
        probabilities = predict_proba(df)
        
        print("=== Live Pollution Source Predictions ===")
        for i, (pred, probs) in enumerate(zip(predictions, probabilities)):
            print(f"Record {i+1}: {pred.upper()} (confidence: {probs.max():.2%})")
            top3 = sorted(zip(encoder.classes_, probs), key=lambda x: x[1], reverse=True)[:3]
            print(f"  Top 3: {', '.join(f'{cls}: {prob:.1%}' for cls, prob in top3)}")
        return df

    # Full pipeline: Load -> Label -> Preprocess -> Train -> Evaluate
    print("\n=== Running Source Identification Pipeline ===")
    df = load_data(data_path)
    df = add_labels(df)
    df, scaler = preprocess(df)
    
    model, encoder, X_test, y_test = run_training(df, scaler=scaler)
    
    if evaluate:
        print("\n=== Evaluating Model ===")
        evaluate_on_data(X_test, y_test)
        run_classification_report(X_test, y_test, model, encoder)
    
    print("\nPipeline completed. Model saved to artifacts/")
    return df


def main():
    """Parse arguments and run the pipeline."""
    parser = argparse.ArgumentParser(
        description="Air pollution source identification: train and evaluate."
    )
    parser.add_argument(
        "data_path",
        nargs="?",
        default=None,
        help="Path to CSV with date, PM25, PM10, wind_dir, wind_speed, fire_count.",
    )
    parser.add_argument(
        "--no-evaluate",
        action="store_true",
        help="Skip evaluation after training.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic data and run pipeline (for testing).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Fetch live data from OpenAQ API instead of CSV file.",
    )
    args = parser.parse_args()

    if args.synthetic:
        np.random.seed(42)
        n = 1000
        # Distribution: Traffic 48%, Road Dust 15%, Industry 9%, Construction 8%, Stubble 5%, Mixed 15%
        # total = 1000
        
        all_dfs = []
        
        # Traffic (480 samples) - Baseline for Delhi
        t_count = 480
        m = np.random.choice(range(1, 13), size=t_count)
        df_t = pd.DataFrame({
            "date": pd.to_datetime([f"2023-{mo:02d}-{(i % 28) + 1}" for i, mo in enumerate(m)]),
            "PM25": np.random.uniform(60, 200, t_count),
            "PM10": np.random.uniform(100, 300, t_count), # ratio > 0.5
            "fire_count": np.zeros(t_count),
            "no2": np.random.uniform(20, 120, t_count), # Above baseline
            "so2": np.random.uniform(2, 12, t_count), # Below industry
            "nh3": np.random.uniform(5, 20, t_count), # Below stubble
            "co": np.random.uniform(500, 1500, t_count),
            "no": np.random.uniform(2, 40, t_count),
            "o3": np.random.uniform(10, 50, t_count),
            "wind_speed": np.random.uniform(2, 8, t_count),
            "wind_dir": np.random.uniform(0, 360, t_count),
        })
        df_t["PM10"] = df_t["PM25"] / np.random.uniform(0.55, 0.8, t_count)
        all_dfs.append(df_t)

        # Road Dust (150 samples) - Coarse particles
        rd_count = 150
        m = np.random.choice(range(1, 13), size=rd_count)
        df_rd = pd.DataFrame({
            "date": pd.to_datetime([f"2023-{mo:02d}-{(i % 28) + 1}" for i, mo in enumerate(m)]),
            "PM10": np.random.uniform(250, 600, rd_count),
            "fire_count": np.zeros(rd_count),
            "no2": np.random.uniform(5, 30, rd_count),
            "so2": np.random.uniform(2, 8, rd_count),
            "nh3": np.random.uniform(2, 12, rd_count),
            "co": np.random.uniform(300, 1000, rd_count),
            "no": np.random.uniform(1, 10, rd_count),
            "o3": np.random.uniform(20, 70, rd_count),
            "wind_speed": np.random.uniform(5, 12, rd_count),
            "wind_dir": np.random.uniform(0, 360, rd_count),
        })
        df_rd["PM25"] = df_rd["PM10"] * np.random.uniform(0.15, 0.3, rd_count)
        all_dfs.append(df_rd)

        # Industry (90 samples) - High SO2
        i_count = 90
        m = np.random.choice(range(1, 13), size=i_count)
        df_i = pd.DataFrame({
            "date": pd.to_datetime([f"2023-{mo:02d}-{(i % 28) + 1}" for i, mo in enumerate(m)]),
            "PM25": np.random.uniform(50, 250, i_count),
            "PM10": np.random.uniform(150, 450, i_count),
            "fire_count": np.zeros(i_count),
            "no2": np.random.uniform(10, 40, i_count),
            "so2": np.random.uniform(15, 60, i_count), # High SO2
            "nh3": np.random.uniform(2, 15, i_count),
            "co": np.random.uniform(400, 2000, i_count),
            "no": np.random.uniform(5, 30, i_count),
            "o3": np.random.uniform(5, 40, i_count),
            "wind_speed": np.random.uniform(2, 6, i_count),
            "wind_dir": np.random.uniform(0, 360, i_count),
        })
        all_dfs.append(df_i)

        # Construction (80 samples) - Seasonal coarse particles
        c_count = 80
        m = np.random.choice([2, 3, 4, 5, 6, 10, 11, 12], size=c_count)
        df_c = pd.DataFrame({
            "date": pd.to_datetime([f"2023-{mo:02d}-{(i % 28) + 1}" for i, mo in enumerate(m)]),
            "PM10": np.random.uniform(200, 450, c_count),
            "fire_count": np.zeros(c_count),
            "no2": np.random.uniform(40, 65, c_count),
            "so2": np.random.uniform(5, 12, c_count),
            "nh3": np.random.uniform(5, 20, c_count),
            "co": np.random.uniform(600, 1200, c_count),
            "no": np.random.uniform(10, 50, c_count),
            "o3": np.random.uniform(10, 50, c_count),
            "wind_speed": np.random.uniform(2, 8, c_count),
            "wind_dir": np.random.uniform(0, 360, c_count),
        })
        df_c["PM25"] = df_c["PM10"] * np.random.uniform(0.35, 0.44, c_count)
        all_dfs.append(df_c)

        # Stubble (100 samples) - Seasonal biomass
        s_count = 100
        m = np.random.choice([10, 11], size=s_count)
        df_s = pd.DataFrame({
            "date": pd.to_datetime([f"2023-{mo:02d}-{(i % 28) + 1}" for i, mo in enumerate(m)]),
            "PM25": np.random.uniform(250, 600, s_count),
            "PM10": np.random.uniform(300, 800, s_count),
            "fire_count": np.random.uniform(5, 30, s_count),
            "no2": np.random.uniform(10, 30, s_count),
            "so2": np.random.uniform(5, 12, s_count),
            "nh3": np.random.uniform(30, 100, s_count), # High NH3
            "co": np.random.uniform(1000, 4000, s_count),
            "no": np.random.uniform(2, 20, s_count),
            "o3": np.random.uniform(10, 80, s_count),
            "wind_speed": np.random.uniform(1, 5, s_count),
            "wind_dir": np.random.uniform(0, 360, s_count),
        })
        all_dfs.append(df_s)

        # Mixed (100 samples) - Low values / Fallback
        mi_count = 100
        m = np.random.choice(range(1, 13), size=mi_count)
        df_mi = pd.DataFrame({
            "date": pd.to_datetime([f"2023-{mo:02d}-{(i % 28) + 1}" for i, mo in enumerate(m)]),
            "PM25": np.random.uniform(10, 80, mi_count),
            "PM10": np.random.uniform(20, 100, mi_count),
            "fire_count": np.zeros(mi_count),
            "no2": np.random.uniform(2, 12, mi_count), # Below Traffic baseline
            "so2": np.random.uniform(1, 10, mi_count),
            "nh3": np.random.uniform(1, 12, mi_count),
            "co": np.random.uniform(100, 800, mi_count),
            "no": np.random.uniform(1, 10, mi_count),
            "o3": np.random.uniform(5, 40, mi_count),
            "wind_speed": np.random.uniform(5, 15, mi_count),
            "wind_dir": np.random.uniform(0, 360, mi_count),
        })
        all_dfs.append(df_mi)

        df = pd.concat(all_dfs).sample(frac=1).reset_index(drop=True)
        synthetic_path = os.path.join(ensure_artifacts_dir(), "synthetic_data.csv")
        df.to_csv(synthetic_path, index=False)
        data_path = synthetic_path
    elif args.live:
        data_path = None
    elif args.data_path is None:
        print("Provide data_path, use --synthetic, or use --live for OpenAQ API.", file=sys.stderr)
        sys.exit(1)
    else:
        data_path = args.data_path

    run_pipeline(
        data_path=data_path,
        evaluate=not args.no_evaluate,
        use_live_data=args.live,
    )


if __name__ == "__main__":
    main()
