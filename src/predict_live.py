import os
import requests
import pandas as pd
from datetime import datetime
import time
from dotenv import load_dotenv

load_dotenv()

from predict import predict, predict_proba, load_artifacts


WAQI_API_KEY = os.getenv("WAQI_API_KEY")

BASE_URL = "https://api.waqi.info/feed/delhi/"


def fetch_delhi_data():
    if not WAQI_API_KEY:
        raise Exception("WAQI_API_KEY not set")

    params = {
        "token": WAQI_API_KEY
    }

    max_retries = 3
    retry_delay = 2 # seconds
    
    for attempt in range(max_retries):
        try:
            res = requests.get(
                BASE_URL,
                params=params,
                timeout=15
            )
            res.raise_for_status()
            data = res.json()
            if data.get("status") != "ok":
                raise Exception(f"WAQI API returned error: {data.get('data')}")
            
            data_node = data["data"]
            iaqi = data_node.get("iaqi", {})
            station_name = data_node.get("city", {}).get("name", "Unknown Station")
            last_updated = data_node.get("time", {}).get("s", "Unknown Time")

            values = {"station": station_name, "time": last_updated}

            # Map WAQI parameters to the expected names
            param_mapping = {
                "pm25": "pm25",
                "pm10": "pm10",
                "co": "co",
                "no2": "no2",
                "o3": "o3",
                "so2": "so2",
                "nh3": "nh3",
                "no": "no"
            }

            for waqi_param, model_param in param_mapping.items():
                if waqi_param in iaqi:
                    values[model_param] = iaqi[waqi_param]["v"]
                else:
                    values[model_param] = 0
                    
            # Safety check: PM10 must be >= PM2.5
            if values.get("pm10", 0) < values.get("pm25", 0):
                values["pm10"] = values["pm25"]
                    
            # Try to extract wind from iaqi if available
            if "w" in iaqi:
                values["wind_speed"] = iaqi["w"]["v"]
            if "wd" in iaqi:
                values["wind_dir"] = iaqi["wd"]["v"]
                
            return values
            
        except (requests.exceptions.RequestException, Exception) as e:
            if attempt < max_retries - 1:
                print(f"Connection attempt {attempt+1} failed ({e}). Retrying in {retry_delay}s...")
                time.sleep(retry_delay)
                retry_delay *= 2
            else:
                print(f"Critical Error: Failed to connect to WAQI API after {max_retries} attempts.")
                if "getaddrinfo failed" in str(e):
                    print("Hint: This looks like a DNS/Internet connection issue. Please check your network.")
                raise e

def predict_live_delhi():
    try:
        values = fetch_delhi_data()
    except Exception:
        return

    df = pd.DataFrame([{
        "date": datetime.utcnow(),

        "pm2_5": values.get("pm25", 0),
        "pm10": values.get("pm10", 0),
        "co": values.get("co", 0),
        "no2": values.get("no2", 0),
        "o3": values.get("o3", 0),
        "so2": values.get("so2", 0),
        "nh3": values.get("nh3", 0),
        "no": values.get("no", 0),

        "wind_speed": 0,
        "wind_dir": 0,
        "fire_count": 0,
    }])

    label = predict(df)[0]
    probs = predict_proba(df)[0]
    _, encoder, _ = load_artifacts()

    station = values.get("station", "Delhi")
    update_time = values.get("time", "Unknown")

    source_percentages = {
        source: f"{prob:.2%}" for source, prob in zip(encoder.classes_, probs)
    }

    print(f"\n--- Station: {station} ---")
    print(f"Station Last Updated: {update_time}")
    print(f"Report Generated At: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"PM2.5: {values.get('pm25', 0):.1f} | PM10: {values.get('pm10', 0):.1f}")
    print(f"NO2: {values.get('no2', 0):.1f} | SO2: {values.get('so2', 0):.1f} | NH3: {values.get('nh3', 0):.1f}")
    if values.get("wind_speed", 0) == 0:
        print("Note: Wind sensor data unavailable from station, using fallback 0.")
    
    print(f"\nPredicted Pollution Source: {label.upper()}")
    print(f"Confidence: {probs.max():.2%}")
    print(f"Probabilities: {source_percentages}")


if __name__ == "__main__":
    predict_live_delhi()
