import requests

def get_weather_forecast(destination: str) -> str:
    """Fetch a short weather forecast for a destination using Open-Meteo (no API key needed)."""
    try:
        # Step 1: Geocode the destination name to lat/lon
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": destination, "count": 1},
            timeout=10
        )
        geo_data = geo_resp.json()

        if not geo_data.get("results"):
            return f"Could not find location data for '{destination}'."

        location = geo_data["results"][0]
        lat, lon = location["latitude"], location["longitude"]

        # Step 2: Get forecast for that location
        forecast_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weathercode",
                "timezone": "auto",
                "forecast_days": 7
            },
            timeout=10
        )
        forecast_data = forecast_resp.json()

        daily = forecast_data.get("daily", {})
        dates = daily.get("time", [])
        max_temps = daily.get("temperature_2m_max", [])
        min_temps = daily.get("temperature_2m_min", [])
        rain_chance = daily.get("precipitation_probability_max", [])

        lines = [f"7-day forecast for {destination}:"]
        for i in range(len(dates)):
            lines.append(
                f"{dates[i]}: {min_temps[i]}°C–{max_temps[i]}°C, "
                f"rain chance {rain_chance[i]}%"
            )

        return "\n".join(lines)

    except Exception as e:
        return f"Could not fetch weather data: {str(e)}"