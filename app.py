import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import pandas as pd
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_f1_pipeline.pkl"

FEATURES = [
    "race_lap_mean_prev",
    "prev_lap_milliseconds",
    "lng",
    "circuit_altitude_m",
    "lat",
    "year",
]

FIELD_LABELS = {
    "race_lap_mean_prev": "Promedio previo de la vuelta en la carrera (ms)",
    "prev_lap_milliseconds": "Tiempo de la vuelta anterior (ms)",
    "lng": "Longitud del circuito",
    "circuit_altitude_m": "Altitud del circuito (m)",
    "lat": "Latitud del circuito",
    "year": "Anio de la carrera",
}

FIELD_HELP = {
    "race_lap_mean_prev": "Ejemplo: 91000",
    "prev_lap_milliseconds": "Ejemplo: 89500",
    "lng": "Rango esperado: -180 a 180",
    "circuit_altitude_m": "Ejemplo: 700",
    "lat": "Rango esperado: -90 a 90",
    "year": "Ejemplo: 2023",
}


app = Flask(__name__)
model = None
model_error = None


def load_model():
    global model, model_error

    if model is not None or model_error is not None:
        return model

    if not MODEL_PATH.exists():
        model_error = (
            "El archivo modelo_f1_pipeline.pkl todavia no existe en render_app/. "
            "Generalo desde la libreta antes de hacer predicciones reales."
        )
        return None

    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        model_error = f"No se pudo cargar el modelo: {exc}"
        return None

    return model


def parse_inputs(form):
    values = {}
    errors = []

    for feature in FEATURES:
        raw_value = form.get(feature, "").strip()
        if raw_value == "":
            errors.append(f"El campo '{FIELD_LABELS[feature]}' es obligatorio.")
            continue

        try:
            values[feature] = float(raw_value)
        except ValueError:
            errors.append(f"El campo '{FIELD_LABELS[feature]}' debe ser numerico.")

    if errors:
        return values, errors

    if values["race_lap_mean_prev"] <= 0:
        errors.append("El promedio previo de vuelta debe ser mayor que cero.")
    if values["prev_lap_milliseconds"] <= 0:
        errors.append("El tiempo de la vuelta anterior debe ser mayor que cero.")
    if not -180 <= values["lng"] <= 180:
        errors.append("La longitud debe estar entre -180 y 180.")
    if not -90 <= values["lat"] <= 90:
        errors.append("La latitud debe estar entre -90 y 90.")
    if not -500 <= values["circuit_altitude_m"] <= 6000:
        errors.append("La altitud del circuito debe estar entre -500 y 6000 metros.")
    if not 1950 <= values["year"] <= 2100:
        errors.append("El anio debe estar entre 1950 y 2100.")

    values["year"] = int(values["year"])
    return values, errors


def format_lap_time(milliseconds):
    total_ms = int(round(milliseconds))
    minutes = total_ms // 60000
    seconds = (total_ms % 60000) // 1000
    ms = total_ms % 1000
    return f"{minutes}:{seconds:02d}.{ms:03d}"


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    errors = []
    values = {feature: "" for feature in FEATURES}

    if request.method == "POST":
        values, errors = parse_inputs(request.form)
        current_model = load_model()

        if model_error:
            errors.append(model_error)

        if not errors and current_model is not None:
            input_df = pd.DataFrame([[values[feature] for feature in FEATURES]], columns=FEATURES)
            predicted_ms = float(current_model.predict(input_df)[0])

            prediction = {
                "milliseconds": round(predicted_ms, 2),
                "seconds": round(predicted_ms / 1000, 3),
                "formatted": format_lap_time(predicted_ms),
            }

    else:
        load_model()

    return render_template(
        "index.html",
        features=FEATURES,
        labels=FIELD_LABELS,
        help_text=FIELD_HELP,
        values=values,
        prediction=prediction,
        errors=errors,
        model_ready=model is not None,
        model_error=model_error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
