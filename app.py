import os
import logging
from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from health_tips import HEALTH_TIPS
except Exception:
    HEALTH_TIPS = {
        "default": "Maintain a balanced diet, regular exercise, avoid smoking, and get routine health checks."
    }

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_ROOT, "model")

UCI_MODEL_PATH = os.path.join(MODEL_DIR, "model_uci.pkl")
FRAM_MODEL_PATH = os.path.join(MODEL_DIR, "model_fram.pkl")
META_MODEL_PATH = os.path.join(MODEL_DIR, "meta_model.pkl")

WHO_LINK = "https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)"

app = Flask(__name__, static_folder="static", template_folder="templates")

def normalize_key(s):
    """Normalize a key (remove spaces, punctuation, lowercase) to compare reliably."""
    if s is None:
        return ""
    s = str(s)
    import re
    return re.sub(r"[^a-z0-9]", "", s.lower())


def to_number(v):
    """Convert form string to int/float where possible, else return 0 for empty."""
    if v is None:
        return 0
    if isinstance(v, (int, float)):
        return v
    s = str(v).strip()
    if s == "":
        return 0
    if s.lower() in ("true", "yes", "y", "1"):
        return 1
    if s.lower() in ("false", "no", "n", "0"):
        return 0
    try:
        if "." in s:
            return float(s)
        return int(s)
    except:
        try:
            return float(s)
        except:
            return 0


# ----------------------------
# Load models (must exist)
# ----------------------------
if not os.path.exists(UCI_MODEL_PATH):
    raise FileNotFoundError(f"UCI model not found at {UCI_MODEL_PATH}")
if not os.path.exists(FRAM_MODEL_PATH):
    raise FileNotFoundError(f"Framingham model not found at {FRAM_MODEL_PATH}")
if not os.path.exists(META_MODEL_PATH):
    raise FileNotFoundError(f"Meta-model not found at {META_MODEL_PATH}")

logger.info("Loading models...")
rf_uci = joblib.load(UCI_MODEL_PATH)
rf_fram = joblib.load(FRAM_MODEL_PATH)
meta_model = joblib.load(META_MODEL_PATH)
logger.info("Models loaded.")

# Attempt to read expected feature names (robust)
try:
    uci_features = [str(x) for x in rf_uci.feature_names_in_]
except Exception:
    # Fallback: if feature_names_in_ missing, try to find `feature_names_in_` attr in nested
    logger.warning(
        "rf_uci.feature_names_in_ missing — using empty feature list fallback.")
    uci_features = []

try:
    fram_features = [str(x) for x in rf_fram.feature_names_in_]
except Exception:
    logger.warning(
        "rf_fram.feature_names_in_ missing — using empty feature list fallback.")
    fram_features = []

# ----------------------------
# Form name ↔ model column mappings
# ----------------------------
FORM_TO_MODEL = {
    # UCI model inputs (form_name -> model_col_name)
    "age": "age",
    "sex": "sex",
    "chestPainType": "chest pain type",
    "restingBpS": "resting bp s",
    "cholesterol": "cholesterol",
    "fastingBloodSugar": "fasting blood sugar",
    "restingEcg": "resting ecg",
    "maxHeartRate": "max heart rate",
    "exerciseAngina": "exercise angina",
    "oldpeak": "oldpeak",
    "stSlope": "ST slope",

    # Framingham form -> model column
    "education": "education",
    "currentSmoker": "currentSmoker",
    "cigsPerDay": "cigsPerDay",
    "BPMeds": "BPMeds",
    "prevalentStroke": "prevalentStroke",
    "prevalentHyp": "prevalentHyp",
    "diabetes": "diabetes",
    "totChol": "totChol",
    "sysBP": "sysBP",
    "diaBP": "diaBP",
    "BMI": "BMI",
    "heartRate": "heartRate",
    # note: keep keys as in your form names
}

# Invert to model_col -> form_name
MODEL_TO_FORM = {v: k for k, v in FORM_TO_MODEL.items()}
# special-case mapping for common model column name 'male' -> form 'sex'
MODEL_TO_FORM.setdefault("male", "sex")

# Build normalized lookup tables to accept varied key formats (camelCase, spaces, hyphens)
NORMALIZED_MODEL_TO_FORM = {normalize_key(
    k): v for k, v in MODEL_TO_FORM.items()}
NORMALIZED_FORM_TO_MODEL = {normalize_key(
    k): v for k, v in FORM_TO_MODEL.items()}

# The complete list of form field names we expect from index.html
EXPECTED_FORM_FIELDS = [
    "age", "sex", "education", "currentSmoker", "cigsPerDay", "BPMeds",
    "prevalentStroke", "prevalentHyp", "diabetes", "BMI", "heartRate",
    "sysBP", "diaBP", "restingBpS", "maxHeartRate", "chestPainType",
    "cholesterol", "totChol", "fastingBloodSugar", "restingEcg",
    "exerciseAngina", "oldpeak", "stSlope"
]

# ----------------------------
# Utility: map any incoming key (form or model or variant) -> form-field name used for building inputs
# ----------------------------


def map_key_to_form_field(key):
    """
    Try multiple strategies to map an incoming key to the canonical form-field name.
    Returns None if no mapping found (caller can fallback).
    """
    if key is None:
        return None
    # exact form-field match
    if key in FORM_TO_MODEL:
        return key
    # exact model-col match
    if key in MODEL_TO_FORM:
        return MODEL_TO_FORM[key]
    # normalized checks
    nk = normalize_key(key)
    if nk in NORMALIZED_FORM_TO_MODEL:
        # normalized form key -> model name, but caller wants form name so return original form key
        normalized_form_name = NORMALIZED_FORM_TO_MODEL[nk]
        # normalized_form_name is a model name in this map, we need to return the original form key associated
        # find the form key whose normalized key equals nk
        for form_key in FORM_TO_MODEL.keys():
            if normalize_key(form_key) == nk:
                return form_key
    if nk in NORMALIZED_MODEL_TO_FORM:
        return NORMALIZED_MODEL_TO_FORM[nk]
    # last-ditch: if the normalized key matches a form-field normalized
    for form_key in FORM_TO_MODEL.keys():
        if normalize_key(form_key) == nk:
            return form_key
    return None

# ----------------------------
# Build + prepare DataFrames for each model
# ----------------------------


def build_user_inputs_from_form(form):
    """Collect expected form fields and convert to numeric values (used for regular form POST)."""
    data = {}
    for f in EXPECTED_FORM_FIELDS:
        data[f] = to_number(form.get(f))
    return data


def build_model_dfs(user_inputs):
    """
    Build two DataFrames (1 row) for UCI and Framingham models in the exact
    column order the models expect. Missing columns are filled with 0.
    user_inputs is expected to be keyed by form-field names (e.g. 'restingBpS', 'age', 'BMI').
    """
    # prepare uci dict keyed by model column names
    uci_input = {}
    for col in uci_features:
        # find corresponding form field
        form_key = MODEL_TO_FORM.get(col)
        if form_key:
            uci_input[col] = user_inputs.get(form_key, 0)
        else:
            # fallback: maybe the form used same name
            uci_input[col] = user_inputs.get(col, 0)

    fram_input = {}
    for col in fram_features:
        if col == "male":
            fram_input[col] = user_inputs.get("sex", 0)
            continue
        form_key = MODEL_TO_FORM.get(col)
        if form_key:
            fram_input[col] = user_inputs.get(form_key, 0)
        else:
            fram_input[col] = user_inputs.get(col, 0)

    uci_df = pd.DataFrame([uci_input])
    fram_df = pd.DataFrame([fram_input])

    # ensure columns order matches training models; fill missing with 0
    if uci_features:
        uci_df = uci_df.reindex(columns=uci_features, fill_value=0)
    if fram_features:
        fram_df = fram_df.reindex(columns=fram_features, fill_value=0)

    return uci_df, fram_df

# ----------------------------
# Prediction helpers
# ----------------------------


def get_probabilities(uci_df, fram_df):
    """Return uci_prob, fram_prob as floats (0..1)."""
    try:
        uci_prob = float(rf_uci.predict_proba(uci_df)[0][1])
    except Exception as e:
        logger.exception("Error computing UCI prob, defaulting to 0.0")
        uci_prob = 0.0
    try:
        fram_prob = float(rf_fram.predict_proba(fram_df)[0][1])
    except Exception as e:
        logger.exception("Error computing Framingham prob, defaulting to 0.0")
        fram_prob = 0.0
    return uci_prob, fram_prob


def risk_category(prob):
    if prob < 0.4:
        return "Low Risk"
    elif prob <= 0.6:
        return "Moderate Risk"
    else:
        return "High Risk"


def combine_feature_importances(top_n=10):
    imp_uci = {}
    imp_fram = {}
    try:
        imp_uci = dict(zip(uci_features, rf_uci.feature_importances_))
    except Exception:
        imp_uci = {}
    try:
        imp_fram = dict(zip(fram_features, rf_fram.feature_importances_))
    except Exception:
        imp_fram = {}

    combined = {}
    for k, v in imp_uci.items():
        combined[k] = combined.get(k, 0.0) + float(v)
    for k, v in imp_fram.items():
        combined[k] = combined.get(k, 0.0) + float(v)
    # sort descending
    sorted_feats = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    top_feats = [f for f, _ in sorted_feats[:top_n]]
    return top_feats


def get_value_for_feature_name(feature_name, user_inputs):
    """
    Given a model-style feature name (e.g., 'resting bp s' or 'male'), try to
    extract numeric value from user_inputs (which are keyed by form names).
    Returns 0 if not found.
    """
    # direct mapping via MODEL_TO_FORM
    if feature_name in MODEL_TO_FORM:
        form_key = MODEL_TO_FORM[feature_name]
        return user_inputs.get(form_key, 0)
    # special-case 'male'
    if feature_name == "male" and "sex" in user_inputs:
        return user_inputs.get("sex", 0)
    # try normalized match
    nk = normalize_key(feature_name)
    # check normalized model->form
    if nk in NORMALIZED_MODEL_TO_FORM:
        form_key = NORMALIZED_MODEL_TO_FORM[nk]
        return user_inputs.get(form_key, 0)
    # check normalized match with form field names
    for fk in user_inputs.keys():
        if normalize_key(fk) == nk:
            return user_inputs.get(fk, 0)
    return 0


def get_dynamic_tips(features_list):
    """Return list of dicts: {'feature': name, 'tip': text}."""
    tips_out = []
    for f in features_list:
        # try multiple keys and normalized lookups
        tip = HEALTH_TIPS.get(f) or HEALTH_TIPS.get(
            f.lower()) or HEALTH_TIPS.get(MODEL_TO_FORM.get(f, ""), None)
        if not tip:
            # try normalized match
            nk = normalize_key(f)
            for k, v in HEALTH_TIPS.items():
                if normalize_key(k) == nk:
                    tip = v
                    break
        if not tip:
            tip = HEALTH_TIPS.get("default")
        tips_out.append({"feature": f, "tip": tip})
    return tips_out

# ----------------------------
# Routes
# ----------------------------


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts:
      - standard form POST (from index.html) -> render result.html
      - JSON POST (AJAX from sliders) with { base_inputs: {...}, modified: {...} } -> return JSON
    """
    is_json = request.is_json

    try:
        if is_json:
            payload = request.get_json(force=True)
            base_inputs = payload.get("base_inputs", {}) or {}
            modified = payload.get("modified", {}) or {}

            # start by copying base_inputs (normalize values)
            merged = {}
            for k, v in base_inputs.items():
                merged[k] = to_number(v)

            # now apply modified values (modified keys may be model-style or form-style)
            for k, v in modified.items():
                if k is None:
                    continue
                # 1) direct form-field name
                if k in FORM_TO_MODEL:
                    merged[k] = to_number(v)
                    continue
                # 2) direct model column name
                if k in MODEL_TO_FORM:
                    merged[MODEL_TO_FORM[k]] = to_number(v)
                    continue
                # 3) normalized variations
                mapped = map_key_to_form_field(k)
                if mapped:
                    merged[mapped] = to_number(v)
                    continue
                # 4) fallback: set with raw key (some code paths expect direct model-col keys)
                merged[k] = to_number(v)

            user_inputs = merged
        else:
            # regular form POST
            user_inputs = build_user_inputs_from_form(request.form)

        # build model dfs
        uci_df, fram_df = build_model_dfs(user_inputs)

        # compute probabilities
        uci_prob, fram_prob = get_probabilities(uci_df, fram_df)

        # meta-model expects p_uci and p_fram
        meta_df = pd.DataFrame([[uci_prob, fram_prob]],
                               columns=["p_uci", "p_fram"])
        try:
            final_prob = float(meta_model.predict_proba(meta_df)[0][1])
        except Exception:
            try:
                final_prob = float(meta_model.predict(meta_df)[0])
            except Exception:
                final_prob = round((uci_prob + fram_prob) / 2.0, 4)

        final_cat = risk_category(final_prob)

        # determine top features
        top_features = combine_feature_importances(top_n=10)

        # prepare top_features_values (name = model-style name, value = numeric)
        top_features_with_values = []
        for feat in top_features:
            val = get_value_for_feature_name(feat, user_inputs)
            top_features_with_values.append({"name": feat, "value": val})

        # tips as list of dicts
        tips = get_dynamic_tips(top_features)

        context = {
            "final_prob": round(final_prob, 4),
            "final_cat": final_cat,
            "top_features": top_features,
            "top_features_values": top_features_with_values,
            "base_inputs": user_inputs,
            "tips": tips,
            "who_link": WHO_LINK
        }

        if is_json:
            # JSON response for AJAX updates
            return jsonify({
                "uci_prob": round(uci_prob, 4),
                "fram_prob": round(fram_prob, 4),
                "final_prob": round(final_prob, 4),
                "final_cat": final_cat,
                "top_features": top_features,
                "top_features_values": top_features_with_values,
                "tips": tips
            })
        # Not JSON: render template
        return render_template("result.html", **context)

    except Exception as e:
        logger.exception("Error in /predict")
        # If AJAX, return JSON error
        if request.is_json:
            return jsonify({"error": str(e)}), 500
        # otherwise render a simple error page
        return render_template("error.html", error=str(e)), 500


# ----------------------------
# Run
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
