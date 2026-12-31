import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# CHECK THESE codes against the encoding in your training notebook.
# They assume LabelEncoder (alphabetical order).
EDUCATION = {"Graduate": 0, "High school": 1, "No formal education": 2, "Postgraduate": 3}
EMPLOYMENT = {"Employed": 0, "Retired": 1, "Student": 2, "Unemployed": 3}
STAGE = {"Gestational": 0, "No diabetes": 1, "Pre-diabetes": 2, "Type 1": 3, "Type 2": 4}
FAMILY = {"No": 0, "Yes": 1}

# name: (label, options) for dropdowns, (label, min, max, step) for numbers
GROUPS = {
    "About you": {
        "age": ("Age (years)", 1, 120, 1),
        "education_level": ("Education", EDUCATION),
        "employment_status": ("Employment", EMPLOYMENT),
        "family_history_diabetes": ("Family history of diabetes", FAMILY),
    },
    "Body and blood pressure": {
        "bmi": ("BMI", 10, 70, 0.1),
        "waist_to_hip_ratio": ("Waist-to-hip ratio", 0.4, 1.8, 0.01),
        "systolic_bp": ("Systolic BP (mmHg)", 70, 250, 1),
        "diastolic_bp": ("Diastolic BP (mmHg)", 40, 150, 1),
    },
    "Lab report": {
        "cholesterol_total": ("Total cholesterol (mg/dL)", 50, 500, 1),
        "ldl_cholesterol": ("LDL cholesterol (mg/dL)", 20, 400, 1),
        "triglycerides": ("Triglycerides (mg/dL)", 20, 1000, 1),
        "glucose_fasting": ("Fasting glucose (mg/dL)", 40, 500, 1),
        "glucose_postprandial": ("Glucose after meal (mg/dL)", 40, 600, 1),
        "insulin_level": ("Insulin (µU/mL)", 0, 300, 0.1),
        "hba1c": ("HbA1c (%)", 3, 18, 0.1),
        "diabetes_risk_score": ("Diabetes risk score", 0, 100, 0.1),
        "diabetes_stage": ("Diabetes stage", STAGE),
    },
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diabetes prediction</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{--teal:#0b4f55;--mint:#e6f6f1;--sun:#ffc145;--coral:#c93c32;--green:#137a52;--ink:#15292c}
*{box-sizing:border-box}
body{margin:0;background:var(--mint);color:var(--ink);font-family:Sora,system-ui,sans-serif}
header{background:var(--teal);color:#fff;padding:40px 20px 80px;text-align:center}
h1{margin:0 0 8px;font-size:2rem}
header p{margin:0;color:#bfe5da}
main{max-width:920px;margin:-50px auto 30px;padding:0 16px}
.card{background:#fff;border-radius:16px;padding:24px;margin-bottom:18px;box-shadow:0 8px 24px #0b4f5522}
fieldset{border:0;border-top:5px solid var(--sun)}
legend{float:left;width:100%;font-weight:700;font-size:1.15rem;color:var(--teal);margin-bottom:16px}
.grid{clear:both;display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px}
label{display:flex;flex-direction:column;justify-content:space-between;gap:6px;font-size:.85rem;font-weight:600}
input,select{width:100%;padding:11px;border:2px solid #cfe5df;border-radius:8px;font:inherit;background:#fbfefd}
input:focus,select:focus{outline:3px solid var(--sun);border-color:var(--teal)}
button{width:100%;padding:16px;border:0;border-radius:10px;background:var(--teal);color:#fff;font:700 1.05rem Sora,sans-serif;cursor:pointer}
button:hover{background:#08393e}
.result{color:#fff;text-align:center}
.high{background:var(--coral)} .low{background:var(--green)}
.result strong{display:block;font-size:1.6rem;margin-bottom:6px}
small{display:block;text-align:center;color:#47666a}
</style>
</head>
<body>
<header><h1>Diabetes prediction</h1><p>Enter your details and lab values.</p></header>
<main>
{% if result %}
<div class="card result {{ result.css }}" role="status">
  <strong>{{ result.title }}</strong>Model probability of diabetes: {{ result.prob }}%
</div>
{% endif %}
{% if error %}<div class="card result high" role="alert">{{ error }}</div>{% endif %}
<form method="post">
{% for group, fields in groups.items() %}
<fieldset class="card"><legend>{{ group }}</legend><div class="grid">
{% for name, f in fields.items() %}
<label>{{ f[0] }}
{% if f|length == 2 %}
<select name="{{ name }}" required>
<option value="">Select</option>
{% for text in f[1] %}<option {% if values.get(name) == text %}selected{% endif %}>{{ text }}</option>{% endfor %}
</select>
{% else %}
<input type="number" name="{{ name }}" min="{{ f[1] }}" max="{{ f[2] }}" step="any" value="{{ values.get(name, '') }}" required>
{% endif %}
</label>
{% endfor %}
</div></fieldset>
{% endfor %}
<button type="submit">Predict</button>
</form>
<p><small>For learning purposes only. This is not a medical diagnosis.</small></p>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            row = {}
            for fields in GROUPS.values():
                for name, f in fields.items():
                    raw = request.form[name]
                    if len(f) == 2:
                        row[name] = f[1][raw]
                    else:
                        value = float(raw)
                        if not f[1] <= value <= f[2]:
                            raise ValueError
                        row[name] = value
            X = pd.DataFrame([row])[list(model.feature_names_in_)]
            prob = model.predict_proba(X)[0][1]
            positive = model.predict(X)[0] == 1
            result = {
                "css": "high" if positive else "low",
                "title": "Diabetes likely" if positive else "Diabetes unlikely",
                "prob": round(float(prob) * 100, 1),
            }
        except (KeyError, ValueError):
            error = "Some values are missing or out of range. Please check the form."
    return render_template_string(PAGE, groups=GROUPS, values=request.form,
                                  result=result, error=error)


if __name__ == "__main__":
    app.run()