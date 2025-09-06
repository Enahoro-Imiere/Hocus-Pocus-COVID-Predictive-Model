from flask import Flask, request, jsonify, render_template_string
import joblib, pandas as pd

app = Flask(__name__)
model = joblib.load('best_model.joblib')

HTML_FORM = """
<!DOCTYPE html>
<html>
<head><title>COVID Prediction</title></head>
<body>
  <h2>COVID Risk Prediction</h2>
  <form method="post" action="/predict_form">
    {% for col in cols %}
      <label>{{col}}:</label>
      <input type="text" name="{{col}}" /><br>
    {% endfor %}
    <input type="submit" value="Predict">
  </form>
  {% if prediction %}
  <h3>Prediction: {{prediction}}</h3>
  {% endif %}
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_FORM, cols=model.feature_names_in_, prediction=None)

@app.route('/predict_form', methods=['POST'])
def predict_form():
    data = {col: request.form[col] for col in model.feature_names_in_}
    X = pd.DataFrame([data])
    pred = model.predict(X)
    return render_template_string(HTML_FORM, cols=model.feature_names_in_, prediction=pred.tolist())

@app.route('/predict', methods=['POST'])
def predict_api():
    data = request.get_json()
    X = pd.DataFrame([data])
    pred = model.predict(X)
    return jsonify({'prediction': pred.tolist()})

if __name__ == '__main__':
    app.run(debug=True)
