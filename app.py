from flask import Flask, render_template, request
import pickle
import numpy as np
import tensorflow as tf
load_model = tf.keras.models.load_model
pad_sequences = tf.keras.preprocessing.sequence.pad_sequences

app = Flask(__name__)

# Load model
model = load_model("sentiment_model.h5")
# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_LEN = 200

def predict_sentiment(review):
    seq = tokenizer.texts_to_sequences([review])
    padded = pad_sequences(seq, maxlen=MAX_LEN)
    pred = model.predict(padded)

    if pred[0][0] > 0.5:
        return "Positive "
    else:
        return "Negative "

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    review = request.form['review']
    result = predict_sentiment(review)
    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True, port=5001)