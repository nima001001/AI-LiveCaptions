from flask import Flask, jsonify

app = Flask(__name__)

current_text = ""


@app.route("/")
def home():
    return "AI Live Captions Server"


@app.route("/caption")
def caption():
    return jsonify({"text": current_text})


def update_caption(text):
    global current_text
    current_text = text


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
