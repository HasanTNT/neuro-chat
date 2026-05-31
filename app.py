import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, request, jsonify, session, send_from_directory
import json, re, random, datetime, uuid
import numpy as np
from deep_translator import GoogleTranslator
from langdetect import detect

app = Flask(__name__, static_folder="static", template_folder="static")
app.secret_key = "neuro-secret-2024"

# ── Загрузка бота ─────────────────────────────────────────────────────────────

from intents import intents as base_intents

def tokenize(t): return re.findall(r'\w+', t.lower())

def build_vocab(all_intents):
    v = set()
    for i in all_intents:
        for p in i["patterns"]: v.update(tokenize(p))
    return sorted(v)

def bow(tokens, vocab):
    return np.array([1 if w in tokens else 0 for w in vocab], dtype=float)

def sigmoid(x):   return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def softmax(x):   e = np.exp(x - x.max()); return e / e.sum()

class Net:
    def __init__(self, n_in, n_h, n_out):
        self.W1 = np.random.randn(n_in, n_h)
        self.b1 = np.zeros(n_h)
        self.W2 = np.random.randn(n_h, n_out)
        self.b2 = np.zeros(n_out)
    def forward(self, x):
        a1 = sigmoid(x @ self.W1 + self.b1)
        return softmax(a1 @ self.W2 + self.b2)
    def load(self, path):
        d = np.load(path)
        self.W1, self.b1, self.W2, self.b2 = d['W1'], d['b1'], d['W2'], d['b2']
    def train_step(self, x, y, lr=0.05):
        z1 = x @ self.W1 + self.b1; a1 = sigmoid(z1)
        out = softmax(a1 @ self.W2 + self.b2)
        d2 = out - y
        self.W2 -= lr * np.outer(a1, d2); self.b2 -= lr * d2
        d1 = (d2 @ self.W2.T) * (a1 * (1 - a1))
        self.W1 -= lr * np.outer(x, d1); self.b1 -= lr * d1

all_intents = base_intents[:]
vocab = build_vocab(all_intents)
tags  = [i["tag"] for i in all_intents]

net = Net(len(vocab), 32, len(tags))
MODEL = "best_model.npz"
if os.path.exists(MODEL):
    d = np.load(MODEL)
    if d['W1'].shape[0] == len(vocab) and d['W2'].shape[1] == len(tags):
        net.load(MODEL)

LEARNED_FILE = "learned.json"
learned = json.load(open(LEARNED_FILE)) if os.path.exists(LEARNED_FILE) else {}

FACTS = {
    r'capital.*russia|russia.*capital': "The capital of Russia is Moscow.",
    r'capital.*france|france.*capital': "The capital of France is Paris.",
    r'how many planets':                "There are 8 planets in the Solar System.",
    r'speed of light':                  "The speed of light is ~300,000 km/s.",
    r'best.*programming language':      "In my opinion — Python 🐍",
}

def try_math(text):
    expr = re.sub(r'[^\d\+\-\*\/\.\(\)\s]', '', text).strip()
    if re.search(r'\d', expr):
        try: return f"= {eval(expr, {'__builtins__': {}})}"
        except: pass
    return None

def try_fact(text):
    for pat, ans in FACTS.items():
        if re.search(pat, text.lower()): return ans
    return None

def get_response_en(text_en, threshold=0.6):
    key = text_en.lower().strip()
    if key in learned: return learned[key]
    m = try_math(text_en)
    if m: return m
    f = try_fact(text_en)
    if f: return f
    tokens = tokenize(text_en)
    if not any(t in vocab for t in tokens):
        return random.choice(all_intents[tags.index("unknown")]["responses"])
    probs = net.forward(bow(tokens, vocab))
    best  = int(np.argmax(probs))
    if probs[best] < threshold:
        return random.choice(all_intents[tags.index("unknown")]["responses"])
    return random.choice(all_intents[best]["responses"])

def detect_lang(text):
    clean = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    clean = re.sub(r'`[^`]+`', '', clean).strip()
    if re.search(r'[а-яёА-ЯЁ]', clean): return "ru"
    try: return detect(clean) if clean else "en"
    except: return "en"

def translate(text, src, tgt):
    if src == tgt or not text.strip(): return text
    try: return GoogleTranslator(source=src, target=tgt).translate(text)
    except: return text

# ── Хранилище сессий ──────────────────────────────────────────────────────────

SESSIONS_DIR = "sessions"
os.makedirs(SESSIONS_DIR, exist_ok=True)

def load_session(sid):
    path = os.path.join(SESSIONS_DIR, f"{sid}.json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    return {"id": sid, "name": f"Session {sid[:8]}", "messages": [], "created": str(datetime.datetime.now())}

def save_session(data):
    path = os.path.join(SESSIONS_DIR, f"{data['id']}.json")
    json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

def list_sessions():
    sessions = []
    for f in sorted(os.listdir(SESSIONS_DIR), reverse=True):
        if f.endswith(".json"):
            d = json.load(open(os.path.join(SESSIONS_DIR, f), encoding="utf-8"))
            sessions.append({"id": d["id"], "name": d.get("name", f), "created": d.get("created", "")})
    return sessions

# ── API ───────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    data    = request.json
    user    = data.get("message", "").strip()
    sid     = data.get("session_id")
    if not user or not sid:
        return jsonify({"error": "missing fields"}), 400

    lang    = detect_lang(user)
    user_en = translate(user, "auto", "en")
    resp_en = get_response_en(user_en)
    resp    = translate(resp_en, "en", lang)

    sess = load_session(sid)
    sess["messages"].append({"role": "user", "text": user, "time": str(datetime.datetime.now())})
    sess["messages"].append({"role": "bot",  "text": resp, "time": str(datetime.datetime.now())})
    save_session(sess)

    return jsonify({"response": resp})

@app.route("/api/sessions", methods=["GET"])
def get_sessions():
    return jsonify(list_sessions())

@app.route("/api/sessions/new", methods=["POST"])
def new_session():
    sid  = str(uuid.uuid4())
    name = request.json.get("name", f"Session {sid[:8]}")
    sess = {"id": sid, "name": name, "messages": [], "created": str(datetime.datetime.now())}
    save_session(sess)
    return jsonify(sess)

@app.route("/api/sessions/<sid>", methods=["GET"])
def get_session(sid):
    return jsonify(load_session(sid))

@app.route("/api/sessions/<sid>/rename", methods=["POST"])
def rename_session(sid):
    sess = load_session(sid)
    sess["name"] = request.json.get("name", sess["name"])
    save_session(sess)
    return jsonify({"ok": True})

@app.route("/api/sessions/<sid>/download", methods=["GET"])
def download_session(sid):
    sess = load_session(sid)
    fmt  = request.args.get("fmt", "json")
    if fmt == "txt":
        lines = [f"[{m['time']}] {m['role'].upper()}: {m['text']}" for m in sess["messages"]]
        text  = "\n".join(lines)
        from flask import Response
        return Response(text, mimetype="text/plain",
                        headers={"Content-Disposition": f"attachment; filename={sid[:8]}.txt"})
    from flask import Response
    return Response(json.dumps(sess, ensure_ascii=False, indent=2), mimetype="application/json",
                    headers={"Content-Disposition": f"attachment; filename={sid[:8]}.json"})

@app.route("/api/sessions/<sid>", methods=["DELETE"])
def delete_session(sid):
    path = os.path.join(SESSIONS_DIR, f"{sid}.json")
    if os.path.exists(path): os.remove(path)
    return jsonify({"ok": True})

if __name__ == "__main__":
    app.run(debug=False, port=7860, host="0.0.0.0")
