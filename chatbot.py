import numpy as np
import random
import re
import json
import os
import copy
from intents import intents
from deep_translator import GoogleTranslator
from langdetect import detect

# ── Переводчик ────────────────────────────────────────────────────────────────

def detect_lang(text):
    """Определяем язык пользователя для ответа обратно."""
    clean = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    clean = re.sub(r'`[^`]+`', '', clean).strip()
    # кириллица в тексте → отвечаем по-русски
    if re.search(r'[а-яёА-ЯЁ]', clean):
        return "ru"
    try:
        return detect(clean) if clean else "en"
    except Exception:
        return "en"

def _translate(text, src, tgt):
    if not text.strip():
        return text
    try:
        # src='auto' — Google сам определит язык каждого слова
        return GoogleTranslator(source=src, target=tgt).translate(text)
    except Exception:
        return text

def translate_preserve_code(text, src, tgt):
    """Переводит текст, сохраняя блоки кода нетронутыми."""
    if src == tgt:
        return text
    placeholders = {}
    counter = [0]

    def replace_block(m):
        key = f"__CODE_{counter[0]}__"
        placeholders[key] = m.group(0)
        counter[0] += 1
        return key

    masked = re.sub(r'```.*?```', replace_block, text, flags=re.DOTALL)
    masked = re.sub(r'`[^`\n]+`', replace_block, masked)
    translated = _translate(masked, src, tgt)
    for key, code in placeholders.items():
        translated = translated.replace(key, code)
    return translated

def to_english(text, src_lang):
    # всегда используем auto — Google сам справится с транслитом и смесью языков
    return translate_preserve_code(text, "auto", "en")

def from_english(text, tgt_lang):
    return translate_preserve_code(text, "en", tgt_lang)


# ── Токенизатор ───────────────────────────────────────────────────────────────

def tokenize(text):
    return re.findall(r'\w+', text.lower())

def build_vocab(all_intents):
    vocab = set()
    for intent in all_intents:
        for pattern in intent["patterns"]:
            vocab.update(tokenize(pattern))
    return sorted(vocab)

def bow(tokens, vocab):
    return np.array([1 if w in tokens else 0 for w in vocab], dtype=float)

# ── Нейронная сеть ────────────────────────────────────────────────────────────

def sigmoid(x):   return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def sigmoid_d(x): s = sigmoid(x); return s * (1 - s)
def softmax(x):   e = np.exp(x - x.max()); return e / e.sum()

class Net:
    def __init__(self, n_in, n_hidden, n_out):
        self.W1 = np.random.randn(n_in, n_hidden)
        self.b1 = np.zeros(n_hidden)
        self.W2 = np.random.randn(n_hidden, n_out)
        self.b2 = np.zeros(n_out)

    def forward(self, x):
        self.z1 = x @ self.W1 + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        return softmax(self.z2)

    def train_step(self, x, y, lr=0.05):
        out = self.forward(x)
        d2  = out - y
        self.W2 -= lr * np.outer(self.a1, d2)
        self.b2 -= lr * d2
        d1 = (d2 @ self.W2.T) * sigmoid_d(self.z1)
        self.W1 -= lr * np.outer(x, d1)
        self.b1 -= lr * d1

    def train(self, X, Y, epochs=5000, lr=0.05):
        for ep in range(epochs):
            tl = 0
            for i in np.random.permutation(len(X)):
                out = self.forward(X[i])
                tl += -np.log(out[np.argmax(Y[i])] + 1e-9)
                self.train_step(X[i], Y[i], lr)
            if ep % 1000 == 0:
                print(f"  Epoch {ep:5d} | Loss: {tl/len(X):.4f}")

    def loss(self, X, Y):
        return sum(-np.log(self.forward(X[i])[np.argmax(Y[i])] + 1e-9) for i in range(len(X))) / len(X)

    def predict(self, x):
        return self.forward(x)

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path):
        d = np.load(path)
        self.W1, self.b1, self.W2, self.b2 = d['W1'], d['b1'], d['W2'], d['b2']

    def mutate(self, noise=0.05):
        """Возвращает копию с небольшими случайными изменениями весов."""
        m = copy.deepcopy(self)
        for attr in ('W1', 'b1', 'W2', 'b2'):
            setattr(m, attr, getattr(m, attr) + np.random.randn(*getattr(m, attr).shape) * noise)
        return m

# ── Саморазвитие: фоновая эволюция ───────────────────────────────────────────

import threading
import time

MODEL_FILE   = "best_model.npz"
EVOLVE_EVERY = 30   # секунд между циклами эволюции
N_CANDIDATES = 5

evolution_lock = threading.Lock()  # защита net от гонки потоков

def evolve_loop():
    """Бесконечно улучшает модель в фоне."""
    global net
    while True:
        time.sleep(EVOLVE_EVERY)
        with evolution_lock:
            current_loss = net.loss(X_train, Y_train)
            best_net  = net
            best_loss = current_loss
            for _ in range(N_CANDIDATES):
                candidate = net.mutate(noise=0.03)
                for i in np.random.permutation(len(X_train))[:30]:
                    candidate.train_step(X_train[i], Y_train[i], lr=0.05)
                l = candidate.loss(X_train, Y_train)
                if l < best_loss:
                    best_loss = l
                    best_net  = candidate
            if best_net is not net and best_loss < current_loss * 0.99:
                net = best_net
                net.save(MODEL_FILE)
                print(f"\n🧬 [авто] {current_loss:.4f} → {best_loss:.4f}, сохранено.\nТы: ", end="", flush=True)

# ── Факты и математика ────────────────────────────────────────────────────────

def try_math(text):
    expr = re.sub(r'[^\d\+\-\*\/\.\(\)\s]', '', text).strip()
    if re.search(r'\d', expr):
        try:
            return f"По моему мнению, ответ: {eval(expr, {'__builtins__': {}})} ✓"
        except:
            pass
    return None

FACTS = {
    r'capital.*russia|russia.*capital':       "The capital of Russia is Moscow.",
    r'capital.*ukraine|ukraine.*capital':     "The capital of Ukraine is Kyiv.",
    r'capital.*france|france.*capital':       "The capital of France is Paris.",
    r'how many planets':                      "There are 8 planets in the Solar System.",
    r'speed of light':                        "The speed of light is ~300,000 km/s.",
    r'days in a year':                        "There are 365 days in a year (366 in a leap year).",
    r'earth.*round|is earth round':           "Yes, Earth is a geoid, close to a sphere. Scientific fact.",
    r'best.*programming language':            "In my opinion — Python 🐍",
}

def try_fact(text):
    for pattern, answer in FACTS.items():
        if re.search(pattern, text.lower()):
            return answer
    return None

import wikipedia
wikipedia.set_lang('en')

def wiki_search(text):
    try:
        return wikipedia.summary(text, sentences=2, auto_suggest=True)
    except Exception:
        return None

# ── Хранилище выученного ──────────────────────────────────────────────────────

LEARNED_FILE = "learned.json"

def load_learned():
    if os.path.exists(LEARNED_FILE):
        with open(LEARNED_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_learned(learned):
    with open(LEARNED_FILE, "w", encoding="utf-8") as f:
        json.dump(learned, f, ensure_ascii=False, indent=2)

# ── Инициализация ─────────────────────────────────────────────────────────────

learned    = load_learned()
all_intents = intents[:]
vocab = build_vocab(all_intents)
tags  = [i["tag"] for i in all_intents]
fallback_idx = tags.index("unknown")

X_train, Y_train = [], []
for idx, intent in enumerate(all_intents):
    for pattern in intent["patterns"]:
        b = bow(tokenize(pattern), vocab)
        lbl = np.zeros(len(tags)); lbl[idx] = 1
        X_train.append(b); Y_train.append(lbl)
X_train = np.array(X_train); Y_train = np.array(Y_train)

net = Net(len(vocab), 32, len(tags))

if os.path.exists(MODEL_FILE):
    d = np.load(MODEL_FILE)
    saved_n_in  = d['W1'].shape[0]
    saved_n_out = d['W2'].shape[1]
    if saved_n_in == len(vocab) and saved_n_out == len(tags):
        net.load(MODEL_FILE)
        print(f"✅ Загружена модель. Loss: {net.loss(X_train, Y_train):.4f}\n")
    else:
        # Словарь вырос в auto_train — пересоздаём сеть под сохранённый размер
        # и расширяем vocab/tags до нужного размера дообучением
        print(f"⚠️  Размер модели ({saved_n_in}→{len(vocab)}) не совпадает, удаляю и обучаю заново...")
        os.remove(MODEL_FILE)

if not os.path.exists(MODEL_FILE):
    print("Обучаю нейронную сеть...")
    net.train(X_train, Y_train)
    net.save(MODEL_FILE)
    print("Готово! Модель сохранена.\n")

# ── Ответ ─────────────────────────────────────────────────────────────────────

def get_response(text, threshold=0.60):
    key = text.lower().strip()
    if key in learned:
        return learned[key], True, -1
    math_ans = try_math(text)
    if math_ans:
        return math_ans, True, -1
    fact_ans = try_fact(text)
    if fact_ans:
        return fact_ans, True, -1
    tokens = tokenize(text)
    if not any(t in vocab for t in tokens):
        return None, False, fallback_idx
    probs = net.predict(bow(tokens, vocab))
    best  = int(np.argmax(probs))
    if probs[best] < threshold:
        return None, False, best
    return random.choice(all_intents[best]["responses"]), True, best

def learn_from_user(user_text, correct_response, tag=None):
    learned[user_text.lower().strip()] = correct_response
    save_learned(learned)
    if tag is not None and 0 <= tag < len(all_intents):
        if user_text not in all_intents[tag]["patterns"]:
            all_intents[tag]["patterns"].append(user_text)
        net.train_step(bow(tokenize(user_text), vocab),
                       np.eye(len(tags))[tag], lr=0.1)

# ── Диалог ────────────────────────────────────────────────────────────────────

print("Bot ready! (type 'exit' to quit)")
print(f"Learned phrases: {len(learned)}  |  Auto-evolution every {EVOLVE_EVERY}s in background\n")

# Запускаем фоновую эволюцию
t = threading.Thread(target=evolve_loop, daemon=True)
t.start()

while True:
    user = input("You: ").strip()
    if not user:
        continue
    if user.lower() in ("выход", "exit", "quit", "bye"):
        print("Bot: Bye!")
        break

    # Определяем язык и переводим на английский
    lang = detect_lang(user)
    user_en = to_english(user, lang)

    with evolution_lock:
        response, confident, tag_idx = get_response(user_en)

    if confident:
        print(f"Bot: {from_english(response, lang)}\n")
    else:
        prompt = from_english("I don't know. Teach me — write the correct answer (Enter — I'll search Wikipedia):", lang)
        print(f"Bot: {prompt} ", end="")
        correction = input().strip()
        if correction:
            correction_en = to_english(correction, lang)
            with evolution_lock:
                learn_from_user(user_en, correction_en, tag_idx)
            print(f"Bot: {from_english('Got it, remembered!', lang)}\n")
        else:
            print(f"Bot: {from_english('Searching Wikipedia...', lang)}", end=" ", flush=True)
            wiki = wiki_search(user_en)
            if wiki:
                print(f"\nBot: {from_english(wiki, lang)}\n")
                with evolution_lock:
                    learn_from_user(user_en, wiki, tag_idx)
            else:
                print(f"\nBot: {from_english('Nothing found.', lang)}\n")
