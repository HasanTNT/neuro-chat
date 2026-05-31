"""
auto_train.py — автономное саморазвитие бота без участия пользователя.
Запуск: python auto_train.py
Остановка: Ctrl+C
"""
import numpy as np
import copy
import os
import time
import wikipedia
from intents import intents

wikipedia.set_lang('ru')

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

    def loss(self, X, Y):
        return sum(-np.log(self.forward(X[i])[np.argmax(Y[i])] + 1e-9)
                   for i in range(len(X))) / len(X)

    def mutate(self, noise=0.05):
        m = copy.deepcopy(self)
        for a in ('W1','b1','W2','b2'):
            setattr(m, a, getattr(m, a) + np.random.randn(*getattr(m, a).shape) * noise)
        return m

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path):
        d = np.load(path)
        self.W1, self.b1, self.W2, self.b2 = d['W1'], d['b1'], d['W2'], d['b2']

# ── Данные ────────────────────────────────────────────────────────────────────

import re, json

def tokenize(t): return re.findall(r'\w+', t.lower())

def build_dataset(all_intents):
    vocab = sorted({w for i in all_intents for p in i["patterns"] for w in tokenize(p)})
    tags  = [i["tag"] for i in all_intents]
    X, Y  = [], []
    for idx, intent in enumerate(all_intents):
        for p in intent["patterns"]:
            bow = np.array([1 if w in tokenize(p) else 0 for w in vocab], dtype=float)
            lbl = np.zeros(len(tags)); lbl[idx] = 1
            X.append(bow); Y.append(lbl)
    return np.array(X), np.array(Y), vocab, tags

MODEL_FILE   = "best_model.npz"
LEARNED_FILE = "learned.json"

def load_learned():
    if os.path.exists(LEARNED_FILE):
        with open(LEARNED_FILE) as f:
            return json.load(f)
    return {}

# ── Авто-расширение датасета через Wikipedia ──────────────────────────────────

SEARCH_TOPICS = [
    "искусственный интеллект", "нейронная сеть", "машинное обучение",
    "Python программирование", "робот", "космос", "физика", "математика",
    "история России", "биология", "химия", "экономика", "философия",
]

def expand_from_wiki(all_intents):
    """Берёт случайную тему, ищет в Wikipedia, добавляет как новый intent."""
    topic = np.random.choice(SEARCH_TOPICS)
    try:
        summary = wikipedia.summary(topic, sentences=2, auto_suggest=True)
    except Exception:
        return False
    # Проверяем — нет ли уже такого тега
    tag = f"wiki_{topic.replace(' ', '_')}"
    if any(i["tag"] == tag for i in all_intents):
        return False
    all_intents.append({
        "tag": tag,
        "patterns": [topic, topic.split()[0]],
        "responses": [summary]
    })
    print(f"  📚 Выучил: «{topic}»")
    return True

# ── Главный цикл ──────────────────────────────────────────────────────────────

all_intents = intents[:]
X, Y, vocab, tags = build_dataset(all_intents)
n_in, n_out = len(vocab), len(tags)

net = Net(n_in, 32, n_out)
if os.path.exists(MODEL_FILE):
    try:
        d = np.load(MODEL_FILE)
        # проверяем совместимость размеров
        if d['W1'].shape[0] == n_in and d['W2'].shape[1] == n_out:
            net.load(MODEL_FILE)
            print(f"✅ Загружена модель. Loss: {net.loss(X, Y):.4f}")
        else:
            print(f"⚠️  Размер модели устарел, обучаю заново...")
            os.remove(MODEL_FILE)
    except Exception:
        os.remove(MODEL_FILE)

if not os.path.exists(MODEL_FILE):
    print("Первичное обучение...")
    for ep in range(5000):
        for i in np.random.permutation(len(X)):
            net.train_step(X[i], Y[i])
    net.save(MODEL_FILE)
    print(f"Готово. Loss: {net.loss(X, Y):.4f}")

generation = 0
print("\n🤖 Автономное развитие запущено. Остановка: Ctrl+C\n")

while True:
    generation += 1
    print(f"── Поколение {generation} ──────────────────────────────")

    # 1. Расширяем знания через Wikipedia
    expand_from_wiki(all_intents)

    # 2. Пересобираем датасет (мог вырасти)
    X, Y, vocab, tags = build_dataset(all_intents)

    # Если размер входа изменился — создаём новую сеть и переобучаем с нуля
    if X.shape[1] != net.W1.shape[0] or len(tags) != net.W2.shape[1]:
        print(f"  🔄 Словарь вырос ({net.W1.shape[0]}→{X.shape[1]}), переобучаю...")
        net = Net(X.shape[1], 32, len(tags))
        for ep in range(3000):
            for i in np.random.permutation(len(X)):
                net.train_step(X[i], Y[i])
        net.save(MODEL_FILE)
        print(f"  ✅ Переобучено. Loss: {net.loss(X, Y):.4f}")

    # 3. Эволюция: 5 мутаций, берём лучшую
    best_net  = net
    best_loss = net.loss(X, Y)
    for k in range(5):
        noise = np.random.choice([0.01, 0.03, 0.05, 0.1])
        candidate = net.mutate(noise=noise)
        # дообучаем кандидата
        for _ in range(3):
            for i in np.random.permutation(len(X)):
                candidate.train_step(X[i], Y[i], lr=0.05)
        l = candidate.loss(X, Y)
        if l < best_loss:
            best_loss = l
            best_net  = candidate

    if best_net is not net:
        net = best_net
        net.save(MODEL_FILE)
        print(f"  🧬 Улучшение! Loss: {best_loss:.4f} → сохранено")
    else:
        print(f"  ✓  Без изменений. Loss: {best_loss:.4f}")

    print(f"  📊 Датасет: {len(X)} примеров, {len(tags)} тегов\n")
    time.sleep(10)  # пауза между поколениями
