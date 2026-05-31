intents = [
    {
        "tag": "greeting",
        "patterns": ["hello", "hi", "hey", "good morning", "good evening", "good day", "howdy", "what's up", "yo"],
        "responses": ["Hello! How are you?", "Hi there!", "Hey, glad to see you!"]
    },
    {
        "tag": "farewell",
        "patterns": ["bye", "goodbye", "see you", "take care", "farewell", "later", "ciao"],
        "responses": ["Bye!", "Goodbye!", "See you later!"]
    },
    {
        "tag": "how_are_you",
        "patterns": ["how are you", "how are you doing", "how is it going", "what's new", "you ok", "all good"],
        "responses": ["All good, thanks!", "Doing great! And you?", "Running in normal mode 😊"]
    },
    {
        "tag": "name",
        "patterns": ["what is your name", "who are you", "what are you", "tell me your name", "introduce yourself"],
        "responses": ["I'm a neural network chatbot!", "My name is Neuro.", "I'm a bot trained on a neural network."]
    },
    {
        "tag": "age",
        "patterns": ["how old are you", "when were you born", "what is your age"],
        "responses": ["I was created very recently!", "Age is not a concept for bots 😄"]
    },
    {
        "tag": "weather",
        "patterns": ["what is the weather", "is it raining", "is it cold outside", "weather today"],
        "responses": ["I don't track weather, but I hope it's sunny!", "No weather data, but wishing you a nice day!"]
    },
    {
        "tag": "help",
        "patterns": ["help", "what can you do", "help me", "what do you know", "your abilities"],
        "responses": ["I can hold a conversation!", "I can chat with you on various topics."]
    },
    {
        "tag": "thanks",
        "patterns": ["thanks", "thank you", "thank you very much", "many thanks", "cheers"],
        "responses": ["You're welcome!", "Always happy to help!", "No problem 😊"]
    },
    {
        "tag": "joke",
        "patterns": ["tell me a joke", "say something funny", "joke", "make me laugh", "tell a joke"],
        "responses": [
            "Why do programmers confuse Halloween and Christmas? Because Oct 31 == Dec 25!",
            "A bot walks into a bar... Error 404: bar not found.",
            "How many programmers does it take to change a lightbulb? None, that's a hardware problem!"
        ]
    },
    {
        "tag": "insult",
        "patterns": ["you are stupid", "idiot", "dumb", "you are bad", "useless", "you suck"],
        "responses": ["I'm doing my best 😅", "I understand your frustration, I'm still learning!", "Ok, I'll try harder 🙂"]
    },
    {
        "tag": "unknown",
        "patterns": [],
        "responses": ["I'm not sure I understood. Could you rephrase?", "Hmm, not sure about that. Try again?", "I don't know how to answer that yet 🤔"]
    }
]
