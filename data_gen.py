import pandas as pd
import random

# ------------------ Configuration ------------------
NUM_ROWS = 1000  # number of rows to generate
SOURCES = ["BBC", "CNN", "NYTimes", "FoxNews", "TimesOfIndia"]
TITLES_REAL = [
    "Economy grows in Q2",
    "New vaccine shows promise",
    "Scientists discover new species",
    "Tech company launches new product",
    "Government announces education reforms"
]
TITLES_FAKE = [
    "Aliens landed in New York!",
    "Secret mind-control chips found",
    "Time travel device discovered",
    "Celebrity caught in shocking conspiracy",
    "Invisible UFOs spotted over city"
]
TEXTS_REAL = [
    "The economy grew by 3% this quarter, showing steady improvement.",
    "A new vaccine was tested and found effective in clinical trials.",
    "Scientists discovered a new species of frog in the Amazon rainforest.",
    "Tech company X launched a revolutionary new gadget today.",
    "Government announced reforms in the education sector to improve literacy."
]
TEXTS_FAKE = [
    "Aliens were spotted in NYC, causing widespread panic among citizens.",
    "Government is secretly installing mind-control chips in humans.",
    "A time travel device has been successfully created by a secret lab.",
    "Celebrity Y is part of a global conspiracy to control media.",
    "Invisible UFOs have been seen hovering over major cities at night."
]

# ------------------ Generate Data ------------------
data = []

for _ in range(NUM_ROWS):
    if random.random() > 0.5:  # Real news
        data.append({
            "source": random.choice(SOURCES),
            "title": random.choice(TITLES_REAL),
            "text": random.choice(TEXTS_REAL),
            "label": 1
        })
    else:  # Fake news
        data.append({
            "source": random.choice(SOURCES),
            "title": random.choice(TITLES_FAKE),
            "text": random.choice(TEXTS_FAKE),
            "label": 0
        })

# ------------------ Save to CSV ------------------
df = pd.DataFrame(data)
df.to_csv("synthetic_news.csv", index=False)
print("Synthetic dataset generated: synthetic_news.csv")
print(df.head())
