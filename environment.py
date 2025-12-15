import pandas as pd
import matplotlib.pyplot as plt


df_polit = pd.read_pickle('data_politifact/politifact_factcheck_data_new.dmp')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. Define keyword lists
# =========================
keywordlists = {
    "environment_esg": [
        "climate", "global warming", "co2", "carbon", "emissions", "pollution",
        "biodiversity", "renewable", "solar", "wind", "fossil fuel", "epa",
        "environment", "sustainability", "esg", "paris agreement"
    ],
    "economy": [
        "inflation", "gdp", "economy", "recession", "unemployment",
        "jobs report", "interest rate", "stock market", "tax", "deficit",
        "trade", "tariff"
    ],
    "health": [
        "covid", "vaccine", "healthcare", "medicaid", "medicare",
        "hospital", "doctor", "virus", "pandemic", "mask"
    ],
    "immigration": [
        "border", "immigrant", "asylum", "migration", "refugee",
        "deport", "visa", "wall"
    ],
    "crime": [
        "crime", "murder", "shooting", "police", "prison", "violence",
        "drug trafficking", "fentanyl"
    ],
    "foreign_policy": [
        "nato", "russia", "china", "israel", "gaza", "war", "military",
        "sanctions", "foreign", "ukraine"
    ]
}

# Ensure statement text is string
df_polit["statement"] = df_polit["statement"].astype(str)

# =========================
# 2. Create indicator columns
# =========================
for cat, keywords in keywordlists.items():
    pattern = "|".join(keywords)
    df_polit[f"is_{cat}"] = df_polit["statement"].str.contains(
        pattern, case=False, regex=True
    )

# Create a "none" category: true if no category matches
category_cols = [f"is_{cat}" for cat in keywordlists]
df_polit["is_none"] = ~df_polit[category_cols].any(axis=1)

# Add "none" to the category structure for plotting
keywordlists["none"] = []  # no keywords, but included for plotting

# =========================
# 3. Compute verdict fractions for each category
# =========================
verdicts = sorted(df_polit["verdict"].dropna().unique())
category_series = {}

for cat in keywordlists:
    mask = df_polit[f"is_{cat}"]
    dist = df_polit[mask]["verdict"].value_counts(normalize=True)
    category_series[cat] = np.array([dist.get(v, 0) for v in verdicts])

# =========================
# 4. Plot: one bar series per category
# =========================
plt.figure(figsize=(15, 8))

x = np.arange(len(verdicts))
n_cat = len(category_series)
width = 0.8 / n_cat  # total width distributed over categories

for i, (cat, vals) in enumerate(category_series.items()):
    offset = (i - n_cat / 2) * width + width / 2
    plt.bar(
        x + offset,
        vals,
        width,
        alpha=0.7,
        label=cat.replace("_", " ").title()
    )

plt.xticks(x, verdicts, rotation=45, ha="right")
plt.ylabel("Fraction of statements")
plt.title("Verdict Distribution by Topic Category (Including None)")
plt.legend(title="Category")
plt.tight_layout()
plt.show()




a=0