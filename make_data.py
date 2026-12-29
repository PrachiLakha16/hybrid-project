"""Creates a SYNTHETIC campaign history where channels really differ."""
import random
import pandas as pd

BASE_ROI = {"Google Ads": 2.4, "Instagram": 1.9, "Email": 1.6, "Facebook": 1.2, "YouTube": 0.8}
AUDIENCES = ["Women 25-34", "Men 25-34", "All 35-44"]
GOALS = ["Sign-ups", "Sales", "Awareness"]
BOOST = {("Instagram", "Women 25-34"): 0.8, ("YouTube", "Men 25-34"): 0.9, ("Email", "All 35-44"): 1.0}


def make_data(path="campaigns.csv", seed=7):
    rng, rows = random.Random(seed), []
    for channel, base in BASE_ROI.items():
        for audience in AUDIENCES:
            for goal in GOALS:
                # one deliberately thin segment, to show the small-sample warning
                count = 2 if (channel, audience) == ("Email", "Men 25-34") else rng.randint(6, 12)
                for _ in range(count):
                    spend = rng.randint(20, 150) * 1000
                    roi = max(0.05, rng.gauss(base + BOOST.get((channel, audience), 0), 0.35))
                    clicks = int(spend / rng.uniform(8, 20))
                    rows.append(dict(channel=channel, audience=audience, goal=goal, spend=spend,
                                     revenue=round(spend * (1 + roi)), clicks=clicks,
                                     conversions=int(clicks * rng.uniform(0.02, 0.09))))
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    make_data()
