"""All numbers come from here, never from the model."""
import pandas as pd

MIN_SAMPLE = 5


def channel_stats(df, channels, audience=None, goal=None):
    """Past ROI, conversion rate, cost per conversion and sample size per channel."""
    if audience:
        df = df[df.audience == audience]
    if goal:
        df = df[df.goal == goal]
    stats = {}
    for channel in channels:
        d = df[df.channel == channel]
        if d.empty:
            stats[channel] = {"campaigns": 0, "warning": "no past data"}
            continue
        row = {
            "campaigns": len(d),
            "roi": round(float(((d.revenue - d.spend) / d.spend).mean()), 2),
            "conversion_rate": round(float(d.conversions.sum() / d.clicks.sum()), 4),
            "cost_per_conversion": round(float(d.spend.sum() / max(d.conversions.sum(), 1)), 1),
        }
        if len(d) < MIN_SAMPLE:
            row["warning"] = "small sample, treat with caution"
        stats[channel] = row
    return stats
