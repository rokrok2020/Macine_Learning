"""Pack the features of the four western points into west_features.csv.gz, so that nobody has to download them again.
Only complete years (all 24 points) are kept; currently from 2012-01-01."""
from nearby import *

if __name__ == "__main__":
    f = features()
    f = f[(f["date"] >= "2012-01-01") & (f["date"] <= str(dc.END_DATE))].sort_values(["location", "date"])
    assert not f.isna().any().any() and f.groupby("location").size().eq((dc.END_DATE - date(2012, 1, 1)).days + 1).all()
    f.round(4).to_csv(BASE / "hourly_experiment" / "west_features.csv.gz", index=False)
    print(f.shape, f["date"].min().date(), f["date"].max().date())
