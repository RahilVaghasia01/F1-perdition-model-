import pandas as pd
m = pd.read_parquet("data/manifest.parquet")
print(m.status.value_counts())
print(pd.read_parquet("data/raw/2023/01/R/laps.parquet").shape)