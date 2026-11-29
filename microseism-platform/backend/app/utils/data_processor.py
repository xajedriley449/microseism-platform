import pandas as pd

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    return df.fillna(0.0)
