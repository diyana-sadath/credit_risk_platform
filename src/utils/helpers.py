import pandas as pd

def df_to_string(df: pd.DataFrame, max_rows: int = 50) -> str:
    return df.head(max_rows).to_string(index=False)

def safe_divide(numerator, denominator, fill_value=0):
    if denominator == 0 or denominator is None:
        return fill_value
    return numerator / denominator