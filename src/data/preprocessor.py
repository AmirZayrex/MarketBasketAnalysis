import pandas as pd
from mlxtend.preprocessing import TransactionEncoder


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
     تبدیل به فرمت One-Hot برای Apriori
     و حذف مقادیر NaN
    """
    transactions = df.values.tolist()
    transactions = [[item for item in trans if pd.notna(item)] for trans in transactions]

    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    return pd.DataFrame(te_ary, columns=te.columns_)