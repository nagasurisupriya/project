import pandas as pd
import numpy as np

subscribers=pd.read_csv('data\\raw\\subscribers.csv')
subscribers.drop_duplicates(inplace=True)
mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}
subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .replace(mapping)
    .str.title()
)
mapping_renew={
    "n":"No",
    "y":"Yes"
}
subscribers["auto_renew"]=(
    subscribers["auto_renew"]
    .str.strip()
    .str.lower()
    .replace(mapping_renew)
    .str.title()
)
subscribers["age"] = subscribers["age"].where(
    subscribers["age"].between(10, 100),
    np.nan
)
print(subscribers["city"].value_counts())
print(subscribers[["age","payment_mode"]].isna().sum())
print(subscribers["churned"].value_counts())

subscribers.to_csv("data/clean/subscribers.csv", index=False)