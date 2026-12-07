import pandas as pd
import numpy as np
recharges= pd.read_csv('data\\raw\\recharges.csv')
subscribers = pd.read_csv('data\\raw\\subscribers.csv')

recharges.drop_duplicates(inplace=True)
recharges = recharges[
    recharges["subscriber_id"].isin(subscribers["subscriber_id"])
]
print(recharges.info())
recharges["status"]=recharges["status"].str.lower()
print(recharges["status"].value_counts())
print(recharges[recharges["amount_inr"].str.startswith("INR", na=False)]["amount_inr"].count())
mapping = (
    subscribers
    .drop_duplicates("subscriber_id")
    .set_index("subscriber_id")["monthly_recharge_inr"]
)
recharges["amount_inr"] = (
    pd.to_numeric(recharges["amount_inr"], errors="coerce")
    .fillna(recharges["subscriber_id"].map(mapping))
)
recharges["recharge_date"]= pd.to_datetime(recharges["recharge_date"])
print(recharges[recharges["status"]=="success"]["amount_inr"].sum())

recharges.to_csv("data/clean/recharges.csv", index=False)