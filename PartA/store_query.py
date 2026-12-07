import pandas as pd
import sqlite3



conn = sqlite3.connect("data/tataplay.db")

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

subscribers.to_sql("subscribers",conn,if_exists="replace",index=False)

recharges.to_sql(
    "recharges",
    conn,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    conn,
    if_exists="replace",
    index=False
)

def execute_query(query):
    return pd.read_sql_query(query, conn)

'''print(execute_query("""
    SELECT p.plan_name, SUM(r.amount_inr) AS revenue, AVG(r.amount_inr) as avg_amount, COUNT(DISTINCT s.subscriber_id)
    FROM recharges r
    INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
    INNER JOIN plans p ON s.plan_id = p.plan_id
    WHERE r.status = "success"
    GROUP BY p.plan_name
    ORDER BY revenue
""")) '''

print(execute_query("""
    SELECT SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id)
    from recharges
    where status="success" and subscriber_id='TP00010';
"""))

print(execute_query("""
    SELECT s.*
    FROM subscribers AS s
    LEFT JOIN recharges AS r
      ON r.subscriber_id = s.subscriber_id
     AND r.status = 'success'
    WHERE r.recharge_id IS NULL;
"""))

conn.execute("""
CREATE TEMP TABLE subscriber_rankings AS
WITH subscriber_totals AS (
    SELECT s.subscriber_id, s.city,
           COALESCE(SUM(r.amount_inr), 0) AS total
    FROM subscribers AS s
    LEFT JOIN recharges AS r
      ON r.subscriber_id = s.subscriber_id
     AND r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT subscriber_id, city, total,
       RANK() OVER (PARTITION BY city ORDER BY total DESC) AS rank_value,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC) AS dense_rank_value,
       ROW_NUMBER() OVER (
           PARTITION BY city ORDER BY total DESC, subscriber_id
       ) AS row_num
FROM subscriber_totals;
""")

print(execute_query("""
    SELECT COUNT(*) AS top_subscribers, city
    FROM subscriber_rankings
    WHERE rank_value = 1
    GROUP BY city
    ORDER BY COUNT(*) DESC
"""))

print(execute_query("""
    SELECT subscriber_id,total, rank_value , dense_rank_value, row_num
    FROM subscriber_rankings WHERE city = 'Kolkata'
    LIMIT 4
"""))

###For exactly one “top spender” per city, use ROW_NUMBER(); RANK() and DENSE_RANK() would include multiple subscribers when the top total is tied.


print(execute_query("""
    SELECT s.subscriber_id,r.recharge_id
    FROM subscribers s LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id WHERE r.recharge_id IS NULL
"""))