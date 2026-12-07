-- Q1: successful recharge revenue by plan.
SELECT p.plan_name,
       SUM(r.amount_inr) AS revenue,
       AVG(r.amount_inr) AS avg_amount,
       COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges AS r
INNER JOIN subscribers AS s
  ON r.subscriber_id = s.subscriber_id
INNER JOIN plans AS p
  ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue DESC;

-- Q2: subscribers with no successful recharge.
SELECT s.subscriber_id, s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
  ON r.subscriber_id = s.subscriber_id
 AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: rankings by city. Ties share RANK and DENSE_RANK; row numbers break ties by ID.
WITH subscriber_totals AS (
    SELECT s.subscriber_id,
           s.city,
           COALESCE(SUM(r.amount_inr), 0) AS total
    FROM subscribers AS s
    LEFT JOIN recharges AS r
      ON r.subscriber_id = s.subscriber_id
     AND r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT subscriber_id,
       city,
       total,
       RANK() OVER (PARTITION BY city ORDER BY total DESC) AS rank_value,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC) AS dense_rank_value,
       ROW_NUMBER() OVER (
           PARTITION BY city ORDER BY total DESC, subscriber_id
       ) AS row_num
FROM subscriber_totals
ORDER BY city, total DESC, subscriber_id;

-- Q4: each successful recharge and the running total for TP00010.
SELECT recharge_id,
       recharge_date,
       amount_inr,
       SUM(amount_inr) OVER (
           ORDER BY recharge_date, recharge_id
       ) AS running_total
FROM recharges
WHERE status = 'success'
  AND subscriber_id = 'TP00010'
ORDER BY recharge_date, recharge_id;
