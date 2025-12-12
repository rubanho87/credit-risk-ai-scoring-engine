# Credit Risk AI – Scoring Engine

End-to-end credit risk scoring project built on top of the **UCI Credit Card** dataset  
(prediction of **default payment next month**).

The goal is to show how a digital bank / micro-finance / BNPL provider could:

- turn raw customer data into a **credit score**,
- identify **high-risk clients** in a portfolio,
- segment clients into **Green / Orange / Red** risk buckets,
- expose the results through a **Streamlit monitoring dashboard**,
- save and reload the model via a simple **MLOps** pipeline.

---

## 1. Context

In a traditional bank, a loan officer reads documents and decides manually.  
In a **digital bank or BNPL** journey, the decision must be taken in a few seconds, automatically.

This project simulates such an engine:

- **Input:** customer characteristics + past payment behaviour  
- **Output:**
  - probability of default next month,
  - client risk segment (GREEN / ORANGE / RED),
  - portfolio-level monitoring views (default rate, segment distribution, score distribution).

Typical business questions this engine can answer:

- *“Which 10% of clients are the riskiest if I want to reduce losses?”*  
- *“What is the default rate in each segment (Green / Orange / Red)?”*  
- *“For a given client, why is the score high or low?”*

---

## 2. Dataset

**Source**

- Kaggle – *Default of Credit Card Clients Dataset* (30 000 clients, Taiwan)  
- Original paper: *Default of credit card clients in Taiwan*

**Target**

- `default.payment.next.month`  
  - `0` = no default next month  
  - `1` = default next month

**Main features used**

- `LIMIT_BAL` – credit limit  
- `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`  
- `PAY_0` … `PAY_6` – repayment status for the last 6 months  
- `BILL_AMT1` … `BILL_AMT6` – bill statements  
- `PAY_AMT1` … `PAY_AMT6` – past payments  

**Engineered features**

- `NB_MOIS_RETARD` – number of months with delay (`PAY_* > 0`)  
- `RETARD_MAX` – maximum delay in months over the last 6 months  

You must download the original file from Kaggle and place it here:

```text
data/raw/UCI_Credit_Card.csv
