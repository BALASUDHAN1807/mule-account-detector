# Mule Account Detector

Fraud investigators struggle to spot mule accounts early, because each account can look normal
alone. This project scores accounts using their behaviour and money-flow links, ranks the riskiest
ones and explains each alert.

**Status:** week 2 of 6. The data is cleaned, the mules are counted, both baselines are scored and a
first set of behaviour features is ready. There is no model yet.

## Run it

You need [uv](https://docs.astral.sh/uv/).

1. Download `HI-Small_Trans.csv` (about 475 MB) from
   [the IBM AML dataset on Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
   into `data/raw/`. Git ignores the `data/` folder.
2. Run:

```bash
uv sync
uv run python -m mule_detector.clean data/raw/HI-Small_Trans.csv data/clean/transactions.parquet
uv run python -m mule_detector.mules data/clean/transactions.parquet
uv run python -m mule_detector.features
uv run pytest
```

Cleaning peaked at 2 GB of memory and took 4 seconds on a 4-core machine.

## Data

The data is synthetic, so results here do not prove the project would work in a real bank.

| | Rows |
|---|---:|
| Read | 5,078,345 |
| Dropped: after 10 September 2022 | 1,108 (655 laundering) |
| Kept | 5,077,237 |

The late rows are dropped because most are laundering. A model could score well just by learning
"late date means laundering" ([arXiv 2605.18913](https://arxiv.org/abs/2605.18913)).

An account is identified by its bank and account number together. Nine rows are exact copies of
another row. They are kept, because two identical payments in the same minute are possible.

## What counts as a mule

A mule **both receives and sends** laundering money on 1-10 September. Transfers to itself do not
count.

| Role | Accounts |
|---|---:|
| Mule: receives and sends | 795 |
| Only sends | 2,241 |
| Only receives | 2,826 |
| All accounts | 515,078 |

The model will see 4 days of activity and predict who acts as a mule in the next 2 days:

| Window | Sees | Predicts | Mules sending | Received first | Can be scored | Accounts scored |
|---|---|---|---:|---:|---:|---:|
| Train | 1-4 | 5-6 | 218 | 180 | 163 | 274,549 |
| Tune | 3-6 | 7-8 | 261 | 242 | 202 | 191,044 |
| Test | 5-8 | 9-10 | 225 | 222 | 185 | 190,773 |

- **Mules sending:** mules by the definition above that send laundering money in the window.
- **Received first:** those that had already received laundering money when they last sent it in the
  window. The others are only known to be mules because of later days, so using them as training
  labels would leak the future.
- **Can be scored:** those that received money from another account in the days the model sees. A
  mule can't pass money on before it receives some. The mules this leaves out still count as missed.

This rule also leaves out most of an oddity in the data: 1 September has 481,056 "Reinvestment"
transfers from accounts to themselves, and no other day has any. The windows still differ. 1 and 2
September are the busiest days, and 3, 4 and 10 September are quiet (3 and 4 are a weekend). A raw
count therefore means something different in each window, while shares and ratios are steadier.

## How a ranking is scored

```bash
uv run python -m mule_detector.evaluate transaction_count --window tune
```

Each baseline in `baselines.py` gives every account a score. A feature sees only two tables:

- `seen`: transactions in the days the model sees, without the laundering label
- `accounts`: the accounts to score

| Measure | Question it answers |
|---|---|
| Top-100 precision | How many of the 100 riskiest accounts are mules? |
| Top-100 recall | What share of all mules is in those 100? |
| PR-AUC | Is the whole ranking good? |
| Alerts to catch half | How many accounts must be reviewed to find half the mules? |
| Money still to come | When a mule is caught, how much of its laundered money has not left yet? |
| Other laundering in top | How many of the 100 are sources, end points or finished mules? |

- Precision and PR-AUC come with a 95% range, because there are only about 200 mules in a window.
- Tied scores get the average result over every order they could be in.
- "Money still to come" is worked out for each currency and then averaged, because the data has no
  exchange rates.
- The command does not offer the test window, because the final test is run only once.

## Results so far

| Baseline | Window | Top-100 precision (95% range) | PR-AUC (95% range) | Alerts to catch half |
|---|---|---:|---:|---:|
| Transaction count | Train | 2.00% (0.00-5.00%) | 0.00105 (0.00068-0.00252) | 127,216 |
| Transaction count | Tune | 0.00% (0.00-1.26%) | 0.00138 (0.00101-0.00218) | 96,163 |
| Fast pass-through | Train | 0.00% (0.00-0.00%) | 0.00060 (0.00049-0.00076) | 135,425 |
| Fast pass-through | Tune | 0.17% (0.03-0.33%) | 0.00105 (0.00083-0.00134) | 104,690 |

- **Transaction count** ranks the busiest accounts first.
- **Fast pass-through** ranks accounts by the share of their payments in that they passed on. A
  payment is passed on if more than half of it leaves in the same currency within 6 hours.

Neither finds mules much better than picking 100 accounts at random, which would give a precision
of about 0.1%.

## Behaviour features

`features.py` describes each account with 18 numbers:

| Group | Features |
|---|---|
| How busy it is | Payments in, payments out, share sent |
| How fast money moves | Share passed on within 6 and 24 hours, middle wait before sending |
| How much money moves | Middle and largest payment in and out, money sent divided by money received |
| What it uses | Number of currencies, share by ACH, Bitcoin, cash, cheque, credit card and wire |

- The data has no exchange rates, so an amount is compared with the usual payment in its currency.
- Hours since the last payment in and number of active days were tried and removed. They mostly
  measured where the weekend falls in each window: their link with mules reversed or nearly
  disappeared between the train and tune days.
- **Watch out for ACH.** It is the strongest single feature, because most laundering in this data is
  paid by ACH. That may be a habit of the data generator, so results need checking without it.
