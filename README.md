# Mule Account Detector

Fraud investigators struggle to spot mule accounts early, because each account can look normal
alone. This project scores accounts using their behaviour and money-flow links, ranks the riskiest
ones and explains each alert.

**Status:** week 1 of 6. The data is cleaned and the mules are counted. There is no model yet.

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

| Window | Sees | Predicts | Mules sending | Received first | Can be scored | Active accounts |
|---|---|---|---:|---:|---:|---:|
| Train | 1-4 | 5-6 | 218 | 180 | 179 | 511,548 |
| Tune | 3-6 | 7-8 | 261 | 242 | 213 | 253,004 |
| Test | 5-8 | 9-10 | 225 | 222 | 201 | 253,113 |

- **Mules sending:** mules by the definition above that send laundering money in the window.
- **Received first:** those that had already received laundering money when they last sent it in the
  window. The others are only known to be mules because of later days, so using them as training
  labels would leak the future.
- **Can be scored:** those with any activity in the days the model sees.

**Known issue:** 1 September is unlike the other days. It has 481,056 "Reinvestment" transfers from
accounts to themselves, and no other day has any. That is why the train window has twice as many
active accounts as the others.
