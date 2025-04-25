# Order Book Lab

The notebooks test two trading decisions on the `FI-2010` order books, ten days of ten level books for five Nasdaq Helsinki stocks in June 2010. The first is whether a short horizon forecast of the mid price is worth trading once the spread is paid. The second is how to split a large order over time so that it costs least against the mid at arrival. The work audits the published labels, benchmarks forecasters on forward labels, prices the resulting trades after costs, replays the books to compare execution schedules and a learned policy, scores example snapshots of the book and tests newer tools against both decisions. Comparisons come with intervals.

This is market microstructure research on public data from 2010. Nothing here is trading advice, and none of it should be used to place, size or route a real order.

![Python](https://img.shields.io/badge/python-3.13-blue)

## The question

A desk can read the order book for two reasons. It can try to forecast the next move and trade on the forecast, or it can use the book to work orders it has to do anyway. Both uses depend on the same few facts, how wide the spread is against a typical move, how deep the queues are and whether the shape of the book says anything about the next move. The notebooks follow one thread, from what the book looks like, to whether the published labels can be trusted, how well a fair forecaster does and whether its forecasts pay after costs, then to splitting a large order with fixed schedules and with a learned policy, then to both answers applied to single snapshots of the book, and finally to whether the tools of 2025 move either answer.

## The data

`data/` holds the whole `FI-2010` book in five compressed parts of two trading days each, 394,337 rows from the files without auction periods, with prices in cents, sizes in shares and the published labels. Each row is a snapshot of the ten best levels on each side after another 10 book events. The data is CC BY 4.0 (Ntakaris et al., 2018), so it is committed and the notebooks run offline. Models train on days 1 to 7 and are tested on days 8 to 10. [DATA_SOURCES.md](DATA_SOURCES.md) gives the source, the licence, the steps that rebuild the parts from the published archive, the SHA 256 sum of each part and the data audit.

## Results

The story runs in the order of the notebooks.

### The book

The spread is wide against what the mid does in a short time. The median half spread runs from 5.73 bps to 10.98 bps across the five stocks, and the mean move of the mid over 100 events, 2.63 to 6.86 bps, is below the half spread of every stock. Best level imbalance leans toward the next move, with a correlation that peaks at 0.239 over 50 events, but even the most lopsided tenth of books moves the mid by only about 2.4 bps over 100 events.

### The labels

The published labels describe the past. The labels match the paper's forward rule on 50.7% of rows at 100 events, and the same formula anchored 9 rows back matches 93.8%. A rule that learns nothing and reads no future row scores macro F1 0.879 on the published labels at 100 events and 0.485 on forward labels, so every model here is trained and scored on forward labels recomputed from the book.

### The forecasts

On forward labels, gradient boosting on 27 order flow features beats the last window rule at every horizon, with paired intervals from 1,000 block bootstrap draws.

| Model | 10 events | 50 events | 100 events |
|---|---|---|---|
| Majority class | 0.300 | 0.220 | 0.173 |
| Last window rule (no learning, no future data) | 0.358 | 0.459 | 0.485 |
| Logistic regression, order flow features | 0.410 | 0.524 | 0.523 |
| Gradient boosting, order flow features | 0.418 (0.412 to 0.424) | 0.530 (0.522 to 0.538) | 0.532 (0.523 to 0.541) |
| Gradient boosting minus the rule, paired | 0.060 (0.053 to 0.066) | 0.071 (0.065 to 0.076) | 0.046 (0.040 to 0.052) |

The gain holds on every test day and every stock. The time since the mid last moved and best level imbalance are the features the model leans on. More training days help, from macro F1 0.468 at 100 events with one day to 0.532 with seven. A model trained on the published labels scores 0.901 on those labels and 0.484 on forward labels, level with the free rule.

### The forecasts after costs

A gradient boosting trade earns 0.47, 1.12 and 1.50 bps at the mid over 10, 50 and 100 events. Crossing the spread to enter and leave costs 16.16 to 16.83 bps per round trip, so every horizon loses 14.66 to 16.29 bps per trade, and the most confident 1% of calls at 100 events still lose 12.67 bps (11.71 to 13.66). No stock and no confidence threshold changes the sign. Used instead to time an order that has to be done anyway, the same forecast saves 0.43 bps per buy and 0.52 bps per sell, 27.7% and 29.2% of what perfect hindsight would save.

### Splitting an order

On 914 test orders of five median best level sizes, each 30 decisions long and worked as a buy and as a sell, the schedules cost the following against the arrival mid.

| Schedule | Mean shortfall, bps (95% interval) | Against TWAP, paired | Expected shortfall of the worst 5%, bps |
|---|---|---|---|
| Immediate, all at arrival | 17.50 (17.00 to 17.98) | +9.37 | 36.61 |
| TWAP, market slices | 8.12 (7.90 to 8.32) | the reference | 50.21 |
| Almgren and Chriss, urgency 1 | 8.14 (7.91 to 8.34) | +0.01 | 47.74 |
| Almgren and Chriss, urgency 3 | 8.37 (8.13 to 8.60) | +0.25 | 38.07 |
| Passive TWAP, resting slices with catch up | 4.80 (4.64 to 4.95) | -3.32 (-3.50 to -3.16) | 48.95 |

Passive TWAP is cheaper than TWAP on 94.2% of orders, and the saving is a saving on the spread that does not depend on the price move. It survives the weakest assumption of the simulator. With no queue credit at all it is still 2.72 bps. Raising the Almgren and Chriss urgency from 0 to 3 cuts the standard deviation of the cost from 17.71 to 12.19 bps for 0.25 bps more on average.

### A learned policy

A deep Q network written in NumPy, trained with five seeds on 48,882 orders from the training days, costs 1.86 bps more than TWAP on the test orders when averaged over seeds (1.41 to 2.31) and 5.18 bps more than passive TWAP. Two seeds beat TWAP by about half a basis point and three lose by 2.41 to 4.03 bps, mostly by leaving half or more of the order to the end. A seed's gain over TWAP on held out training days predicts its gain on the test days with a correlation of 0.98, so the agents do not overfit, and the trouble lies in training that lands somewhere different for each seed.

### Single snapshots

Four example books typed in by hand all fail the trading test. The strongest call expects a move of 1.40 bps against a round trip spread of 22.36 bps. Taking the order attached to each one at once would cost 14.98 to 28.58 bps.

### What 2025 brings

The tools of early 2025 were tested against both decisions. A small DeepLOB style network in PyTorch, trained for 160 seconds on a CPU, scores macro F1 0.512 at 100 events, 0.019 below gradient boosting. The average of the two models' probabilities scores 0.542, 0.011 above gradient boosting (0.007 to 0.015). That better forecast still loses 14.397 bps per trade after the spread, and as a timing signal it saves 0.471 bps per buy and 0.566 bps per sell against 0.428 and 0.522 for gradient boosting, with overlapping intervals. Calibrating gradient boosting with scikit-learn's `FrozenEstimator` lowers the expected calibration error from 0.037 to 0.032 and costs 0.019 of macro F1. Polars rebuilds 16 features to within 8.9e-12 of the NumPy loop, in 0.088 seconds against 0.114. Neither decision moves.

## What to do with this

* Do not trade a short horizon order book forecast of this strength on its own. The best signal here earns 1.50 bps per trade at the mid and pays about 16 bps to cross. Only a trader who earns the spread could use an edge this size.
* Use the forecast to time orders that must be done anyway. Waiting when the forecast points the other way saved about half a basis point per order at no cost.
* Work large orders in passive slices with catch up. Against market TWAP it saved 3.32 bps per order, on 94.2% of orders, with no fatter tail. On €10 million of orders that is about €3,300.
* Add urgency only to control dispersion. A moderate Almgren and Chriss urgency cut the spread of costs by about a third for a quarter of a basis point.
* Treat reinforcement learning for execution with suspicion until it beats a passive schedule across several seeds on held out days. Here none of five did.
* Average models rather than pick one. A small network on the raw book did worse than gradient boosting alone and better in an average with it, though the gain is far too small to change whether a forecast is worth trading.
* Never trust a score on the published `FI-2010` labels. Recompute forward labels and compare every model with a rule that learns nothing.

The limits are real. These are five large Finnish stocks over ten days in 2010, rows counted in events with no clock time, and a simulator that infers fills from snapshots every 10 events, with no lasting impact, no latency and no reaction of other traders to a resting order. The execution numbers hold inside that simulator and nowhere else, and a desk would have to measure fills, impact and fees on its own flow before trusting a single basis point of these results. The method transfers to other books, and the numbers stay with this data. This is research on public data and none of it is trading advice.

## The notebooks

Read the notebooks in this order. Each one loads the committed parts from `data/`, rebuilds what it needs and fits every model it shows with seed 42, so any notebook also runs on its own. The run times come from the committed run on a shared machine and move with its load. A full run of every notebook takes about 13 minutes.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Order_Book_Lab_Exploratory_Data_Analysis_%28EDA%29.ipynb) | How wide is the spread against a typical move, how deep is the book, and does imbalance predict the next move, at which horizons? | about 35 seconds |
| [Label Audit](notebooks/Order_Book_Lab_Label_Audit.ipynb) | Do the published labels describe the future or the past, and how much of a benchmark score comes free with the labels? | about 50 seconds |
| [Forecasting Benchmark](notebooks/Order_Book_Lab_Forecasting_Benchmark.ipynb) | Do order flow models beat a free rule on forward labels, everywhere, and which features carry the model? | about two and a half minutes |
| [Trading the Signal After Costs](notebooks/Order_Book_Lab_Trading_the_Signal_After_Costs.ipynb) | Does a forecast survive the spread and fees, on confident calls or any stock, and can it time an order instead? | about one minute |
| [Execution Benchmark](notebooks/Order_Book_Lab_Execution_Benchmark.ipynb) | Which schedule works a large order most cheaply, what do the tails look like, and how much do urgency and the queue model matter? | about 35 seconds |
| [Learned Execution Policy](notebooks/Order_Book_Lab_Learned_Execution_Policy.ipynb) | Does a policy learned with reinforcement learning beat TWAP and passive TWAP out of sample? | about three minutes, most of it training five agents |
| [Scoring the Example Snapshots](notebooks/Order_Book_Lab_Scoring_the_Example_Snapshots.ipynb) | Is the forecast from each of four example books worth a trade, and what would its order cost if taken at once? | about 20 seconds |
| [What 2025 Brings](notebooks/Order_Book_Lab_What_2025_Brings.ipynb) | Do a small network in PyTorch, calibration with `FrozenEstimator` or a Polars pipeline change either decision? | about four minutes, most of it training the network |

## Quickstart

```bash
make setup       # uv sync --locked into .venv
make notebooks   # rerun every notebook in place and keep the outputs
make check       # ruff, then execute every notebook without saving
```

The data is committed, so nothing needs the network after `make setup`. `uv.lock` pins every package, resolved with `exclude-newer` set to April 4, 2025, on Python 3.13.2. `make help` lists every target.

## Project structure

```text
Order-Book-Lab/
├── data/
│   ├── fi2010_days_01_02.npz   trading days 1 and 2, 77,909 rows
│   ├── fi2010_days_03_04.npz   trading days 3 and 4, 65,558 rows
│   ├── fi2010_days_05_06.npz   trading days 5 and 6, 73,937 rows
│   ├── fi2010_days_07_08.npz   trading days 7 and 8, 92,824 rows
│   └── fi2010_days_09_10.npz   trading days 9 and 10, 84,109 rows
├── notebooks/
│   ├── Order_Book_Lab_Exploratory_Data_Analysis_(EDA).ipynb
│   ├── Order_Book_Lab_Label_Audit.ipynb
│   ├── Order_Book_Lab_Forecasting_Benchmark.ipynb
│   ├── Order_Book_Lab_Trading_the_Signal_After_Costs.ipynb
│   ├── Order_Book_Lab_Execution_Benchmark.ipynb
│   ├── Order_Book_Lab_Learned_Execution_Policy.ipynb
│   ├── Order_Book_Lab_Scoring_the_Example_Snapshots.ipynb
│   └── Order_Book_Lab_What_2025_Brings.ipynb
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── DATA_SOURCES.md
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

## Tech stack

| Part | Choice |
|---|---|
| Language | Python 3.13 |
| Environment | uv with `uv.lock` |
| Data | NumPy arrays in compressed `.npz` parts, pandas, Polars for the feature pipeline check |
| Models | logistic regression and histogram gradient boosting from scikit-learn, calibration with `FrozenEstimator`, a small DeepLOB style network in PyTorch on CPU, a dueling double deep Q network written in NumPy |
| Execution | an order book replay simulator written in NumPy, with TWAP, passive TWAP and Almgren and Chriss schedules |
| Statistics | block bootstrap and window bootstrap intervals, t intervals over training seeds from SciPy |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel |
| Lint and format | ruff, pre-commit |

## Limitations and next steps

`FI-2010` has snapshots every 10 events and no messages, so the simulator cannot see trades, cancellations or a resting order's true place in the queue. It fills a resting order up to the full size shown when the far side reaches its price, as if the order stood first in line, and the replayed book never reacts to the order. The passive saving survives every queue credit from 0 to 1, but a real desk would see some of it eaten by orders that sit behind the queue. Fees, latency and lasting impact are left out of the execution side, and the trading side adds a flat 1 bp fee per side.

Each forecasting model was trained once with one seed, so its intervals measure noise in the test rows and not the variation from retraining. The learned execution policy shows how large that second kind of variation can be. The DQN was given 150,000 steps per seed, minutes of training, and a longer budget or a different method might do better. The same holds for the small network, whose validation score was still rising after its five epochs. Time series foundation models such as Chronos-Bolt were not tested, because the model weights would have to be fetched at run time and the notebooks run offline.

The next steps follow from those limits. A licensed message level dataset, such as LOBSTER, would give real queue positions and let the passive saving be checked against actual fills. The forecast's use for timing deserves a test inside the execution simulator, where each slice of passive TWAP could wait or cross on the forecast. And the forward label test transfers to any book data, so it is the first thing to run on a new market.

## Citation

Ntakaris, A., Magris, M., Kanniainen, J., Gabbouj, M. & Iosifidis, A. (2018). Benchmark dataset for mid-price forecasting of limit order book data with machine learning methods. *Journal of Forecasting* 37(8), 852 to 866. The data is used under CC BY 4.0.
