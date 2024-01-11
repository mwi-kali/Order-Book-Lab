# Data sources

## The `FI-2010` limit order book benchmark

| | |
|---|---|
| Title | `Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods` |
| Page | https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649 (Fairdata Etsin, Tampere University, persistent id `urn:nbn:fi:csc-kata20170601153214969115`) |
| Archive | `BenchmarkDatasets.zip`, 1,864,361,899 bytes, SHA 256 `cea93692a270724fa91e8f124da641db727d757e5e0f0bb85067709e9932f664` |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0), access type "Open", both read from the dataset's metadata record on Fairdata |
| Citation | Ntakaris, A., Magris, M., Kanniainen, J., Gabbouj, M. & Iosifidis, A. (2018). Benchmark dataset for mid-price forecasting of limit order book data with machine learning methods. *Journal of Forecasting* 37(8), 852 to 866. `arXiv:1705.03233` |
| Accessed | January 3, 2024, when the archive was downloaded with the "Download" button of the page above and the licence was read |
| Content | Nasdaq Helsinki, June 1 to 14, 2010, ten trading days of five stocks with a ten level book. 394,337 rows, each a snapshot of the book after another 10 book events. The files without auction periods ("NoAuction") are used |
| Fields used | The 40 book values of each row (ask price, ask size, bid price and bid size at each of 10 levels) and the 5 published labels at horizons of 10, 20, 30, 50 and 100 events. The 104 rows of hand built features that the files also carry are not used |

### What the licence allows

CC BY 4.0 allows copying, redistribution and adaptation for any purpose, commercial use included, as long as the source is credited. The credit is the citation above, and it appears in the README and here. That is why the whole book can be committed to this repository in compressed parts, and why every notebook runs offline. The archive itself is 1.86 GB and is not committed.

### How the committed parts were made

The archive holds the book in two normalisations. The parts use the decimal precision files (`DecPre`), which are a pure scaling by powers of ten, so a price times 100 gives euros and a size times 100,000 gives shares. The steps below rebuild the parts from the archive.

1. Read `Train_Dst_NoAuction_DecPre_CF_1` as day 1 and `Test_Dst_NoAuction_DecPre_CF_k` as day k plus 1 for k from 1 to 9. Each file stores one row of the book per column, with the 40 book values in its first rows and the 5 labels in its last 5 rows.
2. Check that every size becomes a whole number of shares and every price lands on the one cent tick.
3. Within a day the five stocks follow each other without a marker. Split each day where the log mid price jumps by more than 3%, which gives exactly five segments on every day, and check that the stocks come in the same order every day, with the median price of each segment within 25% of day 1's.
4. Store prices in cents and sizes in shares as 32 bit integers, the labels as 8 bit integers with 0 for up, 1 for stationary and 2 for down (the files code the classes 1, 2 and 3), the day from 1 to 10 and the stock from 1 to 5 in the order of the files.
5. Write two trading days per file in NumPy's array format inside a zip archive, compressed with deflate at level 9 and with a fixed time stamp of January 6, 2024 on every member, so the same input always gives the same bytes.

```python
for first in range(1, 11, 2):
    keep = (day == first) | (day == first + 1)
    path = f"data/fi2010_days_{first:02d}_{first + 1:02d}.npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, array in arrays.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.ascontiguousarray(array[keep]), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(2024, 1, 6, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, buffer.getvalue(), compresslevel=9)
```

`np.load` reads each part as an ordinary `.npz` file. Every part stays under the 2,048 KB limit of the pre-commit hook.

| File | Days | Rows | Bytes | SHA 256 |
|---|---|---|---|---|
| `data/fi2010_days_01_02.npz` | 1 and 2 | 77,909 | 1,100,942 | `cba735e67be1e97c6affdc8b8c59d6db94e4e704777b1091c226fd0d73f95200` |
| `data/fi2010_days_03_04.npz` | 3 and 4 | 65,558 | 963,111 | `bcf6aae1895b97bdd6100e78a6baa6550c7c8be9770e4e722f85b56acb22f02f` |
| `data/fi2010_days_05_06.npz` | 5 and 6 | 73,937 | 1,061,427 | `2ccca63d768620536d28fcf99056ecbf7d7db641f0659403d238cb4cc8bca3e4` |
| `data/fi2010_days_07_08.npz` | 7 and 8 | 92,824 | 1,179,226 | `d92fb37efda7fb99a25b9b0e2de4df0336943c2fe46d533722b0cecfbd943e83` |
| `data/fi2010_days_09_10.npz` | 9 and 10 | 84,109 | 1,036,162 | `ee11f9da303ac8a5366cb7758b02218e22388ca32c9a68adec2a0caac50c11d7` |

### Arrays in each part

| Array | Shape and type | What it holds |
|---|---|---|
| `ask_price`, `bid_price` | rows by 10, int32 | Price at each level in cents, level 1 first |
| `ask_size`, `bid_size` | rows by 10, int32 | Shares shown at each level |
| `label` | rows by 5, int8 | The published labels at 10, 20, 30, 50 and 100 events, 0 up, 1 stationary, 2 down |
| `day` | rows, int8 | Trading day, 1 to 10 |
| `stock` | rows, int8 | Stock, 1 to 5 in the order of the files |

The mid price is the mean of the best ask and the best bid. The notebooks recompute forward labels from it, and no forward label is stored.

### Data audit

The counts come from the exploratory notebook.

| Check | Value |
|---|---|
| Rows and stock days | 394,337 rows in 50 stock days |
| Rows per day | 39,512, 38,397, 28,535, 37,023, 34,785, 39,152, 37,346, 55,478, 52,172 and 31,937 for days 1 to 10 |
| Rows per stock | 29,744, 67,935, 62,898, 86,605 and 147,155 for stocks 1 to 5 |
| Median mid price by stock | 26.83, 12.85, 17.44, 12.73 and 35.25 euros. By price these match Kesko B, Outokumpu, Sampo, Rautaruukki and Wärtsilä, the stocks the paper names. The files carry no stock names |
| Layout checks | Best ask above best bid in every row, prices ordered level by level, every size positive, rows grouped by stock day in time order, labels coded 0, 1 or 2 |
| Repeated books | 38,572 rows (9.8%) repeat an earlier row's ten level book exactly, because the book did not change over those 10 events. The rows are kept |
| Median spread | 6, 2, 2, 2 and 5 ticks for stocks 1 to 5, a median half spread of 5.73 to 10.98 bps |
| Published labels, stationary share | 64.1% at 10 events, 37.2% at 50 events and 24.7% at 100 events, over all rows |

The label audit notebook shows that the published labels match the stated forward rule on only 50.7% of rows at 100 events and a version of the rule anchored 9 rows in the past on 93.8%. Every model in the notebooks is therefore trained and scored on forward labels recomputed from the book. The published labels are kept in the parts so the audit can be repeated.

### Limitations and bias

* One exchange, five large Finnish stocks and ten days in June 2010. There are no small caps, no other markets and no stress periods, and tick sizes, fees and market structure have changed since.
* There is no message data, only a snapshot every 10 book events. The execution simulator infers fills and queue positions from the snapshots.
* The rows are counted in events, with no clock time, so nothing in the notebooks can be read in seconds or minutes.
* Markets without public order book data are missing altogether, including the Nairobi Securities Exchange.

## Considered and not used

| Source | Why not |
|---|---|
| LOBSTER (Nasdaq US message and book data) | It needs a paid licence, and the free samples may not be redistributed, so the notebooks could not run from the repository |
| Order book data from the Nairobi Securities Exchange | No public order book data exists, and market data is licensed through the exchange |
| Crypto exchange depth snapshots | Free to download, but exchange terms restrict redistribution, and an equity book behaves differently |
| Daily or minute price bars from public finance sites | No order book at all, and the terms usually exclude redistribution |
