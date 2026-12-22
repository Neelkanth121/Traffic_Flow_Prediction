# Short-Term Traffic Flow Forecasting

Forecasting vehicle counts at a road sensor from raw per-vehicle records, comparing Random Forest, XGBoost and LSTM regressors.

## Overview

The raw data is an event log of about 10.8 million vehicle detections from eight road sensors, which must be converted into a time series before it can be modelled. This project takes one sensor (`RSI018`), aggregates its detections into 150-second flow counts, and predicts a future count from the previous 96 intervals. The three models are evaluated on identical chronological test blocks. In the saved run, XGBoost had the lowest error, with an RMSE about 25% below the LSTM's and a far shorter run time.

## Key Features

- Converts irregular vehicle-level events into fixed 150-second intervals with flow, average speed and a flow/speed density proxy.
- Frames forecasting as supervised learning over a sliding window of 96 past flow values.
- Splits data chronologically, without shuffling, into four blocks, each with an 80/20 train/test split.
- Compares tree ensembles with a recurrent network on RMSE, MAE, directional hit ratio and run time.

## Workflow

```mermaid
flowchart TD
    A[Raw vehicle events<br>8 sensors] --> B[Filter RSI018<br>drop duplicates]
    B --> C[Resample to 150 s<br>flow, avg speed]
    C --> D[Fill empty intervals with 0<br>derive features]
    D --> E[EDA]
    D --> F[Sliding windows<br>96 flow values]
    F --> G[4 chronological blocks<br>80/20 each]
    G --> H[Random Forest]
    G --> I[XGBoost]
    G --> S[Scale inputs]
    S --> J[LSTM]
    H & I & J --> K[RMSE, MAE, Hit Ratio]
```

| Notebook | Responsibility |
|---|---|
| `preprocessing.ipynb` | Cleaning, resampling, feature derivation, CSV export |
| `EDA.ipynb` | Speed–flow and density–flow scatter plots; speed, density and flow distributions |
| `ModelTraining.ipynb` | Windowing, splitting, training and model comparison |

## Tech Stack

- **Language:** Python 3.11
- **Data and visualisation:** pandas, NumPy, Matplotlib
- **Machine learning:** scikit-learn (Random Forest, metrics, one-hot encoding), XGBoost
- **Deep learning:** TensorFlow / Keras (LSTM)
- **Environment:** Jupyter Notebook

## Project Structure

```text
Traffic_Flow_Prediction/
├── notebooks/
│   ├── preprocessing.ipynb   # Raw events → 150 s time series
│   ├── EDA.ipynb             # Exploratory plots
│   └── ModelTraining.ipynb   # Training and evaluation
├── main.py                   # Placeholder; not part of the pipeline
├── pyproject.toml            # Project metadata
├── requirements.txt          # Dependencies
└── .python-version           # 3.11
```

The `data/` directory is excluded from version control.

## Setup

**Prerequisites:** Python 3.11, Git, and the raw dataset.

```bash
git clone https://github.com/Neelkanth121/Traffic_Flow_Prediction.git
cd Traffic_Flow_Prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
mkdir -p data/raw data/processed # Windows: mkdir data\raw data\processed
```

Place the dataset at `data/raw/all_data_sorted.csv`. It must be semicolon-separated with these columns:

```text
sensor;date;time;lane;speed;max_speed;size
```

`date` uses `YYYY/MM/DD` and `time` uses `HH:MM:SS`.

## Usage

```bash
jupyter notebook
```

Open the `notebooks/` folder and run all cells in this order:

1. `preprocessing.ipynb` writes `data/processed/flow_150_data.csv`.
2. `EDA.ipynb` plots the processed data.
3. `ModelTraining.ipynb` trains the three models and prints the comparison.

## Implementation Details

**Time series construction.** Detections from all lanes of the sensor are combined. Flow is the number of detections per interval, and density is computed as `flow / average speed`. The 537 intervals with no detections are filled with 0, keeping the series continuous.

**Forecasting setup.** The only model input is past flow. Each sample uses 96 consecutive rows, and its target is 7 intervals (17.5 minutes) after the last input. This produces 52,890 samples. LSTM inputs are scaled before training.

**Validation.** Each of the four blocks has 10,577 training and 2,645 test samples. A new model is trained per block, and metrics are computed on the pooled test predictions.

| Model | Configuration |
|---|---|
| Random Forest | 100 trees, max depth 16 |
| XGBoost | 100 trees, max depth 6, learning rate 0.1 |
| LSTM | 50 units (sigmoid) + dense output; Adam 0.001, MSE, 15 epochs, batch size 64 |

## Results

<!-- TODO: update the table, the text below it and the RMSE claim in Overview after rerunning the notebooks -->

Errors are in vehicles per 150-second interval.

| Model | RMSE | MAE | Hit Ratio | Run time (4 blocks) |
|---|---:|---:|---:|---:|
| Random Forest | 9.51 | 6.86 | 74.99% | 18.25 s |
| **XGBoost** | **9.44** | **6.82** | 74.78% | **2.60 s** |
| LSTM | 12.52 | 8.91 | 70.06% | 216.51 s |

Random Forest and XGBoost perform almost identically on accuracy. The LSTM trails on all three metrics in this configuration, which should not be read as a general verdict on recurrent models. Run time covers training and prediction, with the LSTM on CPU.

**Hit ratio** is the share of test samples where the predicted and actual values move in the same direction relative to the actual value six rows before the target.

## Limitations

- Results cover a single sensor.
- The hit ratio's reference value is one step later than the last model input, so it is not a true forecast-time direction measure.
- There is no naive (last-value) baseline.
- The LSTM holds out 20% of each training block for validation, so it fits on less data than the tree models.

## Future Improvements

- Align the target to exactly 15 minutes, and add a last-value baseline.
- Use expanding-window validation with a gap between training and test data.
- Add early stopping to the LSTM.
- Test whether the already derived speed, density and day-of-week features, plus time of day, reduce error.

## Author

**D. Neelkanth** · [github.com/Neelkanth121](https://github.com/Neelkanth121)