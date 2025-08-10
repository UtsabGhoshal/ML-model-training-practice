# Stock Market Prediction Model

This project implements a machine learning model for stock market prediction using historical data and various ML techniques.

## Project Structure

- `data/`: Directory for storing stock data
- `models/`: Directory for saving trained models
- `src/`: Source code
  - `data_collection.py`: Scripts for fetching stock data
  - `data_preprocessing.py`: Data cleaning and feature engineering
  - `model_training.py`: ML model implementation and training
  - `model_evaluation.py`: Evaluation metrics and visualization
  - `prediction.py`: Making predictions with trained models
- `notebooks/`: Jupyter notebooks for exploration and visualization
- `main.py`: Main script to run the entire pipeline

## Setup

1. Create a virtual environment:
   ```
   python -m venv .venv
   ```

2. Activate the virtual environment:
   - Windows: `.venv\Scripts\activate`
   - Unix/MacOS: `source .venv/bin/activate`

3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Run the main script:
   ```
   python main.py
   ```

2. For interactive exploration, use the Jupyter notebooks in the `notebooks/` directory.

## Model Features

- Historical price data analysis
- Technical indicators as features
- LSTM neural networks for time series prediction
- Traditional ML models (Random Forest, XGBoost) for comparison
- Evaluation metrics and visualization tools