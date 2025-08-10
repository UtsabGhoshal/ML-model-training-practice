import os
import sys
import argparse
from datetime import datetime, timedelta

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import our modules
from src.data_collection import StockDataCollector
from src.data_preprocessing import StockDataPreprocessor
from src.model_training import StockPredictionModel
from src.model_evaluation import ModelEvaluator
from src.prediction import StockPredictor

def main():
    parser = argparse.ArgumentParser(description='Train and predict stock prices')
    parser.add_argument('ticker', type=str, help='Stock ticker symbol (e.g., AAPL, MSFT)')
    parser.add_argument('--model_type', type=str, choices=['lstm', 'bidirectional', 'rf'], default='lstm',
                        help='Type of model to train')
    parser.add_argument('--training_years', type=int, default=5, help='Number of years of data to use for training')
    parser.add_argument('--prediction_days', type=int, default=10, help='Number of days to predict')
    
    args = parser.parse_args()
    
    # Create directories if they don't exist
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Set date range for training data
    end_date = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
    start_date = ((datetime.now() - timedelta(days=1)) - timedelta(days=365 * args.training_years)).strftime('%Y-%m-%d')
    
    print(f"\n{'='*50}")
    print(f"Stock Market Prediction for {args.ticker}")
    print(f"{'='*50}")
    
    print(f"\n1. Collecting historical data for {args.ticker} from {start_date} to {end_date}...")
    collector = StockDataCollector()
    data = collector.download_stock_data(args.ticker, start_date, end_date)
    
    if data is None or data.empty:
        print(f"Error: Failed to collect data for {args.ticker}")
        return
    
    print(f"   Collected {len(data)} data points")
    
    print(f"\n2. Preprocessing data and adding technical indicators...")
    preprocessor = StockDataPreprocessor()
    data = preprocessor.clean_data(data)
    data = preprocessor.add_technical_indicators(data)
    print(f"   Added technical indicators. Data now has {len(data.columns)} features")
    
    # Save processed data
    data_path = f"data/{args.ticker}_processed_data.csv"
    data.to_csv(data_path)
    print(f"   Saved processed data to {data_path}")
    
    print(f"\n3. Preparing data for {args.model_type.upper()} model training...")
    n_steps_in = 60  # Use 60 days of data to predict
    n_steps_out = 5  # Predict 5 days into the future
    
    X_train, X_test, y_train, y_test, feature_scaler, target_scaler = preprocessor.process_data_for_training(
        data, n_steps_in=n_steps_in, n_steps_out=n_steps_out, test_size=0.2, 
        use_multivariate=(args.model_type != 'rf')
    )
    
    print(f"   Training data shape: {X_train.shape}")
    print(f"   Testing data shape: {X_test.shape}")
    
    print(f"\n4. Training {args.model_type.upper()} model...")
    model_trainer = StockPredictionModel()
    
    if args.model_type == 'lstm':
        model = model_trainer.build_lstm_model(X_train.shape[1:], n_steps_out)
        trained_model = model_trainer.train_lstm_model(model, X_train, y_train, epochs=50, batch_size=32, validation_split=0.1)
    elif args.model_type == 'bidirectional':
        model = model_trainer.build_bidirectional_lstm_model(X_train.shape[1:], n_steps_out)
        trained_model = model_trainer.train_lstm_model(model, X_train, y_train, epochs=50, batch_size=32, validation_split=0.1)
    elif args.model_type == 'rf':
        trained_model = model_trainer.train_random_forest_model(X_train, y_train, n_steps_out=n_steps_out)
    
    # Save model and scalers
    model_trainer.save_model(trained_model, args.ticker, args.model_type)
    model_trainer.save_scalers(feature_scaler, target_scaler, args.ticker)
    print(f"   Model training completed and saved")
    
    print(f"\n5. Evaluating model performance...")
    evaluator = ModelEvaluator()
    predictions, metrics = evaluator.evaluate_model(trained_model, X_test, y_test, target_scaler, args.model_type)
    
    print(f"   Model performance metrics:")
    for metric, value in metrics.items():
        print(f"   - {metric}: {value:.4f}")
    
    # Save evaluation plot
    fig = evaluator.plot_predictions(y_test, predictions, args.ticker, args.model_type)
    fig_path = f"models/{args.ticker}_{args.model_type}_evaluation.png"
    fig.savefig(fig_path)
    print(f"   Saved evaluation plot to {fig_path}")
    
    print(f"\n6. Predicting future prices for the next {args.prediction_days} days...")
    predictor = StockPredictor()
    
    # Prepare input data for prediction
    latest_data = data.tail(n_steps_in)
    X = predictor.prepare_input_data(latest_data, n_steps_in=n_steps_in, use_multivariate=(args.model_type != 'rf'))
    
    # Make predictions
    future_predictions = predictor.predict_future_prices(
        trained_model, X, n_steps_out=args.prediction_days, model_type=args.model_type, target_scaler=target_scaler
    )
    
    # Generate dates for the predictions
    last_date = data.index[-1]
    future_dates = [(last_date + timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(args.prediction_days)]
    
    # Plot the predictions
    fig = predictor.plot_future_predictions(args.ticker, future_predictions, dates=future_dates)
    fig_path = f"models/{args.ticker}_future_predictions.png"
    fig.savefig(fig_path)
    print(f"   Saved future predictions plot to {fig_path}")
    
    print(f"\n7. Predicted prices for {args.ticker} for the next {args.prediction_days} days:")
    print(f"   {'Date':<12} | {'Predicted Price':>15}")
    print(f"   {'-'*12}-+-{'-'*15}")
    for date, price in zip(future_dates, future_predictions):
        print(f"   {date:<12} | ${price:>14.2f}")
    
    print(f"\n{'='*50}")
    print(f"Process completed successfully!")
    print(f"{'='*50}")
    print(f"\nTo view the evaluation plot: {os.path.abspath(f'models/{args.ticker}_{args.model_type}_evaluation.png')}")
    print(f"To view the prediction plot: {os.path.abspath(f'models/{args.ticker}_future_predictions.png')}")

if __name__ == "__main__":
    main()