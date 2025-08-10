import subprocess
import sys
import os

def install_requirements():
    """Install the required packages from requirements.txt"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("All required packages installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error installing packages: {e}")
        sys.exit(1)

def setup_environment():
    """Set up the project environment"""
    # Create directories if they don't exist
    directories = ['data', 'models', 'notebooks']
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created directory: {directory}")
        else:
            print(f"Directory already exists: {directory}")

def main():
    print("Setting up Stock Market Prediction project...")
    
    # Install requirements
    install_requirements()
    
    # Set up environment
    setup_environment()
    
    print("\nSetup complete! You can now use the stock market prediction system.")
    print("\nTo train a model, run:")
    print("python src/main.py train TICKER --model_type MODEL_TYPE")
    print("Example: python src/main.py train AAPL --model_type lstm")
    
    print("\nTo make predictions, run:")
    print("python src/main.py predict TICKER --model_type MODEL_TYPE")
    print("Example: python src/main.py predict AAPL --model_type lstm")
    
    print("\nYou can also explore the Jupyter notebook in the notebooks directory for a detailed example.")

if __name__ == "__main__":
    main()