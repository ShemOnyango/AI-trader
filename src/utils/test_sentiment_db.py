from src.utils.sentiment_db import SentimentDatabase

def main():
    try:
        # Initialize the database (will also create tables if not exists)
        db = SentimentDatabase()

        # Create mock sentiment data (simulates what you'd get from real news sentiment processing)
        import pandas as pd

        test_data = pd.DataFrame([
            {
                'symbol': 'AAPL',
                'title': 'Apple unveils new product',
                'summary': 'The new iPhone gets released with major improvements.',
                'sentiment': {
                    'vader_compound': 0.75,
                    'textblob_polarity': 0.6,
                    'combined_score': 0.675
                }
            }
        ])

        # Store it in the database
        db.store_news(test_data)
        print("✅ Test sentiment data inserted successfully!")

    except Exception as e:
        print(f"❌ Failed to connect or insert into the database: {e}")

if __name__ == "__main__":
    main()
