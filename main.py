import sys
from src.graph.app import run_market_summary

def main():
    if len(sys.argv) > 1:
        ticker = sys.argv[1]
    else:
        ticker = input("Enter a ticker (e.g., AAPL, EURUSD): ").strip() or "AAPL"

    result = run_market_summary(ticker)
    print("\n=== MARKET SUMMARY REPORT ===")
    print(f"Ticker: {result['ticker']}")
    print(f"Price move: {result['price_summary']}")
    print("\nHeadlines summary:")
    print(result["news_summary"])
    print("\nOverall explanation:")
    print(result["final_summary"])
    print("\n(Structured output JSON):")
    print(result)

if __name__ == "__main__":
    main()