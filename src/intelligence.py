from llama_index.core.tools import FunctionTool
import yfinance as yf

# doc-strings under function definition are used as tool descriptions
def get_current_stock_price(ticker: str) -> str:
    """Fetches the current market price for a given stock ticker."""
    stock = yf.Ticker(ticker)
    price = stock.fast_info['last_price']
    return f"The current stock price for {ticker} is ${price:.2f}"

def calculate_roi(net_income: float, total_investment: float) -> str:
    """Calculates Return on Investment (ROI)."""
    try:
        roi = (net_income / total_investment) * 100
        return f"The ROI is {roi:.2f}%"
    except ZeroDivisionError:
        return "Investment cannot be zero."

def calculate_debt_to_equity(total_liabilities: float, total_shareholders_equity: float) -> str:
    """Calculates the Debt-to-Equity (D/E) ratio."""
    try:
        ratio = total_liabilities / total_shareholders_equity
        return f"The Debt-to-Equity ratio is {ratio:.2f}"
    except ZeroDivisionError:
        return "Equity cannot be zero."

stock_tool = FunctionTool.from_defaults(fn=get_current_stock_price)
roi_tool = FunctionTool.from_defaults(fn=calculate_roi)
de_tool = FunctionTool.from_defaults(fn=calculate_debt_to_equity)