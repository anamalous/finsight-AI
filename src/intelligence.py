from llama_index.core.tools import FunctionTool
import yfinance as yf

def clean_numeric(value):
    if isinstance(value, str):
        # Remove $, commas, and whitespace
        clean_val = value.replace('$', '').replace(',', '').strip()
        return float(clean_val)
    return float(value)

# doc-strings under function definition are used as tool descriptions
def get_current_stock_price(ticker: str) -> str:
    """Fetches the current market price for a given stock ticker."""
    stock = yf.Ticker(ticker)
    price = stock.fast_info['last_price']
    return f"The current stock price for {ticker} is ${price:.2f}"

def calculate_roi(net_income: float, total_investment: float) -> str:
    """Calculates Return on Investment (ROI) using Net Income and Total Investment."""
    try:
        net_income = clean_numeric(net_income)
        total_investment = clean_numeric(total_investment)
        roi = (net_income / total_investment) * 100
        return f"The ROI is {roi:.2f}%"
    except ZeroDivisionError:
        return "Investment cannot be zero."

def calculate_debt_to_equity(total_liabilities: float, total_shareholders_equity: float) -> str:
    """Calculates the Debt-to-Equity (D/E) ratio using Total Liabilities and Total Share Holders Equities."""
    try:
        total_liabilities = clean_numeric(total_liabilities)
        total_shareholders_equity = clean_numeric(total_shareholders_equity)
        ratio = total_liabilities / total_shareholders_equity
        return f"The Debt-to-Equity ratio is {ratio:.2f}"
    except ZeroDivisionError:
        return "Equity cannot be zero."

stock_tool = FunctionTool.from_defaults(fn=get_current_stock_price)
roi_tool = FunctionTool.from_defaults(fn=calculate_roi)
de_tool = FunctionTool.from_defaults(fn=calculate_debt_to_equity)