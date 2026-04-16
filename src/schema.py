from pydantic import BaseModel, Field

class FileIdentity(BaseModel):
    """Information used to identify a financial report."""
    ticker: str = Field(description="The stock ticker symbol OR trading symbol(s) in uppercase (e.g., GOOG, TSLA).")
    year: int = Field(description="The fiscal year the report covers.")
    company: str = Field(description="The full name of the company.")