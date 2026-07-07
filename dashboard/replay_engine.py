"""
Replay engine: advances a pointer through the time-sorted historical orders
to simulate a live event stream. Each call to `get_next_batch()` returns the
next chunk of "incoming" orders, compressed from real elapsed months into a
fast on-screen replay.
"""
import pandas as pd


class ReplayEngine:
    def __init__(self, df: pd.DataFrame, date_col="order date (DateOrders)", batch_size=15):
        self.df = df.sort_values(date_col).reset_index(drop=True)
        self.date_col = date_col
        self.batch_size = batch_size
        self.pointer = 0
        self.total = len(self.df)

    def get_next_batch(self):
        if self.pointer >= self.total:
            self.pointer = 0  # loop the replay
        end = min(self.pointer + self.batch_size, self.total)
        batch = self.df.iloc[self.pointer:end]
        self.pointer = end
        return batch

    def get_window(self, n_batches_back=20):
        """Rolling window of recently 'streamed' orders, for KPI calcs."""
        start = max(0, self.pointer - (self.batch_size * n_batches_back))
        return self.df.iloc[start:self.pointer]

    def progress(self):
        return self.pointer / self.total if self.total else 0
