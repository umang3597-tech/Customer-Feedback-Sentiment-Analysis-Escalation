"""Verify data quality and reproducible split."""

from src.data.reviews import split_data

if __name__ == "__main__":
    _, _, _, q = split_data()
    print(q)
