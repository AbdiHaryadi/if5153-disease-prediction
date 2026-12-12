import json

import pandas as pd

if __name__ == "__main__":
    df = pd.read_csv("data/complaints_data.csv")
    test_filter = df["member-post-date"].apply(lambda x: "Oktober" in x)
    df[~test_filter].to_csv("data/complaints_data_val.csv", index=False)
    df[test_filter].to_csv("data/complaints_data_test.csv", index=False)
