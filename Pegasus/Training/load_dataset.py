# load_dataset.py

from datasets import load_dataset

def load_cnn_dailymail(size="small"):

    if size == "small":
        split = "train[:1000]"
    elif size == "medium":
        split = "train[:10000]"
    elif size == "large":
        split = "train[:50000]"
    else:
        raise ValueError("Size must be one of: small, medium, large")

    dataset = load_dataset(
        "cnn_dailymail",
        "3.0.0",
        split=split
    )

    return dataset


if __name__ == "__main__":
    ds = load_cnn_dailymail("small")
    print(ds)
    print("\nSample article:\n", ds[0]["article"][:300])
    print("\nSample summary:\n", ds[0]["highlights"])
