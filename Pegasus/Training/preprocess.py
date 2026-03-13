# preprocess_pegasus.py

from transformers import PegasusTokenizer

MODEL_NAME = "google/pegasus-cnn_dailymail"

tokenizer = PegasusTokenizer.from_pretrained(MODEL_NAME)


def preprocess_function(batch):

    model_inputs = tokenizer(
        batch["article"],
        max_length=256,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        batch["highlights"],
        max_length=64,
        truncation=True,
        padding="max_length"
    )

    # Replace padding token id with -100
    labels["input_ids"] = [
        [(token if token != tokenizer.pad_token_id else -100) for token in label]
        for label in labels["input_ids"]
    ]

    model_inputs["labels"] = labels["input_ids"]

    return model_inputs


def preprocess_dataset(dataset):

    tokenized_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset.column_names
    )

    return tokenized_dataset