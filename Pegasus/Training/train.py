# train_pegasus.py

import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import torch
from transformers import (
    PegasusForConditionalGeneration,
    PegasusTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)

from load_dataset import load_cnn_dailymail
from preprocess import preprocess_dataset


def train():

    MODEL_NAME = "google/pegasus-xsum"

    print("Loading tokenizer...")
    tokenizer = PegasusTokenizer.from_pretrained(MODEL_NAME)

    print("Loading dataset...")
    dataset = load_cnn_dailymail("small")

    # small subset to avoid RAM crash
    dataset = dataset.select(range(50))

    dataset = dataset.train_test_split(test_size=0.1)

    train_data = dataset["train"]
    val_data = dataset["test"]

    print("Preprocessing dataset...")
    tokenized_train = preprocess_dataset(train_data)
    tokenized_val = preprocess_dataset(val_data)

    print("Loading model...")
    model = PegasusForConditionalGeneration.from_pretrained(MODEL_NAME)

    # ✅ Enable gradient checkpointing HERE
    model.gradient_checkpointing_enable()

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model
    )

    training_args = TrainingArguments(
        output_dir="./results_pegasus",

        learning_rate=5e-4,

        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,

        gradient_accumulation_steps=4,

        num_train_epochs=1,

        logging_steps=5,
        save_total_limit=1,

        report_to="none"
    )

    print("Initializing Trainer...")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    print("Starting training...\n")

    trainer.train()

    print("Training completed!")

    save_path = "../Saved_model/pegasus_fast"

    print(f"Saving model to {save_path} ...")

    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    print("Model saved successfully!")


if __name__ == "__main__":
    train()