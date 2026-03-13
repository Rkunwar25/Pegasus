# model_evaluation_pegasus.py

from evaluate import load
from transformers import PegasusTokenizer, PegasusForConditionalGeneration
from load_dataset import load_cnn_dailymail


MODEL_PATH = "../Saved_model/pegasus_fast"


def generate_summary(model, tokenizer, text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=128,
        num_beams=4,
        early_stopping=True
    )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def evaluate_model():

    tokenizer = PegasusTokenizer.from_pretrained(MODEL_PATH)
    model = PegasusForConditionalGeneration.from_pretrained(MODEL_PATH)

    dataset = load_cnn_dailymail("small").select(range(10))

    rouge = load("rouge")

    predictions = []
    references = []

    for sample in dataset:

        pred = generate_summary(model, tokenizer, sample["article"])

        predictions.append(pred)
        references.append(sample["highlights"])

    scores = rouge.compute(
        predictions=predictions,
        references=references
    )

    print("\nROUGE Scores:\n")
    print(scores)


if __name__ == "__main__":
    evaluate_model()