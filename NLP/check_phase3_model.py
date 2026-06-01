from src.nlp.run_pipeline import get_classifier


def main() -> None:
    print("Phase 3 PhoBERT Model Smoke Test")
    print("================================")

    classifier = get_classifier()
    print("Classifier loaded successfully.")
    print(f"Classifier type: {type(classifier).__name__}")

    if hasattr(classifier, "model"):
        print(f"Model name: {classifier.model_name}")
        print(f"num_labels: {classifier.model.config.num_labels}")
        print(f"id2label  : {classifier.model.config.id2label}")
        print(f"label2id  : {classifier.model.config.label2id}")
        print(f"normalized: {classifier.normalized_id2label}")

    samples = [
        "Doanh nghiệp ghi nhận lợi nhuận tăng mạnh và triển vọng tích cực.",
        "Kết quả kinh doanh ổn định, chưa có biến động đáng kể.",
        "Công ty đối mặt áp lực nợ xấu và lợi nhuận suy giảm.",
    ]

    for index, text in enumerate(samples, start=1):
        print("\n" + "=" * 80)
        print(f"Sample {index}")
        print(text)

        result = classifier.predict_with_metadata(text)

        print("Prediction:")
        print(f"  score      : {result['score']}")
        print(f"  label      : {result['label']}")
        print(f"  signal     : {result['signal']}")
        print(f"  confidence : {result['confidence']}")

    print("\nPhase 3 model test finished.")


if __name__ == "__main__":
    main()