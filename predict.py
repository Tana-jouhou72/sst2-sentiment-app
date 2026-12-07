from transformers import pipeline

model_id = "TanaPeacer/sst2-bert-sentiment"

def main():
    print("Loading model...")
    clf = pipeline("text-classification", model=model_id)

    print("Type a sentence (or 'q' for quit or exit): ")
    while True:
        text = input("> ").strip()

        if text.lower() in ("q", "quit", "exit"):
            break
        if not text:
            continue

        result = clf(text)[0]
        print(f"{result['label']} ({result['score']:.2%})")

if __name__ == "__main__":
    main()
    