import pandas as pd
import argparse

def load_stories(csv_file):
    return pd.read_csv(csv_file)

def display_story(row):
    print("=" * 80)
    print(f"[{row.name}] Model: {row.get('model', 'N/A')}")
    print(f"Prompt:\n{row['prompt']}\n")
    print(f"Story:\n{row['story']}\n")
    print("Scores:")
    print(f"  Grammar     : {row['grammar']}")
    print(f"  Engagement  : {row['engagement']}")
    print(f"  Originality : {row['originality']}")
    print(f"  Character   : {row['character']}")
    print(f"Summary       : {row.get('summary', '')}")
    print("=" * 80)

def browse_stories(df, model_filter=None, start_index=0):
    if model_filter:
        df = df[df['model'] == model_filter]

    if df.empty:
        print("No stories found for the given filter.")
        return

    i = start_index
    while 0 <= i < len(df):
        display_story(df.iloc[i])
        command = input("[N]ext, [P]rev, [Q]uit, or index to jump: ").strip().lower()
        if command == "q":
            break
        elif command == "n":
            i += 1
        elif command == "p":
            i = max(0, i - 1)
        elif command.isdigit():
            idx = int(command)
            if 0 <= idx < len(df):
                i = idx
            else:
                print("Index out of range.")
        else:
            print("Unrecognized command.")

def main():
    parser = argparse.ArgumentParser(description="Interactive story viewer for evaluated story CSVs")
    parser.add_argument("--csv", required=True, help="Path to evaluated_stories_<model>.csv")
    parser.add_argument("--model", help="Optional model name to filter by")
    parser.add_argument("--start", type=int, default=0, help="Start index (default: 0)")
    args = parser.parse_args()

    df = load_stories(args.csv)

    if "model" not in df.columns:
        df["model"] = args.model or "unknown"

    browse_stories(df, model_filter=args.model, start_index=args.start)

if __name__ == "__main__":
    main()
