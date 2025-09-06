from datasets import load_dataset
import json
from pathlib import Path
import argparse

def extract_prompts(dataset_name="lars1234/story_writing_benchmark",
                    subset="llama",
                    output_file="data/story_prompts.jsonl"):
    print(f"🔄 Loading dataset subset: {subset}")
    ds = load_dataset(dataset_name, name=subset, split="train")
    print(f"Unique prompts: {len(set(ex['prompt'] for ex in ds if ex['prompt']))}")
    # print(f"Unique beginnings: {len(set(ex['story_beginning'] for ex in ds))}")

    print("🔍 Filtering for language='en' and generation_type='complete'...")
    filtered = ds.filter(lambda ex: ex["language"] == "en" and ex["generation_type"] == "complete")

    print(f"✅ Filtered down to {len(filtered)} rows. Deduplicating prompts...")

    seen = set()
    unique_prompts = []

    for ex in filtered:
        prompt = ex["prompt"]
        if prompt not in seen:
            seen.add(prompt)
            unique_prompts.append({
                "prompt": prompt,
                "theme": ex.get("theme", "unknown"),
                "time_period": ex.get("time_period", "unknown")
            })

    print(f"📝 Extracted {len(unique_prompts)} unique prompts. Saving to {output_file}...")

    with open(output_file, "w", encoding="utf-8") as f:
        for entry in unique_prompts:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("✅ Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract unique story prompts from HF dataset.")
    parser.add_argument("--output", default="data/story_prompts.jsonl", help="Path to output JSONL file")
    parser.add_argument("--subset", default="llama", help="Subset/config name (e.g., story_eval_llama3)")
    args = parser.parse_args()

    extract_prompts(subset=args.subset, output_file=args.output)
