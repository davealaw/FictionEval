from datasets import load_dataset
from collections import defaultdict
import json

def analyze_story_ids(subset="llama", output_jsonl="story_prompt_analysis.jsonl"):
    print(f"🔍 Loading dataset: lars1234/story_writing_benchmark ({subset})")
   # ds = load_dataset("lars1234/story_writing_benchmark", name=subset, split="train")
    ds = load_dataset("lars1234/story_writing_benchmark", name="llama", split="train", trust_remote_code=True, streaming=False)


    print("🔎 Filtering for language='en' and generation_type='complete'")
    filtered = ds.filter(lambda x: x["language"] == "en" and x["generation_type"] == "complete")

    story_data = defaultdict(lambda: {
        "story_id": None,
        "theme": None,
        "time_period": None,
        "generation_count": 0,
        "model_names": set(),
        "temperatures": set(),
        "seeds": set()
    })

    for ex in filtered:
        sid = ex["prompt_id"]
        story_data[sid]["prompt_id"] = sid
        story_data[sid]["theme"] = ex.get("theme", "unknown")
        story_data[sid]["time_period"] = ex.get("time_period", "unknown")
        story_data[sid]["generation_count"] += 1
        story_data[sid]["model_names"].add(ex.get("model_name", "unknown"))
        story_data[sid]["temperatures"].add(ex.get("temperature", "unknown"))
        story_data[sid]["seeds"].add(ex.get("seed", "unknown"))

    print(f"✅ Found {len(story_data)} unique story IDs")

    with open(output_jsonl, "w", encoding="utf-8") as f:
        for entry in story_data.values():
            # Convert sets to lists for JSON compatibility
            entry["model_names"] = sorted(list(entry["model_names"]))
            entry["temperatures"] = sorted(list(entry["temperatures"]))
            entry["seeds"] = sorted(list(entry["seeds"]))
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"📝 Wrote detailed prompt info to {output_jsonl}")

if __name__ == "__main__":
    analyze_story_ids()
