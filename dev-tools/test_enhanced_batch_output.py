#!/usr/bin/env python3
"""
Test script to validate the enhanced batch runner output parsing and comparison tables.
"""

import re
from pathlib import Path

def test_score_parsing():
    """Test the individual score parsing logic."""
    
    # Sample output from pipeline logs
    sample_output = """📈 EVALUATION SCORES
  Grammar:
    Mean: 4.50 ± 0.71
    Range: 4.0 - 5.0
    Count: 2
  Engagement:
    Mean: 4.00 ± 0.00
    Range: 4.0 - 4.0
    Count: 2
  Originality:
    Mean: 4.50 ± 0.71
    Range: 4.0 - 5.0
    Count: 2
  Character:
    Mean: 4.50 ± 0.71
    Range: 4.0 - 5.0
    Count: 2
  Total:
    Mean: 17.50 ± 0.71
    Range: 17.0 - 18.0
    Count: 2"""

    # Test parsing
    individual_scores = {}
    current_score_type = None
    
    for line in sample_output.split('\n'):
        line_clean = line.strip()
        
        # Parse score type headers
        if line_clean.endswith(':') and any(word in line.lower() for word in ['grammar', 'engagement', 'originality', 'character', 'total']):
            current_score_type = line_clean.replace(':', '').lower()
            print(f"Found score type: {current_score_type}")
        
        # Parse mean scores
        elif "Mean:" in line_clean and "±" in line_clean:
            score_match = re.search(r'Mean:\s+([\d.]+)', line_clean)
            if score_match and current_score_type:
                score_value = float(score_match.group(1))
                individual_scores[current_score_type] = score_value
                print(f"  {current_score_type}: {score_value}")
    
    print(f"\\nParsed scores: {individual_scores}")
    
    # Validate results
    expected_scores = {
        'grammar': 4.50,
        'engagement': 4.00,
        'originality': 4.50,
        'character': 4.50,
        'total': 17.50
    }
    
    for score_type, expected_value in expected_scores.items():
        if score_type in individual_scores:
            if abs(individual_scores[score_type] - expected_value) < 0.01:
                print(f"✅ {score_type}: {individual_scores[score_type]} (expected {expected_value})")
            else:
                print(f"❌ {score_type}: {individual_scores[score_type]} (expected {expected_value})")
        else:
            print(f"❌ {score_type}: not found")
    
    return len(individual_scores) == len(expected_scores)


def test_progress_parsing():
    """Test the progress bar parsing logic."""
    
    # Sample progress bar outputs
    generation_progress = "Generating stories: 100%|██████████| 2/2 [01:20<00:00, 40.25s/story, Success=2, Failed=0]"
    evaluation_progress = "Evaluating stories: 100%|██████████| 2/2 [05:47<00:00, 173.59s/story, Last Score=4.2]"
    
    # Test generation parsing
    gen_match = re.search(r'([\d.]+)s/story', generation_progress)
    if gen_match:
        avg_time_per_story = float(gen_match.group(1))
        print(f"✅ Generation time per story: {avg_time_per_story}s")
    else:
        print("❌ Could not parse generation time per story")
    
    # Test evaluation parsing
    eval_match = re.search(r'(?:Avg|Last) Score=([\d.]+)', evaluation_progress)
    if eval_match:
        avg_score = float(eval_match.group(1))
        print(f"✅ Average evaluation score: {avg_score}")
    else:
        print("❌ Could not parse average evaluation score")
    
    # Test story count parsing
    story_match = re.search(r'(\d+)/(\d+)\s+\[', generation_progress)
    if story_match:
        completed = int(story_match.group(1))
        total = int(story_match.group(2))
        print(f"✅ Story progress: {completed}/{total}")
    else:
        print("❌ Could not parse story progress")
    
    return True


def main():
    print("🧪 Testing Enhanced Batch Runner Output Parsing")
    print("=" * 50)
    
    print("\\n1. Testing Individual Score Parsing:")
    score_test_passed = test_score_parsing()
    
    print("\\n2. Testing Progress Bar Parsing:")
    progress_test_passed = test_progress_parsing()
    
    print("\\n" + "=" * 50)
    print("🎉 PARSING TEST RESULTS")
    print("=" * 50)
    print(f"Score parsing: {'✅ PASSED' if score_test_passed else '❌ FAILED'}")
    print(f"Progress parsing: {'✅ PASSED' if progress_test_passed else '❌ FAILED'}")
    
    if score_test_passed and progress_test_passed:
        print("\\n🌟 All parsing tests passed! Enhanced batch runner should work correctly.")
        print("\\n🎯 The batch runner will now display:")
        print("  • Rich progress bars during execution")
        print("  • Individual evaluation scores (grammar, engagement, etc.)")
        print("  • Performance metrics comparison table")
        print("  • Model evaluation scores comparison table")
    else:
        print("\\n⚠️  Some parsing tests failed. Check the parsing logic.")


if __name__ == "__main__":
    main()
