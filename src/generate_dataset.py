import json
import pandas as pd
import random
import os

def create_hybrid_resume(resume_matched, resume_unmatched):
    matched_words = resume_matched.split()
    unmatched_words = resume_unmatched.split()
    
    half_matched_idx = len(matched_words) // 2
    half_unmatched_idx = len(unmatched_words) // 2
    
    hybrid_words = matched_words[:half_matched_idx] + unmatched_words[half_unmatched_idx:]
    return " ".join(hybrid_words)

def generate_prototype_dataset(input_jsonl_path, output_csv_path, num_rows=2000):
    # Step 1: Random Sampling
    with open(input_jsonl_path, 'r', encoding='utf-8') as f:
        all_lines = f.readlines()
        
    random.seed(42)
    sampled_lines = random.sample(all_lines, num_rows)
    
    # Step 2: Explicit Data Mapping
    dataset_rows = []
    
    for line in sampled_lines:
        data = json.loads(line)
        job_desc = data.get('Job-Description', '').replace('\n', ' ').strip()
        resume_matched = data.get('Resume-matched', '').replace('\n', ' ').strip()
        resume_unmatched = data.get('Resume-unmatched', '').replace('\n', ' ').strip()
        
        # Strong Match
        dataset_rows.append({
            "resume_text": resume_matched,
            "job_description": job_desc,
            "match_label": 2
        })
        
        # Weak Match
        dataset_rows.append({
            "resume_text": resume_unmatched,
            "job_description": job_desc,
            "match_label": 0
        })
        
        # Medium Match
        resume_hybrid = create_hybrid_resume(resume_matched, resume_unmatched)
        dataset_rows.append({
            "resume_text": resume_hybrid,
            "job_description": job_desc,
            "match_label": 1
        })
        
    # Step 3: CSV Export
    df = pd.DataFrame(dataset_rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    print(f"Generated prototype dataset with {len(df)} rows at {output_csv_path}")

if __name__ == "__main__":
    input_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "train.jsonl"))
    output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "prototype_dataset.csv"))
    generate_prototype_dataset(input_path, output_path)
