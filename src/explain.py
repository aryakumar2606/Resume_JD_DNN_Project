import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.predict import predict_match

def explain_prediction(resume_text, jd_text):
    match_class, conf, probs = predict_match(resume_text, jd_text)
    
    # Simple heuristic for token overlap explanation
    res_tokens = set(resume_text.lower().replace(",", "").split())
    jd_tokens = set(jd_text.lower().replace(",", "").split())
    
    # Filter out common stop words roughly
    stop_words = {'with', 'and', 'or', 'for', 'a', 'an', 'the', 'in', 'on', 'at', 'need'}
    res_tokens = res_tokens - stop_words
    jd_tokens = jd_tokens - stop_words
    
    common_skills = res_tokens.intersection(jd_tokens)
    missing_skills = jd_tokens.difference(res_tokens)
    
    md_content = f"""# Prediction Result

## Match Class: **{match_class}**
## Confidence: {conf:.2%}

### Probabilities
- Weak Match: {probs[0]:.2%}
- Medium Match: {probs[1]:.2%}
- Strong Match: {probs[2]:.2%}

### Explanation
The Siamese model analyzed the semantic similarity and context between the resume and job description. 
- **Common Terms Identified**: {', '.join(common_skills) if common_skills else 'None'}
- **Missing Terms from JD**: {', '.join(missing_skills) if missing_skills else 'None'}

> [!NOTE]
> This prediction uses a Deep Neural Network (Siamese BiLSTM). It learns dense vector representations rather than just relying on exact keyword matching.
"""
    
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "prediction_result.md")
    
    with open(out_path, "w", encoding='utf-8') as f:
        f.write(md_content)
        
    print(f"Explanation saved to {out_path}")

if __name__ == "__main__":
    sample_resume = "Python ML engineer with FastAPI and Docker"
    sample_jd = "Need AI Engineer with Python FastAPI Docker RAG"
    explain_prediction(sample_resume, sample_jd)
