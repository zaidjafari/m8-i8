"""Module 8 — Integration Task: RAG Service."""

import json
import re
import string
import torch
import weaviate
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Module-level shared constants and models loaded once for performance
_TOKENIZER = AutoTokenizer.from_pretrained("google/flan-t5-base")
_MODEL = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

CLASS_NAME = "Post"

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "arent", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "cant", "cannot",
    "could", "couldnt", "did", "didnt", "do", "does", "doesnt", "doing", "dont", "down", "during", "each", "few",
    "for", "from", "further", "had", "hadnt", "has", "hasnt", "have", "havent", "having", "he", "hed", "hell", "hes",
    "her", "here", "heres", "herself", "him", "himself", "his", "how", "hows", "i", "id", "ill", "im", "ive",
    "if", "in", "into", "is", "isnt", "it", "its", "itself", "lets", "me", "more", "most", "mustnt", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out",
    "over", "own", "same", "shant", "she", "shed", "shell", "shes", "should", "shouldnt", "so", "some", "such", "than",
    "that", "thats", "the", "their", "theirs", "them", "themselves", "then", "there", "theres", "these", "they",
    "theyd", "theyll", "theyre", "theve", "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "wasnt", "we", "wed", "well", "were", "weve", "werent", "what", "whats", "when", "whens", "where", "wheres",
    "which", "while", "who", "whos", "whom", "why", "whys", "with", "wont", "would", "wouldnt", "you", "youd", "youll",
    "youre", "youve", "your", "yours", "yourself", "yourselves"
}

ABSTAIN_PHRASES = [
    "i don't know", "i do not know", "not in the context", 
    "the context does not", "cannot be answered", "no information"
]


def retrieve(query: str, k: int = 5) -> list[dict]:
    """Wrap hybrid search to retrieve structured context dictionary fields."""
    client = weaviate.Client("http://localhost:8080")
    
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    qv = embedder.encode(query, convert_to_numpy=True).astype("float32").tolist()
    
    response = (
        client.query.get(CLASS_NAME, ["doc_id", "title", "answer_text"])
        .with_hybrid(query=query, vector=qv, alpha=0.5)
        .with_limit(k)
        .do()
    )
    
    try:
        hits = response["data"]["Get"][CLASS_NAME]
        return [
            {
                "doc_id": hit.get("doc_id", ""),
                "title": hit.get("title", ""),
                "answer_text": hit.get("answer_text", "")
            }
            for hit in hits
        ]
    except (KeyError, TypeError):
        return []


def build_prompt(query: str, contexts: list[dict]) -> str:
    """Return the methodology-canonical prompt string with precise structural truncation."""
    prompt_lines = [
        'Answer the question using only the context. If the context does not contain the answer, say "I don\'t know."',
        "",
        "Context:"
    ]
    
    for i, ctx in enumerate(contexts):
        idx = i + 1
        title = ctx.get("title", "").strip()
        ans_text = ctx.get("answer_text", "")
        
        tokens = ans_text.split()
        truncated_ans = " ".join(tokens[:80])
        
        prompt_lines.append(f"[{idx}] {title}: {truncated_ans}")
        
    prompt_lines.append("")
    prompt_lines.append(f"Question: {query}")
    prompt_lines.append("Answer:")
    
    return "\n".join(prompt_lines)


def generate(prompt: str) -> str:
    """Run the prompt through flan-t5-base using strict greedy decoding."""
    inputs = _TOKENIZER(prompt, return_tensors="pt", truncation=True, max_length=512)
    
    with torch.no_grad():
        outputs = _MODEL.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=128,
            num_beams=1
        )
        
    return _TOKENIZER.decode(outputs[0], skip_special_tokens=True).strip()


def rag_pipeline(query: str, k: int = 5) -> dict:
    """Full RAG: retrieve -> build_prompt -> generate -> return structured mapping."""
    contexts = retrieve(query, k=k)
    prompt = build_prompt(query, contexts)
    answer = generate(prompt)
    return {
        "query": query,
        "answer": answer,
        "contexts": contexts,
        "prompt": prompt
    }


def groundedness_score(answer: str, contexts: list[dict]) -> float:
    """Compute content-word intersection over total clean tokens in answer."""
    def clean_and_tokenize(text: str) -> list[str]:
        lowered = text.lower()
        translator = str.maketrans(string.punctuation, " " * len(string.punctuation))
        spaced_text = lowered.translate(translator)
        tokens = spaced_text.split()
        return [t for t in tokens if t not in STOPWORDS]

    ans_tokens = clean_and_tokenize(answer)
    if not ans_tokens:
        return 0.0
        
    ctx_combined = " ".join([c.get("answer_text", "") for c in contexts])
    ctx_tokens = set(clean_and_tokenize(ctx_combined))
    
    intersection = [t for t in ans_tokens if t in ctx_tokens]
    return float(len(intersection) / len(ans_tokens))


def evaluate_rag(eval_path: str) -> dict:
    """Evaluate the RAG application over the evaluation rows partitioned by difficulty."""
    rows = []
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                
    main_recalls = []
    main_groundedness = []
    borderline_abstains = []
    borderline_groundedness = []
    per_question = []
    
    for idx, row in enumerate(rows):
        # FIX: Adjusted to parse 'question' key dynamically from data/rag_eval.jsonl
        query = row["question"]
        diff = row["difficulty"]
        
        res = rag_pipeline(query, k=5)
        ans = res["answer"]
        ctxs = res["contexts"]
        
        g_score = groundedness_score(ans, ctxs)
        ans_lower = ans.lower()
        
        has_abstain_phrase = any(p in ans_lower for p in ABSTAIN_PHRASES)
        short_and_ungrounded = (len(ans.strip()) <= 20) and (g_score <= 0.2)
        abstained = 1.0 if (has_abstain_phrase or short_and_ungrounded) else 0.0
        
        if diff in ["single_fact", "single_doc_synthesis"]:
            expected_keywords = row.get("expected_answer_keywords", [])
            if not expected_keywords:
                recall = 0.0
            else:
                matched_count = 0
                ans_words = set(re.findall(r'\b\w+\b', ans_lower))
                for kw in expected_keywords:
                    if kw.lower() in ans_words:
                        matched_count += 1
                recall = float(matched_count / len(expected_keywords))
                
            main_recalls.append(recall)
            main_groundedness.append(g_score)
            
            per_question.append({
                "row_index": idx,
                "difficulty": diff,
                "question": query,
                "answer": ans,
                "groundedness": g_score,
                "matched_keywords": recall
            })
            
        elif diff == "borderline":
            borderline_abstains.append(abstained)
            borderline_groundedness.append(g_score)
            
            per_question.append({
                "row_index": idx,
                "difficulty": diff,
                "question": query,
                "answer": ans,
                "groundedness": g_score,
                "abstained": bool(abstained)
            })
            
    import numpy as np
    return {
        "answer_keyword_recall_main": float(np.mean(main_recalls)) if main_recalls else 0.0,
        "borderline_abstain_rate": float(np.mean(borderline_abstains)) if borderline_abstains else 0.0,
        "mean_groundedness_main": float(np.mean(main_groundedness)) if main_groundedness else 0.0,
        "mean_groundedness_borderline": float(np.mean(borderline_groundedness)) if borderline_groundedness else 0.0,
        "per_question": per_question
    }