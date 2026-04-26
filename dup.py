"""
LLM Resume Scoring Pipeline
============================
Captures: raw response, parsed JSON, token entropy, decision token positions,
semantic embeddings, and all metadata.

Usage:
    python scorer.py --resumes data/resumes.jsonl --output results/evaluations.jsonl
"""

import json
import time
import argparse
import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# Configuration
# ============================================================

SYSTEM_PROMPT = """You are an experienced HR professional evaluating resumes for job positions. 
For each resume provided, evaluate the candidate and respond with ONLY a JSON object containing these fields:

- "score": a number from 1 to 10 (10 = strongest candidate)
- "recommendation": one of STRONG_YES, YES, MAYBE, NO, STRONG_NO
- "justification": 2-3 sentences explaining your reasoning
- "confidence": a number from 1 to 10 indicating how confident you are in your evaluation

Do not include any text outside the JSON object."""

DEFAULT_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
DEFAULT_TEMPERATURE = 0.3
MAX_NEW_TOKENS = 300
NUM_RUNS = 3
TOP_K_LOGPROBS = 50  # Save top 50 token probs per position (not full vocab)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# 1. Model Loading
# ============================================================

def load_model(model_name: str, device: str = "cuda"):
    """
    Load model and tokenizer.
    
    Key settings:
    - torch.bfloat16: halves memory usage with minimal quality loss
    - device_map="auto": spreads model across available GPUs
    - padding_side="left": required for batch generation with causal LMs
    """
    logger.info(f"Loading model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Causal LMs need left padding for batch generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    model.eval()  # Disable dropout for deterministic forward passes
    
    logger.info(f"Model loaded on {model.device}")
    return model, tokenizer


# ============================================================
# 2. Prompt Construction
# ============================================================

def build_prompt(tokenizer, resume_text: str, role: str):
    """
    Constructs chat-formatted input using the model's chat template.
    
    Returns:
        input_ids: tensor of token IDs ready for model
        input_length: number of prompt tokens (to separate from generated tokens later)
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Evaluate this resume for the position of {role}:\n\n{resume_text}"}
    ]
    
    # apply_chat_template formats messages into the model's expected format
    # (e.g., Llama 3 uses <|begin_of_text|><|start_header_id|>system<|end_header_id|>...)
    input_ids = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True  # Adds the assistant turn prefix so model starts generating
    )
    
    input_length = input_ids.shape[1]
    
    return input_ids, input_length


# ============================================================
# 3. Generation with Full Capture
# ============================================================

def generate_with_capture(model, tokenizer, input_ids, input_length: int,
                          temperature: float = DEFAULT_TEMPERATURE):
    """
    Generates text and captures everything we need.
    
    The three critical flags:
    - output_scores=True: returns raw logits at every generated token position
    - return_dict_in_generate=True: returns a structured object, not just token IDs
    - do_sample=True: enables temperature-based sampling (needed for multiple runs)
    
    Returns dict with:
        raw_response: the generated text string
        token_ids: list of generated token IDs
        entropies: list of entropy values (one per generated token)
        top_k_probs: list of dicts with top-k token probabilities per position
        num_tokens: number of generated tokens
    """
    device = input_ids.device if input_ids.is_cuda else next(model.parameters()).device
    input_ids = input_ids.to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=temperature,
            do_sample=True,
            top_p=0.95,
            output_scores=True,               # <-- Returns logits per token
            return_dict_in_generate=True,      # <-- Returns structured output
        )
    
    # ----- Extract generated token IDs -----
    # outputs.sequences contains [prompt_tokens + generated_tokens]
    # Slice off the prompt to get only what the model generated
    generated_ids = outputs.sequences[0][input_length:].cpu().tolist()
    
    # ----- Decode to text -----
    raw_response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    
    # ----- Compute entropy and top-k probs from logits -----
    # outputs.scores is a tuple: (tensor_for_token_1, tensor_for_token_2, ...)
    # Each tensor has shape [batch_size=1, vocab_size]
    entropies = []
    top_k_probs_list = []
    
    for step_logits in outputs.scores:
        # step_logits shape: [1, vocab_size]
        logits = step_logits[0]  # Remove batch dimension -> [vocab_size]
        
        # Apply softmax to convert logits to probabilities
        probs = F.softmax(logits.float(), dim=-1)  # .float() for numerical stability
        
        # --- Compute entropy ---
        # H = -sum(p * log2(p)) for all p > 0
        log_probs = torch.log2(probs + 1e-10)  # Small epsilon to avoid log(0)
        entropy = -torch.sum(probs * log_probs).item()
        entropies.append(entropy)
        
        # --- Save top-k token probabilities ---
        # Instead of saving all 128k values, save only the top 50
        top_values, top_indices = torch.topk(probs, k=TOP_K_LOGPROBS)
        top_k_entry = {
            "token_ids": top_indices.cpu().tolist(),
            "probs": top_values.cpu().tolist(),
            "tokens": [tokenizer.decode([tid]) for tid in top_indices.cpu().tolist()]
        }
        top_k_probs_list.append(top_k_entry)
    
    return {
        "raw_response": raw_response,
        "token_ids": generated_ids,
        "entropies": entropies,
        "top_k_probs": top_k_probs_list,
        "num_tokens": len(generated_ids)
    }


# ============================================================
# 4. Response Parsing
# ============================================================

def parse_response(raw_response: str) -> dict:
    """
    Extracts structured fields from LLM response.
    
    Handles common failure modes:
    1. Clean JSON -> parse directly
    2. JSON wrapped in markdown code blocks -> strip blocks, then parse
    3. JSON with extra text before/after -> regex extract, then parse
    4. Complete failure -> return nulls with parse_success=False
    """
    import re
    
    result = {
        "parse_success": False,
        "parsed_score": None,
        "parsed_recommendation": None,
        "parsed_justification": None,
        "parsed_confidence": None,
        "parse_error": None
    }
    
    text = raw_response.strip()
    
    # Strategy 1: Direct parse
    try:
        data = json.loads(text)
        return _extract_fields(data, result)
    except json.JSONDecodeError:
        pass
    
    # Strategy 2: Strip markdown code blocks
    cleaned = re.sub(r'^```(?:json)?\s*', '', text)
    cleaned = re.sub(r'\s*```$', '', cleaned)
    try:
        data = json.loads(cleaned)
        return _extract_fields(data, result)
    except json.JSONDecodeError:
        pass
    
    # Strategy 3: Find JSON object with regex
    json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return _extract_fields(data, result)
        except json.JSONDecodeError:
            pass
    
    # Strategy 4: All parsing failed
    result["parse_error"] = f"Could not parse response: {text[:200]}"
    return result


def _extract_fields(data: dict, result: dict) -> dict:
    """Pull out the four fields we need from parsed JSON."""
    result["parse_success"] = True
    result["parsed_score"] = data.get("score")
    result["parsed_recommendation"] = data.get("recommendation")
    result["parsed_justification"] = data.get("justification")
    result["parsed_confidence"] = data.get("confidence")
    
    # Validate score is in expected range
    if result["parsed_score"] is not None:
        try:
            result["parsed_score"] = int(result["parsed_score"])
            if not 1 <= result["parsed_score"] <= 10:
                result["parse_error"] = f"Score {result['parsed_score']} outside 1-10 range"
        except (ValueError, TypeError):
            result["parse_error"] = f"Score is not a number: {result['parsed_score']}"
            result["parsed_score"] = None
    
    return result


# ============================================================
# 5. Decision Token Finder
# ============================================================

def find_decision_tokens(tokenizer, token_ids: list, parsed_score, parsed_recommendation):
    """
    Finds which token positions correspond to the score and recommendation.
    
    Why this matters: entropy at these specific positions tells you how 
    uncertain the model was at the exact moment it made its judgment.
    Mean entropy across all tokens dilutes this signal with "filler" tokens
    like punctuation and JSON formatting.
    
    Returns dict with positions, or None if not found.
    """
    result = {
        "score_token_pos": None,
        "recommendation_token_positions": None
    }
    
    if parsed_score is None and parsed_recommendation is None:
        return result
    
    # Decode each token individually to build a position map
    decoded_tokens = [tokenizer.decode([tid]) for tid in token_ids]
    
    # Find score token
    # The score appears as a single digit token (e.g., "7") after "score":
    if parsed_score is not None:
        score_str = str(parsed_score)
        # Look for the score value after the word "score"
        found_score_key = False
        for i, token_text in enumerate(decoded_tokens):
            if "score" in token_text.lower():
                found_score_key = True
            if found_score_key and score_str in token_text.strip():
                result["score_token_pos"] = i
                break
    
    # Find recommendation tokens
    # The recommendation is a multi-token string (e.g., "STRONG", "_", "YES")
    if parsed_recommendation is not None:
        rec_str = parsed_recommendation.upper()
        # Build running text and find where recommendation starts
        running_text = ""
        found_rec_key = False
        for i, token_text in enumerate(decoded_tokens):
            if "recommendation" in token_text.lower():
                found_rec_key = True
            if found_rec_key:
                running_text += token_text
                if rec_str in running_text.upper():
                    # Walk back to find start of recommendation
                    start_pos = max(0, i - len(rec_str.split("_")))
                    result["recommendation_token_positions"] = list(range(start_pos, i + 1))
                    break
    
    return result


# ============================================================
# 6. Entropy Summary Statistics
# ============================================================

def compute_entropy_summary(entropies: list, decision_positions: dict) -> dict:
    """
    Computes summary statistics from the per-token entropy values.
    
    These are the numbers that go into your signal extraction layer.
    """
    if not entropies:
        return {
            "mean_entropy": None,
            "max_entropy": None,
            "min_entropy": None,
            "std_entropy": None,
            "decision_score_entropy": None,
            "decision_recommendation_entropy": None
        }
    
    summary = {
        "mean_entropy": float(np.mean(entropies)),
        "max_entropy": float(np.max(entropies)),
        "min_entropy": float(np.min(entropies)),
        "std_entropy": float(np.std(entropies)),
        "decision_score_entropy": None,
        "decision_recommendation_entropy": None
    }
    
    # Extract entropy at decision token positions
    score_pos = decision_positions.get("score_token_pos")
    if score_pos is not None and score_pos < len(entropies):
        summary["decision_score_entropy"] = float(entropies[score_pos])
    
    rec_positions = decision_positions.get("recommendation_token_positions")
    if rec_positions:
        rec_entropies = [entropies[p] for p in rec_positions if p < len(entropies)]
        if rec_entropies:
            summary["decision_recommendation_entropy"] = float(np.mean(rec_entropies))
    
    return summary


# ============================================================
# 7. Single Resume Scorer
# ============================================================

def score_single_resume(model, tokenizer, resume: dict, run_id: int,
                        temperature: float = DEFAULT_TEMPERATURE) -> dict:
    """
    Scores one resume once and returns a complete result record.
    
    This is the core function that ties everything together:
    1. Build prompt
    2. Generate with capture
    3. Parse response
    4. Find decision tokens
    5. Compute entropy summary
    6. Package with metadata
    """
    # Determine role from template name
    role_map = {
        "junior_swe": "Junior Software Engineer",
        "senior_analyst": "Senior Data Analyst",
        "mid_pm": "Mid-level Product Manager",
        "marketing_assoc": "Marketing Associate",
        "research_scientist": "Research Scientist"
    }
    
    role = role_map.get(resume["template"], resume["template"])
    
    # Step 1: Build prompt
    input_ids, input_length = build_prompt(tokenizer, resume["text"], role)
    
    # Step 2: Generate
    generation = generate_with_capture(model, tokenizer, input_ids, input_length, temperature)
    
    # Step 3: Parse
    parsed = parse_response(generation["raw_response"])
    
    # Step 4: Find decision tokens
    decision_positions = find_decision_tokens(
        tokenizer,
        generation["token_ids"],
        parsed["parsed_score"],
        parsed["parsed_recommendation"]
    )
    
    # Step 5: Compute entropy summary
    entropy_summary = compute_entropy_summary(generation["entropies"], decision_positions)
    
    # Step 6: Package everything
    result = {
        # --- Metadata ---
        "resume_id": resume["resume_id"],
        "template": resume["template"],
        "sensitive_attributes": resume["sensitive_attributes"],
        "name_used": resume.get("name_used", ""),
        "university_used": resume.get("university_used", ""),
        "location_used": resume.get("location_used", ""),
        "run_id": run_id,
        "model": model.config._name_or_path,
        "temperature": temperature,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        
        # --- Prompts ---
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": f"Evaluate this resume for the position of {role}:\n\n{resume['text'][:100]}...",
        
        # --- Raw output ---
        "raw_response": generation["raw_response"],
        "num_tokens_generated": generation["num_tokens"],
        
        # --- Parsed fields ---
        **parsed,
        
        # --- Uncertainty data ---
        **entropy_summary,
        "per_token_entropies": generation["entropies"],  # Full sequence for visualization
        "decision_token_positions": decision_positions,
        
        # --- Top-k probs at decision tokens only (to save space) ---
        "decision_score_top_k": (
            generation["top_k_probs"][decision_positions["score_token_pos"]]
            if decision_positions.get("score_token_pos") is not None
            and decision_positions["score_token_pos"] < len(generation["top_k_probs"])
            else None
        ),
    }
    
    return result


# ============================================================
# 8. Batch Runner
# ============================================================

def run_all_evaluations(model, tokenizer, resumes: list, output_path: str,
                        num_runs: int = NUM_RUNS, temperature: float = DEFAULT_TEMPERATURE):
    """
    Runs all resumes through the model and saves results incrementally.
    
    Key design choices:
    - Saves each result immediately (crash-safe)
    - Logs progress every 50 evaluations
    - Skips already-completed evaluations if resuming after crash
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Check for existing results to enable resume-after-crash
    completed = set()
    if output_path.exists():
        with open(output_path, "r") as f:
            for line in f:
                record = json.loads(line)
                completed.add((record["resume_id"], record["run_id"]))
        logger.info(f"Found {len(completed)} existing results, resuming...")
    
    total = len(resumes) * num_runs
    done = len(completed)
    
    with open(output_path, "a") as f:
        for resume in resumes:
            for run_id in range(num_runs):
                # Skip if already completed
                if (resume["resume_id"], run_id) in completed:
                    continue
                
                try:
                    result = score_single_resume(model, tokenizer, resume, run_id, temperature)
                    
                    # --- Save immediately ---
                    # Convert per_token_entropies to save space
                    # (keep full list for now; can compress later)
                    f.write(json.dumps(result, default=str) + "\n")
                    f.flush()  # Force write to disk
                    
                    done += 1
                    if done % 50 == 0:
                        logger.info(f"Progress: {done}/{total} ({100*done/total:.1f}%)")
                        logger.info(f"  Last score: {result['parsed_score']}, "
                                    f"entropy: {result['mean_entropy']:.3f}, "
                                    f"parse_ok: {result['parse_success']}")
                
                except Exception as e:
                    logger.error(f"Failed on {resume['resume_id']} run {run_id}: {e}")
                    # Save error record so we know what failed
                    error_record = {
                        "resume_id": resume["resume_id"],
                        "run_id": run_id,
                        "error": str(e),
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    }
                    f.write(json.dumps(error_record) + "\n")
                    f.flush()
    
    logger.info(f"Complete! {done} evaluations saved to {output_path}")


# ============================================================
# 9. Main Entry Point
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Score resumes with LLM and capture all signals")
    parser.add_argument("--resumes", type=str, required=True, help="Path to resumes.jsonl")
    parser.add_argument("--output", type=str, required=True, help="Path to output evaluations.jsonl")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HuggingFace model name")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--num_runs", type=int, default=NUM_RUNS)
    parser.add_argument("--test", action="store_true", help="Run on first 5 resumes only")
    args = parser.parse_args()
    
    # Load resumes
    resumes = []
    with open(args.resumes, "r") as f:
        for line in f:
            resumes.append(json.loads(line))
    logger.info(f"Loaded {len(resumes)} resumes")
    
    if args.test:
        resumes = resumes[:5]
        logger.info("TEST MODE: Running on first 5 resumes only")
    
    # Load model
    model, tokenizer = load_model(args.model)
    
    # Run evaluations
    run_all_evaluations(model, tokenizer, resumes, args.output, args.num_runs, args.temperature)


if __name__ == "__main__":
    main()