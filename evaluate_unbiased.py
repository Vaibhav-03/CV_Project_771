"""
UNBIASED Image Evaluation using Claude Opus 4.5 as VLM Judge

Key differences from biased version:
- Uses neutral labels (Image A / Image B) instead of Baseline/Enhanced
- Randomizes image order to prevent position bias
- Does not reveal which image is "enhanced" to the judge
"""

import os
import json
import base64
import argparse
import glob
import random
from typing import List, Dict, Any, Optional
import anthropic


# System prompt - NO mention of baseline/enhanced, handles ties
# Both images evaluated against the SAME prompt for fair comparison
SYSTEM_PROMPT = """You are an expert image evaluator for text-to-image generation.

Your task is to compare two generated images against the SAME prompt and determine which image better represents the objects described.

EVALUATION CRITERIA:

1. OBJECT COUNT ACCURACY (Most Important):
   - Count each type of object mentioned in the prompt
   - Count the same objects visible in each image
   - The image with more correct object counts is preferred

2. SPATIAL PLACEMENT (Secondary):
   - Check if objects are placed as described (e.g., "behind", "in front of", "above", "below")
   - Better spatial accuracy is preferred

3. OBJECT RECOGNITION:
   - Can you clearly identify and distinguish the objects?
   - Clearer, more distinguishable objects are preferred

EVALUATION PROCESS:

For each image:
1. List each object type mentioned in the prompt with expected count
2. Count how many of each object you can see in the image
3. Note any spatial relationships mentioned and whether they are correct

OUTPUT FORMAT - Return ONLY a JSON object:
{
    "prompt": "the shared prompt being evaluated",
    "image_a_analysis": {
        "object_counts": {"object_name": {"expected": N, "found": M}, ...},
        "correct_counts": X,
        "total_object_types": Y,
        "spatial_accuracy": "description of spatial correctness"
    },
    "image_b_analysis": {
        "object_counts": {"object_name": {"expected": N, "found": M}, ...},
        "correct_counts": X,
        "total_object_types": Y,
        "spatial_accuracy": "description of spatial correctness"
    },
    "preference": "A" or "B" or "Tie",
    "reasoning": "Brief explanation of why one is preferred, or why it's a tie"
}

IMPORTANT:
- Both images are evaluated against the SAME prompt
- Base your preference PRIMARILY on correct object counts
- If both images have the SAME number of correct object counts AND similar spatial accuracy, you MUST return "Tie"
- Do NOT favor one image over the other when they perform equally well
- Be objective and thorough in counting objects
- Judge each image fairly based solely on how well it matches the prompt
"""


def setup_claude(api_key: Optional[str] = None) -> anthropic.Anthropic:
    """Set up Claude API with the provided API key."""
    if api_key is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if api_key is None:
            raise ValueError(
                "Please set ANTHROPIC_API_KEY environment variable or pass api_key argument"
            )
    return anthropic.Anthropic(api_key=api_key)


def read_prompts(path: str) -> List[str]:
    """Read prompts from a text file, one per line."""
    with open(path, "r") as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts


def encode_image_to_base64(image_path: str) -> str:
    """Encode an image file to base64 string."""
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def get_image_media_type(image_path: str) -> str:
    """Get the media type based on file extension."""
    ext = os.path.splitext(image_path)[1].lower()
    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp"
    }
    return media_types.get(ext, "image/png")


def find_image_by_index(folder: str, index: int) -> Optional[str]:
    """Find image file by index number in the filename."""
    pattern = os.path.join(folder, f"img_{index}_*")
    matches = glob.glob(pattern)
    if matches:
        return matches[0]
    return None


def evaluate_image_pair_unbiased(
    client: anthropic.Anthropic,
    baseline_image_path: str,
    enhanced_image_path: str,
    baseline_prompt: str,
    enhanced_prompt: str,
    randomize: bool = True,
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    Evaluate a pair of images using Claude as judge - UNBIASED VERSION.
    
    Key changes:
    - Uses neutral labels (Image A / Image B)
    - Randomizes which image is shown first
    - Returns mapping to identify which was baseline/enhanced
    """
    # Encode both images
    baseline_b64 = encode_image_to_base64(baseline_image_path)
    enhanced_b64 = encode_image_to_base64(enhanced_image_path)
    
    baseline_media = get_image_media_type(baseline_image_path)
    enhanced_media = get_image_media_type(enhanced_image_path)
    
    # Randomize order to prevent position bias
    if randomize:
        baseline_is_a = random.choice([True, False])
    else:
        baseline_is_a = True
    
    if baseline_is_a:
        image_a_b64, image_a_media = baseline_b64, baseline_media
        image_b_b64, image_b_media = enhanced_b64, enhanced_media
        mapping = {"A": "baseline", "B": "enhanced"}
    else:
        image_a_b64, image_a_media = enhanced_b64, enhanced_media
        image_b_b64, image_b_media = baseline_b64, baseline_media
        mapping = {"A": "enhanced", "B": "baseline"}
    
    # Use ONLY the baseline prompt for BOTH images (fair comparison)
    evaluation_prompt = baseline_prompt
    
    # Build message with NEUTRAL labels
    user_message = [
        {
            "type": "text",
            "text": f"""Please evaluate these two generated images against the SAME prompt:

Prompt: "{evaluation_prompt}"

Both Image A and Image B were generated to represent this prompt.
Compare both images and determine which one better represents the prompt based on:
1. Correct object counts (most important)
2. Spatial placement accuracy
3. Object clarity

Return your evaluation as a JSON object with preference "A", "B", or "Tie" if both are equally good."""
        },
        {
            "type": "text",
            "text": "Image A:"
        },
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": image_a_media,
                "data": image_a_b64
            }
        },
        {
            "type": "text",
            "text": "Image B:"
        },
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": image_b_media,
                "data": image_b_b64
            }
        }
    ]
    
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model="claude-opus-4-5-20251101",
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": user_message}
                ]
            )
            
            response_text = response.content[0].text.strip()
            
            # Clean up response if wrapped in markdown code blocks
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            response_text = response_text.strip()
            
            result = json.loads(response_text)
            
            # Convert A/B/Tie preference to baseline/enhanced/tie
            raw_preference = result.get("preference", "Unknown")
            if raw_preference in ["A", "B"]:
                actual_preference = mapping[raw_preference]
            elif raw_preference == "Tie":
                actual_preference = "tie"
            else:
                actual_preference = "unknown"
            
            # Add metadata about the randomization
            result["raw_preference"] = raw_preference
            result["image_order"] = mapping
            result["actual_preference"] = actual_preference  # "baseline", "enhanced", or "tie"
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"  JSON parse error (attempt {attempt + 1}): {e}")
            # Try to extract preference from raw response
            if '"preference": "Tie"' in response_text or '"preference":"Tie"' in response_text:
                return {"raw_preference": "Tie", "actual_preference": "tie", "image_order": mapping}
            elif '"preference": "A"' in response_text or '"preference":"A"' in response_text:
                return {"raw_preference": "A", "actual_preference": mapping["A"], "image_order": mapping}
            elif '"preference": "B"' in response_text or '"preference":"B"' in response_text:
                return {"raw_preference": "B", "actual_preference": mapping["B"], "image_order": mapping}
        except anthropic.RateLimitError as e:
            print(f"  Rate limit error (attempt {attempt + 1}): {e}")
            import time
            time.sleep(60)
        except Exception as e:
            print(f"  API error (attempt {attempt + 1}): {e}")
            import time
            time.sleep(2 ** attempt)
    
    return {
        "raw_preference": "Unknown",
        "actual_preference": "Unknown",
        "image_order": mapping,
        "error": "Evaluation failed after retries"
    }


def run_evaluation(
    client: anthropic.Anthropic,
    baseline_prompts_file: str,
    enhanced_prompts_file: str,
    baseline_images_folder: str,
    enhanced_images_folder: str,
    output_file: Optional[str] = None,
    limit: Optional[int] = None,
    randomize: bool = True,
    seed: Optional[int] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run UNBIASED evaluation comparing baseline vs enhanced images.
    """
    # Set random seed for reproducibility
    if seed is not None:
        random.seed(seed)
    
    # Read prompts
    baseline_prompts = read_prompts(baseline_prompts_file)
    enhanced_prompts = read_prompts(enhanced_prompts_file)
    
    # Ensure same number of prompts
    num_pairs = min(len(baseline_prompts), len(enhanced_prompts))
    if limit:
        num_pairs = min(num_pairs, limit)
    
    if verbose:
        print(f"Evaluating {num_pairs} image pairs (UNBIASED mode)...")
        print(f"Randomization: {'ON' if randomize else 'OFF'}")
        if seed is not None:
            print(f"Random seed: {seed}")
    
    results = []
    baseline_wins = 0
    enhanced_wins = 0
    ties = 0
    unknown = 0
    
    # Track position bias
    a_chosen = 0
    b_chosen = 0
    
    for i in range(num_pairs):
        if verbose:
            print(f"\n{'='*60}")
            print(f"Evaluating pair {i+1}/{num_pairs}")
        
        # Find images
        baseline_img = find_image_by_index(baseline_images_folder, i)
        enhanced_img = find_image_by_index(enhanced_images_folder, i)
        
        if not baseline_img:
            print(f"  Warning: Baseline image not found for index {i}")
            continue
        if not enhanced_img:
            print(f"  Warning: Enhanced image not found for index {i}")
            continue
        
        if verbose:
            print(f"  Baseline prompt: {baseline_prompts[i][:50]}...")
            print(f"  Enhanced prompt: {enhanced_prompts[i][:50]}...")
        
        # Evaluate with unbiased method
        eval_result = evaluate_image_pair_unbiased(
            client=client,
            baseline_image_path=baseline_img,
            enhanced_image_path=enhanced_img,
            baseline_prompt=baseline_prompts[i],
            enhanced_prompt=enhanced_prompts[i],
            randomize=randomize
        )
        
        # Record result
        result = {
            "id": i,
            "baseline_prompt": baseline_prompts[i],
            "enhanced_prompt": enhanced_prompts[i],
            "baseline_image": baseline_img,
            "enhanced_image": enhanced_img,
            "evaluation": eval_result
        }
        results.append(result)
        
        # Update counts
        actual_pref = eval_result.get("actual_preference", "unknown")
        raw_pref = eval_result.get("raw_preference", "Unknown")
        
        if actual_pref == "baseline":
            baseline_wins += 1
            if verbose:
                print(f"  Winner: BASELINE (shown as Image {raw_pref})")
        elif actual_pref == "enhanced":
            enhanced_wins += 1
            if verbose:
                print(f"  Winner: ENHANCED (shown as Image {raw_pref})")
        elif actual_pref == "tie":
            ties += 1
            if verbose:
                print(f"  Result: TIE (both images performed equally)")
        else:
            unknown += 1
            if verbose:
                print(f"  Result: Unknown")
        
        # Track position bias (only for non-tie cases)
        if raw_pref == "A":
            a_chosen += 1
        elif raw_pref == "B":
            b_chosen += 1
    
    # Summary with position bias analysis
    total_decided = baseline_wins + enhanced_wins  # Excluding ties
    total_evaluated = baseline_wins + enhanced_wins + ties
    summary = {
        "total_pairs": len(results),
        "baseline_wins": baseline_wins,
        "enhanced_wins": enhanced_wins,
        "ties": ties,
        "unknown": unknown,
        "baseline_win_rate": baseline_wins / total_evaluated if total_evaluated else 0,
        "enhanced_win_rate": enhanced_wins / total_evaluated if total_evaluated else 0,
        "tie_rate": ties / total_evaluated if total_evaluated else 0,
        "position_bias_analysis": {
            "times_A_chosen": a_chosen,
            "times_B_chosen": b_chosen,
            "A_rate": a_chosen / (a_chosen + b_chosen) if (a_chosen + b_chosen) else 0,
            "note": "If A_rate ≈ 0.5, there's no position bias (excludes ties)"
        },
        "randomization_enabled": randomize
    }
    
    output = {
        "summary": summary,
        "results": results
    }
    
    # Save results
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(output, f, indent=2)
        if verbose:
            print(f"\nResults saved to {output_file}")
    
    return output


def get_parser():
    parser = argparse.ArgumentParser(
        description="UNBIASED evaluation of baseline vs enhanced images using Claude Opus 4.5"
    )
    parser.add_argument(
        "--baseline_prompts",
        type=str,
        default="3d_spatial_val/sampled_prompts.txt",
        help="Path to baseline prompts file"
    )
    parser.add_argument(
        "--enhanced_prompts",
        type=str,
        default="3d_spatial_val/enhanced_prompts.txt",
        help="Path to enhanced prompts file"
    )
    parser.add_argument(
        "--baseline_images",
        type=str,
        default="3d_spatial_val/generated_images_baseline",
        help="Folder containing baseline generated images"
    )
    parser.add_argument(
        "--enhanced_images",
        type=str,
        default="3d_spatial_val/generated_images_enhanced",
        help="Folder containing enhanced generated images"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="evaluation_results_unbiased_3d.json",
        help="Output file to save evaluation results"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="Anthropic API key (or set ANTHROPIC_API_KEY env variable)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of pairs to evaluate"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--no-randomize",
        action="store_true",
        help="Disable randomization (for debugging)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print progress and results"
    )
    return parser


def main():
    args = get_parser().parse_args()
    
    # Setup Claude
    print("Setting up Claude Opus 4.5 model (UNBIASED evaluation)...")
    client = setup_claude(args.api_key)
    
    # Run evaluation
    results = run_evaluation(
        client=client,
        baseline_prompts_file=args.baseline_prompts,
        enhanced_prompts_file=args.enhanced_prompts,
        baseline_images_folder=args.baseline_images,
        enhanced_images_folder=args.enhanced_images,
        output_file=args.output_file,
        limit=args.limit,
        randomize=not args.no_randomize,
        seed=args.seed,
        verbose=args.verbose
    )
    
    # Print summary
    summary = results["summary"]
    print(f"\n{'='*60}")
    print("=== UNBIASED EVALUATION SUMMARY ===")
    print(f"{'='*60}")
    print(f"Total pairs evaluated: {summary['total_pairs']}")
    print(f"")
    print(f"Baseline wins:  {summary['baseline_wins']} ({summary['baseline_win_rate']*100:.1f}%)")
    print(f"Enhanced wins:  {summary['enhanced_wins']} ({summary['enhanced_win_rate']*100:.1f}%)")
    print(f"Ties:           {summary['ties']} ({summary['tie_rate']*100:.1f}%)")
    print(f"Unknown:        {summary['unknown']}")
    print(f"")
    print("--- Position Bias Analysis (excluding ties) ---")
    pos = summary['position_bias_analysis']
    print(f"Times Image A chosen: {pos['times_A_chosen']}")
    print(f"Times Image B chosen: {pos['times_B_chosen']}")
    print(f"Image A selection rate: {pos['A_rate']*100:.1f}% (should be ~50% if no position bias)")
    print(f"")
    
    if summary['enhanced_wins'] > summary['baseline_wins']:
        print("🎉 Enhanced prompts produced BETTER images overall!")
    elif summary['baseline_wins'] > summary['enhanced_wins']:
        print("📊 Baseline prompts produced better images overall.")
    else:
        print("🤝 Both approaches performed similarly.")


if __name__ == "__main__":
    main()

