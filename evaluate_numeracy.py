"""
Image Evaluation using Claude Opus 4.5 as LLM Judge

This script compares baseline vs enhanced generated images based on:
- Object count correctness relative to the prompt
- Spatial placement accuracy

For each pair, Claude determines preference: Left (baseline) or Right (enhanced)
"""

import os
import json
import base64
import argparse
import glob
import re
from typing import List, Dict, Any, Optional, Tuple
import anthropic


# System prompt for image evaluation
SYSTEM_PROMPT = """You are an expert image evaluator for text-to-image generation.

Your task is to compare two generated images against their respective prompts and determine which image better represents the objects and their counts/placements.

EVALUATION CRITERIA:

1. OBJECT COUNT ACCURACY (Most Important):
   - Count each type of object mentioned in the prompt
   - Count the same objects in the image
   - The image with more correct object counts is preferred

2. SPATIAL PLACEMENT (Secondary):
   - Check if objects are placed as described (e.g., "behind", "in front of", "to the right")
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
    "baseline_analysis": {
        "prompt": "the baseline prompt",
        "object_counts": {"object_name": {"expected": N, "found": M}, ...},
        "correct_counts": X,
        "total_objects": Y,
        "spatial_accuracy": "description of spatial correctness"
    },
    "enhanced_analysis": {
        "prompt": "the enhanced prompt", 
        "object_counts": {"object_name": {"expected": N, "found": M}, ...},
        "correct_counts": X,
        "total_objects": Y,
        "spatial_accuracy": "description of spatial correctness"
    },
    "preference": "Left" or "Right",
    "reasoning": "Brief explanation of why one is preferred based on object counts and placement"
}

IMPORTANT:
- "Left" = Baseline image is preferred
- "Right" = Enhanced image is preferred
- Base your preference PRIMARILY on correct object counts
- If counts are equal, use spatial accuracy as tiebreaker
- Be objective and thorough in counting objects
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


def evaluate_image_pair(
    client: anthropic.Anthropic,
    baseline_image_path: str,
    enhanced_image_path: str,
    baseline_prompt: str,
    enhanced_prompt: str,
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    Evaluate a pair of images using Claude as judge.
    
    Args:
        client: Configured Anthropic client
        baseline_image_path: Path to baseline image
        enhanced_image_path: Path to enhanced image
        baseline_prompt: Original baseline prompt
        enhanced_prompt: Enhanced prompt
        max_retries: Number of retries on failure
    
    Returns:
        Dictionary with evaluation results
    """
    # Encode both images
    baseline_b64 = encode_image_to_base64(baseline_image_path)
    enhanced_b64 = encode_image_to_base64(enhanced_image_path)
    
    baseline_media = get_image_media_type(baseline_image_path)
    enhanced_media = get_image_media_type(enhanced_image_path)
    
    user_message = [
        {
            "type": "text",
            "text": f"""Please evaluate these two generated images:

LEFT IMAGE (Baseline):
Prompt: "{baseline_prompt}"

RIGHT IMAGE (Enhanced):  
Prompt: "{enhanced_prompt}"

Compare both images and determine which one better represents its prompt based on:
1. Correct object counts (most important)
2. Spatial placement accuracy
3. Object clarity

Return your evaluation as a JSON object."""
        },
        {
            "type": "text",
            "text": "LEFT IMAGE (Baseline):"
        },
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": baseline_media,
                "data": baseline_b64
            }
        },
        {
            "type": "text",
            "text": "RIGHT IMAGE (Enhanced):"
        },
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": enhanced_media,
                "data": enhanced_b64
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
            return result
            
        except json.JSONDecodeError as e:
            print(f"  JSON parse error (attempt {attempt + 1}): {e}")
            # Try to extract preference from raw response
            if "Left" in response_text or "left" in response_text.lower():
                return {"preference": "Left", "reasoning": "Parsed from raw response", "raw": response_text}
            elif "Right" in response_text or "right" in response_text.lower():
                return {"preference": "Right", "reasoning": "Parsed from raw response", "raw": response_text}
        except anthropic.RateLimitError as e:
            print(f"  Rate limit error (attempt {attempt + 1}): {e}")
            import time
            time.sleep(60)
        except Exception as e:
            print(f"  API error (attempt {attempt + 1}): {e}")
            import time
            time.sleep(2 ** attempt)
    
    return {
        "preference": "Unknown",
        "reasoning": "Failed to evaluate",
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
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run full evaluation comparing baseline vs enhanced images.
    
    Returns:
        Dictionary with all results and summary statistics
    """
    # Read prompts
    baseline_prompts = read_prompts(baseline_prompts_file)
    enhanced_prompts = read_prompts(enhanced_prompts_file)
    
    # Ensure same number of prompts
    num_pairs = min(len(baseline_prompts), len(enhanced_prompts))
    if limit:
        num_pairs = min(num_pairs, limit)
    
    if verbose:
        print(f"Evaluating {num_pairs} image pairs...")
    
    results = []
    left_wins = 0  # Baseline wins
    right_wins = 0  # Enhanced wins
    ties = 0
    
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
            print(f"  Baseline prompt: {baseline_prompts[i][:60]}...")
            print(f"  Enhanced prompt: {enhanced_prompts[i][:60]}...")
        
        # Evaluate
        eval_result = evaluate_image_pair(
            client=client,
            baseline_image_path=baseline_img,
            enhanced_image_path=enhanced_img,
            baseline_prompt=baseline_prompts[i],
            enhanced_prompt=enhanced_prompts[i]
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
        preference = eval_result.get("preference", "Unknown")
        if preference == "Left":
            left_wins += 1
            if verbose:
                print(f"  Preference: LEFT (Baseline) ✓")
        elif preference == "Right":
            right_wins += 1
            if verbose:
                print(f"  Preference: RIGHT (Enhanced) ✓")
        else:
            ties += 1
            if verbose:
                print(f"  Preference: {preference}")
        
        if verbose and "reasoning" in eval_result:
            print(f"  Reasoning: {eval_result['reasoning'][:100]}...")
    
    # Summary
    summary = {
        "total_pairs": len(results),
        "baseline_wins": left_wins,
        "enhanced_wins": right_wins,
        "ties_or_unknown": ties,
        "baseline_win_rate": left_wins / len(results) if results else 0,
        "enhanced_win_rate": right_wins / len(results) if results else 0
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
        description="Evaluate baseline vs enhanced images using Claude Opus 4.5"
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
        default="evaluation_results_3d.json",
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
        "--verbose",
        action="store_true",
        default=True,
        help="Print progress and results"
    )
    return parser


def main():
    args = get_parser().parse_args()
    
    # Setup Claude
    print("Setting up Claude Opus 4.5 model...")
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
        verbose=args.verbose
    )
    
    # Print summary
    summary = results["summary"]
    print(f"\n{'='*60}")
    print("=== EVALUATION SUMMARY ===")
    print(f"{'='*60}")
    print(f"Total pairs evaluated: {summary['total_pairs']}")
    print(f"")
    print(f"Baseline (Left) wins:  {summary['baseline_wins']} ({summary['baseline_win_rate']*100:.1f}%)")
    print(f"Enhanced (Right) wins: {summary['enhanced_wins']} ({summary['enhanced_win_rate']*100:.1f}%)")
    print(f"Ties/Unknown:          {summary['ties_or_unknown']}")
    print(f"")
    
    if summary['enhanced_wins'] > summary['baseline_wins']:
        print("🎉 Enhanced prompts produced BETTER images overall!")
    elif summary['baseline_wins'] > summary['enhanced_wins']:
        print("📊 Baseline prompts produced better images overall.")
    else:
        print("🤝 Both approaches performed similarly.")


if __name__ == "__main__":
    main()

