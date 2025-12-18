"""
Prompt Enhancement using Claude Opus 4.5

This script takes simple numeracy prompts and refines them by:
- Adding relations between objects that naturally co-occur
- Adding artificial placements for objects that don't naturally co-occur
- Introducing attributes to make placements coherent (e.g., "toy airplane" instead of "airplane")
"""

import os
import json
import argparse
from typing import List, Dict, Any, Optional
import anthropic


# System prompt for prompt enhancement
SYSTEM_PROMPT = """You are an expert prompt refiner for text-to-image generation.

Your task is to refine simple object-counting prompts by adding CLEAR SPATIAL RELATIONS to remove ambiguity.

RULES:

1. PRESERVE OBJECT COUNTS: The refined prompt MUST contain exactly the same number of each object type as the original. This is critical - do not add or remove any objects.

2. FOCUS ON SPATIAL RELATIONS: Your main goal is to add clear relative positions between objects:
   - "behind", "in front of", "to the left of", "to the right of"
   - "on top of", "underneath", "beside", "next to"
   - "arranged in a line", "in a row", "stacked", "grouped together"

3. SCALE ADJUSTMENT: If objects don't naturally co-occur at similar scales, make them toys or miniatures:
   - "toy airplane" instead of "airplane"
   - "toy helicopter" instead of "helicopter"
   - "small tent" instead of "tent"
   - Keep it simple - just "toy X" is enough

4. KEEP IT SIMPLE: 
   - Do NOT add decorative adjectives like "vintage", "rustic", "colorful", "vibrant"
   - Do NOT add unnecessary details about materials, textures, or aesthetics
   - Focus ONLY on what objects are present and WHERE they are relative to each other

5. SIMPLE SURFACE: Place objects on a simple surface when needed:
   - "on a table", "on a flat surface", "on the ground"
   - Do NOT elaborate with "wooden table", "rustic surface", etc.

6. OUTPUT FORMAT: Return ONLY a JSON object with this structure:
{
    "original_prompt": "the original prompt",
    "refined_prompt": "your refined prompt with clear positions",
    "reasoning": "brief explanation of spatial relations added"
}

EXAMPLES:

Input: "four ships, two tents and two fish"
Output: {
    "original_prompt": "four ships, two tents and two fish",
    "refined_prompt": "Four toy ships on a tablecloth, with two small tents placed behind the ships and two toy fish in front of the ships.",
    "reasoning": "Added clear relative positions to remove ambiguity while keeping all objects as toys."
}

Input: "three books and four cakes"
Output: {
    "original_prompt": "three books and four cakes",
    "refined_prompt": "Three books stacked on a table, with four cakes placed to the right of the books.",
    "reasoning": "Added relative placement to clarify positions of books and cakes."
}

Input: "six airplanes"
Output: {
    "original_prompt": "six airplanes",
    "refined_prompt": "Six toy airplanes arranged in a line, one behind the other on a flat surface.",
    "reasoning": "Specified linear arrangement to remove ambiguity in airplane positions."
}

Input: "two dogs and three helicopters"
Output: {
    "original_prompt": "two dogs and three helicopters",
    "refined_prompt": "Two dogs sitting on the ground, with three toy helicopters placed in a row to the left of the dogs.",
    "reasoning": "Made helicopters toys for scale coherence. Added clear left-right positioning."
}

Input: "one bicycle, four apples and four chickens"
Output: {
    "original_prompt": "one bicycle, four apples and four chickens",
    "refined_prompt": "One bicycle on the left, four apples arranged in front of the bicycle, and four chickens standing to the right of the bicycle.",
    "reasoning": "Specified positions relative to the bicycle as the central object."
}
"""


def setup_claude(api_key: Optional[str] = None) -> anthropic.Anthropic:
    """
    Set up Claude API with the provided API key.
    
    Args:
        api_key: Anthropic API key. If None, reads from ANTHROPIC_API_KEY env variable.
    
    Returns:
        Configured Anthropic client instance.
    """
    if api_key is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if api_key is None:
            raise ValueError(
                "Please set ANTHROPIC_API_KEY environment variable or pass api_key argument"
            )
    
    client = anthropic.Anthropic(api_key=api_key)
    return client


def read_prompts(path: str) -> List[str]:
    """Read prompts from a text file, one per line."""
    with open(path, "r") as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts


def enhance_prompt(
    client: anthropic.Anthropic,
    prompt: str,
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    Enhance a single prompt using Claude.
    
    Args:
        client: Configured Anthropic client
        prompt: Original simple prompt
        max_retries: Number of retries on failure
    
    Returns:
        Dictionary with original_prompt, refined_prompt, and reasoning
    """
    user_message = f"""Refine this prompt for text-to-image generation:

"{prompt}"

Remember:
- Preserve EXACT object counts
- Make the scene coherent and visually interesting
- Use appropriate attributes and relations
- Return only the JSON object"""

    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model="claude-opus-4-5-20251101",
                max_tokens=1024,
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
            
            # Ensure required fields exist
            if "refined_prompt" not in result:
                result["refined_prompt"] = prompt
            if "original_prompt" not in result:
                result["original_prompt"] = prompt
            if "reasoning" not in result:
                result["reasoning"] = ""
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"  JSON parse error (attempt {attempt + 1}): {e}")
        except anthropic.RateLimitError as e:
            print(f"  Rate limit error (attempt {attempt + 1}): {e}")
            import time
            time.sleep(60)
        except Exception as e:
            print(f"  API error (attempt {attempt + 1}): {e}")
            import time
            time.sleep(2 ** attempt)
    
    # Return original on failure
    return {
        "original_prompt": prompt,
        "refined_prompt": prompt,
        "reasoning": "Enhancement failed - returning original",
        "error": "Failed to enhance prompt"
    }


def process_prompts(
    client: anthropic.Anthropic,
    prompts: List[str],
    output_file: Optional[str] = None,
    verbose: bool = True
) -> List[Dict[str, Any]]:
    """
    Process multiple prompts and generate enhanced versions.
    
    Args:
        client: Configured Anthropic client
        prompts: List of original prompts
        output_file: Optional file to save results
        verbose: Whether to print progress
    
    Returns:
        List of results with enhanced prompts
    """
    results = []
    
    for i, prompt in enumerate(prompts):
        if verbose:
            print(f"\nProcessing prompt {i+1}/{len(prompts)}")
            print(f"  Original: {prompt}")
        
        result = enhance_prompt(client, prompt)
        result["id"] = i + 1
        results.append(result)
        
        if verbose and "error" not in result:
            print(f"  Refined: {result['refined_prompt']}")
    
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        if verbose:
            print(f"\nSaved results to {output_file}")
    
    return results


def save_refined_prompts_txt(results: List[Dict[str, Any]], output_path: str):
    """Save only the refined prompts to a text file, one per line."""
    with open(output_path, 'w') as f:
        for result in results:
            f.write(result.get("refined_prompt", result.get("original_prompt", "")) + "\n")
    print(f"Saved refined prompts to {output_path}")


def get_parser():
    parser = argparse.ArgumentParser(
        description="Enhance numeracy prompts using Claude Opus 4.5"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default="3d_spatial_val/sampled_prompts.txt",
        help="Path to input file with prompts (one per line)"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="3d_spatial_val/enhanced_prompts.json",
        help="Output JSON file with enhanced prompts and metadata"
    )
    parser.add_argument(
        "--output_txt",
        type=str,
        default="3d_spatial_val/enhanced_prompts.txt",
        help="Output text file with only refined prompts (one per line)"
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
        help="Limit number of prompts to process"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print progress and results"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run a quick test with sample prompts"
    )
    return parser


def main():
    args = get_parser().parse_args()
    
    # Setup Claude
    print("Setting up Claude Opus 4.5 model...")
    client = setup_claude(args.api_key)
    
    if args.test:
        # Quick test with sample prompts
        print("\n=== TEST MODE ===")
        test_prompts = [
            # "four ships, two tents and two fish",
            # "three books and four cakes",
            # "six airplanes",
            # "two dogs and three helicopters"
          "a computer in front of a microwave",
       "a lamp hidden by a chair",
      "a chicken hidden by a couch"
        ]
        
        for prompt in test_prompts:
            print(f"\n{'='*60}")
            print(f"Original: {prompt}")
            result = enhance_prompt(client, prompt)
            print(f"Refined: {result['refined_prompt']}")
            print(f"Reasoning: {result.get('reasoning', 'N/A')}")
        return
    
    # Load prompts
    print(f"\nLoading prompts from {args.input_file}...")
    prompts = read_prompts(args.input_file)
    
    if args.limit:
        prompts = prompts[:args.limit]
    
    print(f"Loaded {len(prompts)} prompts")
    
    # Process prompts
    results = process_prompts(
        client=client,
        prompts=prompts,
        output_file=args.output_file,
        verbose=args.verbose
    )
    
    # Save text file with just refined prompts
    if args.output_txt:
        save_refined_prompts_txt(results, args.output_txt)
    
    # Summary
    print(f"\n{'='*60}")
    print("=== SUMMARY ===")
    print(f"{'='*60}")
    print(f"Processed: {len(results)} prompts")
    
    success_count = sum(1 for r in results if "error" not in r)
    print(f"Successful: {success_count}/{len(results)}")
    
    if args.output_file:
        print(f"Full results saved to: {args.output_file}")
    if args.output_txt:
        print(f"Refined prompts saved to: {args.output_txt}")


if __name__ == "__main__":
    main()

