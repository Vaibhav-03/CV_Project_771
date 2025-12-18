"""
Scene Graph Extraction from T2I-CompBench Dataset using Claude Opus

This script reads text-to-image prompts from the T2I-CompBench dataset
and extracts structured scene graphs using Anthropic's Claude claude-opus-4-5-20251101 model.
"""

import os
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import anthropic
from tqdm import tqdm

# System prompt for scene graph extraction
SYSTEM_PROMPT = """You are an expert scene graph extractor for evaluating compositionality in text-to-image generation.

Your task: Given a textual scene description, extract:
1. Objects with their attributes
2. Spatial and semantic relations between objects

Return ONLY valid JSON in this format:

{
  "objects": [
    {
      "id": 1,
      "name": "OBJECT_NAME",
      "attributes": {
        "color": [...],
        "size": [...],
        "shape": [...],
        "texture": [...],
        "material": [...],
        "state": [...],
        "other": [...],
        "uncategorized": [...]
      }
    }
  ],
  "relations": [
    {"subj": 1, "pred": "RELATION", "obj": 2}
  ]
}

OBJECT RULES:
- Use short, simple nouns for "name" (“cactus”, “steel drum”, “side table”).
- Keep multi-word nouns intact; do NOT split compound nouns.
- Exclude abstract concepts that cannot be visually represented (“hope”, “resilience”).
- Include metaphorical objects ONLY if they have plausible physical form.
- Extract ONLY attributes explicitly stated; do NOT hallucinate attributes.
- Omit attribute categories that are empty.
- Use “uncategorized” for attributes that do not fit any predefined category.

RELATION RULES:
Allowed predicates:
  Position: "on", "under", "above", "below", "on top of"
  Horizontal: "left of", "right of", "next to", "beside"
  Depth: "in front of", "behind", "around", "against"
  Containment: "in", "inside", "outside of", "within"
  Proximity: "near", "far from", "close to"
  Contact: "touching", "leaning on", "attached to"
  Action: "holding", "wearing", "carrying", "riding"
  Part-whole: "part of", "connected to"
  Comparison: "resembles", "like"

- Infer implicit but visually meaningful relations 
  ("stood out against" → "in front of", "towering over" → "above").
- Use unique incremental IDs starting at 1.
- Do NOT add relations not supported by the text.

Output JSON ONLY. No explanation.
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


def extract_scene_graph(client: anthropic.Anthropic, prompt: str, max_retries: int = 3) -> Dict[str, Any]:
    """
    Extract scene graph from a text prompt using Claude.
    
    Args:
        client: Configured Anthropic client.
        prompt: Text description to extract scene graph from.
        max_retries: Number of retries on failure.
    
    Returns:
        Scene graph as a dictionary with 'objects' and 'relations'.
    """
    user_message = f"Extract a scene graph from this description:\n\n\"{prompt}\""
    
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
            
            # Parse JSON response
            response_text = response.content[0].text.strip()
            
            # Clean up response if wrapped in markdown code blocks
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            response_text = response_text.strip()
            
            scene_graph = json.loads(response_text)
            
            # Validate structure
            if "objects" not in scene_graph:
                scene_graph["objects"] = []
            if "relations" not in scene_graph:
                scene_graph["relations"] = []
            
            return scene_graph
            
        except json.JSONDecodeError as e:
            print(f"  JSON parse error (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(1)
        except anthropic.RateLimitError as e:
            print(f"  Rate limit error (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(60)  # Wait longer for rate limits
        except Exception as e:
            print(f"  API error (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
    
    # Return empty scene graph on failure
    return {"objects": [], "relations": [], "error": "Failed to extract scene graph"}


def load_prompts(file_path: str) -> List[str]:
    """
    Load prompts from a dataset file.
    
    Args:
        file_path: Path to the dataset file.
    
    Returns:
        List of prompt strings.
    """
    prompts = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(line)
    return prompts


def process_dataset(
    client: anthropic.Anthropic,
    input_file: str,
    output_file: str,
    batch_size: int = 10,
    delay: float = 1.0
) -> Dict[str, Any]:
    """
    Process a dataset file and extract scene graphs for all prompts.
    
    Args:
        client: Configured Anthropic client.
        input_file: Path to input dataset file.
        output_file: Path to output JSON file.
        batch_size: Number of prompts to process before saving checkpoint.
        delay: Delay between API calls in seconds.
    
    Returns:
        Dictionary with processing statistics.
    """
    prompts = load_prompts(input_file)
    print(f"\nLoaded {len(prompts)} prompts from {input_file}")
    
    # Check for existing partial results
    results = []
    start_idx = 0
    
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                existing_data = json.load(f)
                if isinstance(existing_data, list):
                    results = existing_data
                    start_idx = len(results)
                    print(f"Resuming from prompt {start_idx + 1}")
        except (json.JSONDecodeError, IOError):
            pass
    
    # Process prompts
    success_count = 0
    error_count = 0
    
    for i in tqdm(range(start_idx, len(prompts)), desc="Extracting scene graphs"):
        prompt = prompts[i]
        
        scene_graph = extract_scene_graph(client, prompt)
        
        result = {
            "id": i + 1,
            "prompt": prompt,
            "scene_graph": scene_graph
        }
        results.append(result)
        
        if "error" in scene_graph:
            error_count += 1
        else:
            success_count += 1
        
        # Save checkpoint periodically
        if (i + 1) % batch_size == 0:
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
        
        # Rate limiting
        time.sleep(delay)
    
    # Final save
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    stats = {
        "total": len(prompts),
        "success": success_count,
        "errors": error_count,
        "input_file": input_file,
        "output_file": output_file
    }
    
    return stats


def process_all_datasets(
    client: anthropic.Anthropic,
    dataset_dir: str,
    output_dir: str,
    file_patterns: Optional[List[str]] = None,
    delay: float = 1.0
) -> List[Dict[str, Any]]:
    """
    Process all dataset files in a directory.
    
    Args:
        client: Configured Anthropic client.
        dataset_dir: Directory containing dataset files.
        output_dir: Directory for output JSON files.
        file_patterns: List of filename patterns to process (e.g., ['spatial', '3d_spatial']).
        delay: Delay between API calls.
    
    Returns:
        List of processing statistics for each file.
    """
    dataset_path = Path(dataset_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all .txt files
    txt_files = sorted(dataset_path.glob("*.txt"))
    
    # Filter by patterns if specified
    if file_patterns:
        filtered_files = []
        for pattern in file_patterns:
            for f in txt_files:
                if pattern in f.stem:
                    filtered_files.append(f)
        txt_files = list(set(filtered_files))
    
    print(f"\nFound {len(txt_files)} dataset files to process")
    
    all_stats = []
    
    for txt_file in txt_files:
        output_file = output_path / f"{txt_file.stem}_scene_graphs.json"
        print(f"\n{'='*60}")
        print(f"Processing: {txt_file.name}")
        print(f"Output: {output_file.name}")
        print(f"{'='*60}")
        
        stats = process_dataset(
            client=client,
            input_file=str(txt_file),
            output_file=str(output_file),
            delay=delay
        )
        all_stats.append(stats)
        
        print(f"\nCompleted: {stats['success']}/{stats['total']} successful")
    
    return all_stats


def main():
    parser = argparse.ArgumentParser(
        description="Extract scene graphs from T2I-CompBench dataset using Claude Opus"
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="T2I-CompBench_dataset",
        help="Directory containing dataset files (default: T2I-CompBench_dataset)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="scene_graphs_output",
        help="Directory for output JSON files (default: scene_graphs_output)"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Anthropic API key (or set ANTHROPIC_API_KEY env variable)"
    )
    parser.add_argument(
        "--files",
        type=str,
        nargs="+",
        default=["complex_train", "numeracy_train", "color_train"],
        help="Specific file patterns to process (default: complex_train, numeracy_train, color_train)"
    )
    parser.add_argument(
        "--single-file",
        type=str,
        default=None,
        help="Process a single dataset file"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay between API calls in seconds (default: 1.0)"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run a quick test with 5 prompts"
    )
    
    args = parser.parse_args()
    
    # Setup Claude
    print("Setting up Claude Opus model...")
    client = setup_claude(args.api_key)
    
    if args.test:
        # Quick test mode
        print("\n=== TEST MODE ===")
        test_prompts = [
            "a dog next to a cat",
            "a bird on top of a tree",
            "a car in front of a house",
            "Generate a scene with a crab and a macaw on top of a steel drum and a butterfly that's flying under the drum.",
            "The blue water bottle was on top of the red backpack."
        ]
        
        for prompt in test_prompts:
            print(f"\nPrompt: {prompt}")
            scene_graph = extract_scene_graph(client, prompt)
            print(f"Scene Graph: {json.dumps(scene_graph, indent=2)}")
        return
    
    if args.single_file:
        # Process single file
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        input_path = Path(args.single_file)
        output_file = output_dir / f"{input_path.stem}_scene_graphs.json"
        
        stats = process_dataset(
            client=client,
            input_file=args.single_file,
            output_file=str(output_file),
            delay=args.delay
        )
        
        print(f"\n=== SUMMARY ===")
        print(f"Total: {stats['total']}")
        print(f"Success: {stats['success']}")
        print(f"Errors: {stats['errors']}")
        print(f"Output: {stats['output_file']}")
    else:
        # Process selected files (default: complex_train, numeracy_train, color_train)
        print(f"Processing files matching: {args.files}")
        all_stats = process_all_datasets(
            client=client,
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            file_patterns=args.files,
            delay=args.delay
        )
        
        print(f"\n{'='*60}")
        print("=== FINAL SUMMARY ===")
        print(f"{'='*60}")
        
        total_prompts = sum(s['total'] for s in all_stats)
        total_success = sum(s['success'] for s in all_stats)
        total_errors = sum(s['errors'] for s in all_stats)
        
        print(f"Files processed: {len(all_stats)}")
        print(f"Total prompts: {total_prompts}")
        print(f"Total success: {total_success}")
        print(f"Total errors: {total_errors}")
        print(f"Success rate: {total_success/total_prompts*100:.1f}%")


if __name__ == "__main__":
    main()
