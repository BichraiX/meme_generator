#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script for generating negative examples for contrastive learning.
This script:
1. Loads the dataset with humor styles
2. Uses an LLM to generate three types of negative examples:
   - Wrong template
   - Bad description (stripped of humor)
   - Over-explained joke
3. Saves the dataset with negative examples
"""

import os
import argparse
import pandas as pd
import json
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.negative_examples import NegativeExampleGenerator

def main(args):
    """Main function for generating negative examples"""
    print(f"Starting negative example generation...")
    print(f"Using model: {args.model_name}")
    print(f"Input data: {args.input_file}")
    print(f"Output file: {args.output_file}")
    print(f"Using batch size: {args.batch_size} for model inference")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    # Load dataset
    print(f"Loading dataset...")
    df = pd.read_json(args.input_file, lines=True)
    
    # Ensure humor styles are present
    if 'humor_style' not in df.columns:
        print("Warning: Humor styles not found in dataset. Make sure to run the humor classification script first.")
    
    # Limit to subset if specified
    if args.max_samples:
        df = df.sample(min(args.max_samples, len(df)), random_state=args.seed)
        print(f"Using {len(df)} random samples for negative example generation")
    
    # Initialize generator
    print(f"Initializing negative example generator...")
    generator = NegativeExampleGenerator(
        model_name=args.model_name,
        device=args.device,
        low_memory=args.low_memory
    )
    
    # Generate negative examples
    print(f"Generating negative examples with batch size {args.batch_size}...")
    result_df = generator.generate_all_negative_examples(
        data=df,
        output_path=args.output_file,
        batch_size=args.batch_size
    )
    
    # Save the final results
    result_df.to_json(args.output_file, orient='records', lines=True)
    
    # Save negative example statistics
    neg_type_counts = {}
    total_examples = 0
    for neg_examples in result_df['negative_examples']:
        total_examples += len(neg_examples)
        for example in neg_examples:
            neg_type = example['type']
            neg_type_counts[neg_type] = neg_type_counts.get(neg_type, 0) + 1
    
    stats_file = os.path.join(os.path.dirname(args.output_file), 'negative_examples_stats.json')
    with open(stats_file, 'w') as f:
        json.dump({
            "total_samples": len(result_df),
            "total_negative_examples": total_examples,
            "negative_examples_per_sample": total_examples / len(result_df),
            "negative_type_counts": neg_type_counts
        }, f, indent=2)
    
    print("Negative example generation complete!")
    print(f"Generated {total_examples} negative examples across {len(result_df)} samples")
    print(f"Negative example type distribution: {neg_type_counts}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate negative examples for contrastive learning")
    
    parser.add_argument("--input_file", type=str, default="meme_humor_model/data/processed/train_with_humor.jsonl", 
                        help="Path to the input dataset file with humor styles")
    parser.add_argument("--output_file", type=str, default="meme_humor_model/data/processed/train_with_negatives.jsonl",
                        help="Path to save dataset with negative examples")
    parser.add_argument("--model_name", type=str, default="mistralai/Mistral-7B-Instruct-v0.2",
                        help="Hugging Face model name for generation")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run inference on (cuda or cpu)")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Number of samples to process in parallel (affects GPU memory usage and speed)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of samples to process (for testing)")
    parser.add_argument("--low_memory", action="store_true",
                        help="Use 8-bit quantization for low memory environments (slower but uses less VRAM)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    main(args) 
