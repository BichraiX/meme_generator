#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script for automatically classifying humor styles in the meme dataset.
This script:
1. Loads the processed dataset
2. Uses an LLM to classify humor styles
3. Saves the dataset with humor style labels
"""

import os
import argparse
import pandas as pd
import json
import sys
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.humor_classifier import HumorClassifier

def main(args):
    """Main function for humor style classification"""
    print(f"Starting humor style classification...")
    print(f"Using model: {args.model_name}")
    print(f"Input data: {args.input_file}")
    print(f"Output file: {args.output_file}")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    # Load dataset
    print(f"Loading dataset...")
    df = pd.read_json(args.input_file, lines=True)
    original_length = len(df)
    print(f"Dataset contains {original_length} examples")
    
    # Use a maximum number of samples if specified
    if args.max_samples and args.max_samples < original_length:
        df = df.sample(args.max_samples, random_state=args.seed)
        print(f"Using {len(df)} random samples for classification")
    
    # Initialize classifier
    print(f"Initializing humor classifier...")
    classifier = HumorClassifier(
        model_name=args.model_name,
        device=args.device,
        low_memory=args.low_memory
    )
    
    # Process data in batches to avoid memory issues
    result_df = pd.DataFrame()
    
    # Determine the batch size for processing
    processing_batch_size = args.processing_batch_size
    print(f"Processing data in batches of {processing_batch_size}")
    
    # Track the total number of examples processed
    total_processed = 0
    
    # Process the data in batches
    for i in range(0, len(df), processing_batch_size):
        batch_df = df.iloc[i:i+processing_batch_size].copy()
        batch_size = len(batch_df)
        total_processed += batch_size
        
        print(f"Processing batch {i//processing_batch_size + 1} of {(len(df) + processing_batch_size - 1) // processing_batch_size}, {total_processed}/{len(df)} examples")
        
        # Classify humor styles for this batch
        batch_result = classifier.batch_classify(
            data=batch_df,
            output_path=None,  # Don't save intermediate results
            batch_size=args.batch_size  # This is for classifier reporting, not our batch processing
        )
        
        # Append the results
        result_df = pd.concat([result_df, batch_result])
        
        # Save the current progress
        result_df.to_json(args.output_file, orient='records', lines=True)
        print(f"Saved intermediate results with {len(result_df)} examples")
    
    # Save the final results
    result_df.to_json(args.output_file, orient='records', lines=True)
    
    # Save humor style statistics
    humor_stats = result_df['humor_style'].value_counts().to_dict()
    
    stats_file = os.path.join(os.path.dirname(args.output_file), 'humor_style_stats.json')
    with open(stats_file, 'w') as f:
        json.dump({
            "total_samples": len(result_df),
            "humor_style_counts": humor_stats
        }, f, indent=2)
    
    print("Humor style classification complete!")
    print(f"Processed {len(result_df)} examples")
    print(f"Humor style distribution: {humor_stats}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify humor styles in meme dataset")
    
    parser.add_argument("--input_file", type=str, default="meme_humor_model/data/processed/train.jsonl", 
                        help="Path to the input dataset file")
    parser.add_argument("--output_file", type=str, default="meme_humor_model/data/processed/train_with_humor.jsonl",
                        help="Path to save dataset with humor styles")
    parser.add_argument("--model_name", type=str, default="mistralai/Mistral-7B-Instruct-v0.2",
                        help="Hugging Face model name for classification")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run inference on (cuda or cpu)")
    parser.add_argument("--batch_size", type=int, default=50,
                        help="Number of samples to process at once for reporting within the classifier")
    parser.add_argument("--processing_batch_size", type=int, default=500,
                        help="Number of samples to process in each batch to avoid memory issues")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of samples to process (for testing)")
    parser.add_argument("--low_memory", action="store_true",
                        help="Use optimizations for low memory environments")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    main(args) 
