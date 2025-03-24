#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script for preprocessing meme data.
This script:
1. Loads caption data and image descriptions
2. Creates a unified dataset
3. Splits it into train/val/test sets
"""

import os
import argparse
import pandas as pd
from tqdm import tqdm
import sys
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_utils import (
    load_caption_file,
    load_image_description,
    create_meme_dataset,
    split_dataset
)

def main(args):
    """Main function for data preprocessing"""
    print(f"Starting data preprocessing...")
    print(f"Loading captions from: {args.caption_file}")
    print(f"Loading image descriptions from: {args.image_dir}")
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create dataset
    dataset = create_meme_dataset(
        args.caption_file,
        args.image_dir,
        os.path.join(args.output_dir, 'full_dataset.jsonl'),
        max_samples=args.max_samples
    )
    
    print(f"Created dataset with {len(dataset)} samples")
    
    # Print some dataset statistics
    num_templates = dataset['template'].nunique()
    caption_lengths = dataset['caption'].str.len()
    desc_lengths = dataset['meme_description'].str.len()
    
    print(f"Number of unique templates: {num_templates}")
    print(f"Caption length (chars): min={caption_lengths.min()}, max={caption_lengths.max()}, avg={caption_lengths.mean():.1f}")
    print(f"Description length (chars): min={desc_lengths.min()}, max={desc_lengths.max()}, avg={desc_lengths.mean():.1f}")
    
    # Save template statistics
    template_stats = dataset.groupby('template').agg(count=('caption', 'count')).reset_index()
    template_stats = template_stats.sort_values('count', ascending=False)
    template_stats.to_csv(os.path.join(args.output_dir, 'template_stats.csv'), index=False)
    
    # Split dataset
    splits = split_dataset(
        os.path.join(args.output_dir, 'full_dataset.jsonl'),
        args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )
    
    print(f"Split dataset into:")
    print(f"  - Train: {len(splits['train'])} samples")
    print(f"  - Validation: {len(splits['val'])} samples")
    print(f"  - Test: {len(splits['test'])} samples")
    
    # Save split statistics
    split_stats = {
        "total_samples": len(dataset),
        "train_samples": len(splits['train']),
        "val_samples": len(splits['val']),
        "test_samples": len(splits['test']),
        "train_templates": len(splits['train']['template'].unique()),
        "val_templates": len(splits['val']['template'].unique()),
        "test_templates": len(splits['test']['template'].unique()),
    }
    
    with open(os.path.join(args.output_dir, 'split_stats.json'), 'w') as f:
        json.dump(split_stats, f, indent=2)
    
    print("Preprocessing complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess meme data")
    
    parser.add_argument("--caption_file", type=str, default="captions_train.txt", 
                        help="Path to the caption file")
    parser.add_argument("--image_dir", type=str, default="image_dataset",
                        help="Directory containing image description files")
    parser.add_argument("--output_dir", type=str, default="meme_humor_model/data/processed",
                        help="Directory to save processed data")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of samples to process (for testing)")
    parser.add_argument("--train_ratio", type=float, default=0.8,
                        help="Proportion of data for training")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="Proportion of data for validation")
    parser.add_argument("--test_ratio", type=float, default=0.1,
                        help="Proportion of data for testing")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    main(args) 
