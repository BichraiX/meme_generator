#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script to prepare the full training dataset from:
1. Image descriptions in image_dataset/
2. Captions in captions.txt

This script will organize the data into the proper format for training.
"""

import os
import json
import random
import argparse
import re
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

# Humor styles for classification
HUMOR_STYLES = [
    "contrast",
    "absurdity",
    "wordplay",
    "observational",
    "relatable"
]

def load_descriptions(image_dataset_path):
    """Load all image descriptions from the image_dataset directory"""
    descriptions = []
    template_to_descriptions = defaultdict(list)
    
    # Check if this is a directory with files or a single file
    image_dataset_path = Path(image_dataset_path)
    
    if image_dataset_path.is_dir():
        print(f"Loading descriptions from directory: {image_dataset_path}")
        # Find all text/json files
        description_files = list(image_dataset_path.glob("*.txt")) + list(image_dataset_path.glob("*.json"))
        
        for file_path in tqdm(description_files, desc="Loading descriptions"):
            try:
                # Extract template name from filename (convert hyphens to spaces)
                template_name = file_path.stem.lower().replace('-', ' ').replace('_', ' ')
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    if file_path.suffix == '.json':
                        # Try to parse as JSON
                        data = json.load(f)
                        # Handle different possible JSON structures
                        if isinstance(data, dict):
                            if 'description' in data:
                                description = data['description']
                                descriptions.append(description)
                                template_to_descriptions[template_name].append(description)
                            elif 'meme_description' in data:
                                description = data['meme_description']
                                descriptions.append(description)
                                template_to_descriptions[template_name].append(description)
                        elif isinstance(data, list):
                            for item in data:
                                if isinstance(item, dict) and 'description' in item:
                                    description = item['description']
                                    descriptions.append(description)
                                    template_to_descriptions[template_name].append(description)
                    else:
                        # Treat as plain text file with one description
                        description = f.read().strip()
                        if description:
                            descriptions.append(description)
                            template_to_descriptions[template_name].append(description)
                            
                print(f"Loaded template '{template_name}' from {file_path.name}")
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
    else:
        # Try to read a single file
        print(f"Loading descriptions from file: {image_dataset_path}")
        try:
            with open(image_dataset_path, 'r', encoding='utf-8') as f:
                if image_dataset_path.suffix == '.json':
                    data = json.load(f)
                    if isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict) and ('description' in item or 'meme_description' in item):
                                desc = item.get('description', item.get('meme_description', ''))
                                if desc:
                                    descriptions.append(desc)
                                    # No template info in this case
                else:
                    for line in f:
                        line = line.strip()
                        if line:
                            descriptions.append(line)
                            # No template info in this case
        except Exception as e:
            print(f"Error reading {image_dataset_path}: {e}")
    
    print(f"Loaded {len(descriptions)} descriptions across {len(template_to_descriptions)} templates")
    return descriptions, template_to_descriptions

def load_captions(captions_file):
    """Load captions from the specified file"""
    captions = []
    template_to_captions = defaultdict(list)
    
    try:
        with open(captions_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(tqdm(f, desc="Loading captions")):
                line = line.strip()
                if not line:
                    continue
                
                # Parse the line: Template_Name Tab Random_Number Tab Caption_Text
                parts = line.split('\t', 2)
                if len(parts) >= 3:
                    template_name = parts[0].lower().strip()
                    # Random number - we can ignore
                    caption_text = parts[2].strip()
                    
                    captions.append((template_name, caption_text))
                    template_to_captions[template_name].append(caption_text)
                    
                    # Debug output for the first few lines
                    if line_num < 5:
                        print(f"Sample caption - Template: '{template_name}', Caption: '{caption_text}'")
                else:
                    # Handle malformed lines
                    print(f"Warning: Malformed line {line_num+1} in captions file: {line}")
    except Exception as e:
        print(f"Error reading captions file: {e}")
    
    print(f"Loaded {len(captions)} captions across {len(template_to_captions)} templates")
    # Print top 10 template names to help debugging
    print("Top 10 template names from captions:")
    for i, (template, caps) in enumerate(sorted(template_to_captions.items(), key=lambda x: len(x[1]), reverse=True)):
        if i >= 10:
            break
        print(f"  {template}: {len(caps)} captions")
    
    return captions, template_to_captions

def create_training_data(descriptions, template_to_descriptions, captions, template_to_captions, 
                         max_examples=100000, output_dir="meme_humor_model/data/full_dataset", 
                         examples_per_description=100):
    """
    Create training data by combining descriptions and captions.
    
    For each description, we'll:
    1. Identify its template and find matching captions
    2. Skip descriptions with no matching captions
    3. Randomly assign a humor style
    
    Args:
        descriptions: List of all scene descriptions
        template_to_descriptions: Mapping from template name to descriptions
        captions: List of (template, caption) pairs
        template_to_captions: Mapping from template name to captions
        max_examples: Maximum number of examples to generate
        output_dir: Directory to save the output files
        examples_per_description: Number of examples to generate per description
    """
    os.makedirs(output_dir, exist_ok=True)
    
    train_data = []
    val_data = []
    test_data = []
    
    # Ensure we have some descriptions
    if not descriptions:
        print("No descriptions found!")
        return
    
    # Normalize template names for better matching
    normalized_template_to_captions = {}
    for template, caps in template_to_captions.items():
        # Normalize: lowercase, replace hyphens/underscores with spaces
        norm_template = template.lower().replace('-', ' ').replace('_', ' ')
        normalized_template_to_captions[norm_template] = caps
    
    # Print some normalized template names for debugging
    print("Normalized template names (sample):")
    template_sample = list(normalized_template_to_captions.keys())[:5]
    for template in template_sample:
        print(f"  '{template}'")
    
    # Print some template names from descriptions for debugging
    print("Template names from descriptions (sample):")
    desc_template_sample = list(template_to_descriptions.keys())[:5]
    for template in desc_template_sample:
        print(f"  '{template}'")
    
    # Create template mapping for descriptions without clear template association
    description_to_template = {}
    for template, desc_list in template_to_descriptions.items():
        for desc in desc_list:
            description_to_template[desc] = template
    
    # Create pairs of (description, caption)
    total_examples_created = 0
    template_matches = 0
    similar_matches = 0
    skipped_descriptions = 0
    
    print(f"Creating up to {max_examples} training examples (max {examples_per_description} per description)...")
    
    # Track templates with no matches for reporting
    templates_with_no_matches = set()
    
    for i, description in enumerate(tqdm(descriptions, desc="Creating examples")):
        # Try to find the template for this description
        template = description_to_template.get(description, None)
        
        if not template:
            print(f"Warning: No template found for description: {description[:50]}...")
            skipped_descriptions += 1
            continue
        
        # Get matching captions for this template
        matching_captions = []
        if template in normalized_template_to_captions:
            matching_captions = normalized_template_to_captions[template]
            if matching_captions:
                # Debug for first few matches
                if i < 5:
                    print(f"Direct match found for template '{template}' with {len(matching_captions)} captions")
        
        # If no direct match, try to find a similar template name
        if not matching_captions:
            found_similar = False
            for norm_template, caps in normalized_template_to_captions.items():
                # Check for substring match or fuzzy match
                if (template in norm_template or norm_template in template or
                    # Remove spaces and check exact match
                    template.replace(' ', '') == norm_template.replace(' ', '')):
                    matching_captions = caps
                    found_similar = True
                    # Debug output
                    if i < 5:
                        print(f"Similar match: '{template}' ≈ '{norm_template}' with {len(matching_captions)} captions")
                    break
            
            if found_similar:
                similar_matches += 1
        
        # If still no match, skip this description
        if not matching_captions:
            templates_with_no_matches.add(template)
            if i < 5:
                print(f"No match found for template '{template}', skipping this description")
            skipped_descriptions += 1
            continue
        
        # Shuffle the captions
        if len(matching_captions) > examples_per_description:
            sampled_captions = random.sample(matching_captions, examples_per_description)
        else:
            sampled_captions = matching_captions
        
        # For each description, create up to examples_per_description examples with different captions
        for caption in sampled_captions:
            if total_examples_created >= max_examples:
                break
                
            # Randomly assign a humor style
            humor_style = random.choice(HUMOR_STYLES)
            
            # Create example
            example = {
                "caption": caption,
                "meme_description": description,
                "humor_style": humor_style,
                "template": template if template else "unknown"
            }
            
            # Split into train/val/test (80/10/10)
            rand_val = random.random()
            if rand_val < 0.8:
                train_data.append(example)
            elif rand_val < 0.9:
                val_data.append(example)
            else:
                test_data.append(example)
            
            total_examples_created += 1
            
            if found_similar:
                similar_matches += 1
            else:
                template_matches += 1
    
    # Report templates with no matches
    if templates_with_no_matches:
        print(f"\nWarning: {len(templates_with_no_matches)} templates had no matching captions and were skipped:")
        for template in sorted(list(templates_with_no_matches)[:10]):  # Show first 10
            print(f"  - '{template}'")
        if len(templates_with_no_matches) > 10:
            print(f"  ... and {len(templates_with_no_matches) - 10} more")
    
    # Save data
    print(f"Saving {len(train_data)} training examples, {len(val_data)} validation examples, and {len(test_data)} test examples")
    print(f"Template matches: {template_matches}, Similar matches: {similar_matches}")
    print(f"Skipped {skipped_descriptions} descriptions due to no matching captions")
    
    with open(os.path.join(output_dir, "train.jsonl"), 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item) + "\n")
            
    with open(os.path.join(output_dir, "val.jsonl"), 'w', encoding='utf-8') as f:
        for item in val_data:
            f.write(json.dumps(item) + "\n")
            
    with open(os.path.join(output_dir, "test.jsonl"), 'w', encoding='utf-8') as f:
        for item in test_data:
            f.write(json.dumps(item) + "\n")
    
    print(f"Data saved to {output_dir}")
    
    # Save a report of template matching
    report = {
        "total_examples": total_examples_created,
        "template_matches": template_matches,
        "similar_matches": similar_matches,
        "skipped_descriptions": skipped_descriptions,
        "templates_with_no_matches": list(templates_with_no_matches)
    }
    
    with open(os.path.join(output_dir, "template_matching_report.json"), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    
    return {
        "train": len(train_data),
        "val": len(val_data),
        "test": len(test_data)
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare full dataset for meme description training")
    
    parser.add_argument("--image_dataset", type=str, default="image_dataset",
                      help="Path to directory containing image descriptions")
    parser.add_argument("--captions_file", type=str, default="captions.txt",
                      help="Path to file containing captions")
    parser.add_argument("--output_dir", type=str, default="meme_humor_model/data/full_dataset",
                      help="Directory to save processed data")
    parser.add_argument("--max_examples", type=int, default=100000,
                      help="Maximum number of examples to generate")
    parser.add_argument("--examples_per_description", type=int, default=100,
                      help="Number of examples to generate per description")
    
    args = parser.parse_args()
    
    # Load data
    descriptions, template_to_descriptions = load_descriptions(args.image_dataset)
    captions, template_to_captions = load_captions(args.captions_file)
    
    # Create training data
    stats = create_training_data(
        descriptions,
        template_to_descriptions,
        captions,
        template_to_captions,
        max_examples=args.max_examples, 
        output_dir=args.output_dir,
        examples_per_description=args.examples_per_description
    )
    
    print("Dataset preparation complete!")
    print(f"Created {stats['train']} training examples, {stats['val']} validation examples, and {stats['test']} test examples") 
