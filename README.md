# Meme Generator

A comprehensive system for generating humorous memes using AI. This project uses a fine-tuned FLUX model to create high-quality images from meme descriptions, with special attention to different humor styles.

## Project Overview

This project implements a complete pipeline for meme generation:
1. Preprocessing meme data
2. Classifying meme humor styles
3. Generating negative examples for contrastive learning
4. Training a model to understand and generate meme descriptions
5. Generating images from descriptions using FLUX

## Important Note: CUDA Compatibility Fix

For inference to work properly, you need to modify the optimum library file at:
```
.venv/lib/python3.11/site-packages/optimum/quanto/tensor/weights/qbytes.py
```

Change line 129 from:
```python
and torch.cuda.get_device_capability(data.device)[0] >= 8
```

To:
```python
and torch.cuda.get_device_capability(data.device)[0] >= 20
```

This modification allows the code to run on GPUs with lower compute capabilities.

## Project Files

### Core Scripts

- **flux_inference.py**: Main script for running inference with the fine-tuned FLUX model.
- **normalize_images.py**: Utility script to normalize all images to 1024x1024 resolution while maintaining aspect ratio.

### Data Processing Pipeline

- **1_preprocess_data.py**: Preprocesses meme data by loading caption data and image descriptions, creating a unified dataset, and splitting it into train/val/test sets.
- **2_classify_humor.py**: Classifies humor styles in the meme dataset using an LLM.
- **3_generate_negatives.py**: Generates negative examples for contrastive learning.
- **4_train_model.py**: Trains the LLM with contrastive learning techniques.
- **5_generate_descriptions.py**: Enhanced script for generating FLUX-optimized meme descriptions.
- **prepare_full_dataset.py**: Comprehensive script for preparing the full dataset.


## Fine-tuning Details

This project uses [SimpleTuner](https://github.com/bghira/SimpleTuner) to fine-tune the FLUX model. SimpleTuner is a powerful tool that makes it easy to fine-tune diffusion models for specific tasks.

The fine-tuning process involved:
1. Preparing a dataset of meme captions and corresponding images
2. Classifying humor styles to better understand the type of content
3. Generating appropriate descriptions with the right visual style cues
4. Fine-tuning FLUX to generate images that match these descriptions

## Setup and Usage

1. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:
```bash
uv pip install -r requirements.txt
```

3. Apply the CUDA compatibility fix mentioned above.

4. Generate a meme image:
```bash
python flux_inference.py
```

## GPU Requirements

This project requires a CUDA-capable GPU. Make sure your environment has:
- CUDA 12.6 or compatible
- cuDNN library
- PyTorch with CUDA support

## Contributors

This project builds upon the work of multiple contributors:
- The FLUX model by Black Forest Labs
- The SimpleTuner project by [bghira](https://github.com/bghira)
- The dataset from the DeepHumor project by [ilya16] (https://github.com/ilya16/deephumor)
