# Data Preparation Pipeline

This is the first pipeline in the LLM training project that prepares raw text data for training Large Language Models from scratch.

## Overview

The data preparation pipeline handles the complete preprocessing workflow:

1. **Raw Text Ingestion** - Load text files or directories containing training data
2. **Tokenization** - Convert text to numeric tokens (byte-level or BPE)  
3. **Dataset Splitting** - Split data into train/validation sets
4. **Validation** - Verify data quality and compute statistics
5. **Training Data Preparation** - Format data for model training

## Pipeline Variants

### Byte-Level Tokenization (`data_prep_byte`)
- Uses simple byte-level tokenization (vocabulary size: 256)
- Fast and simple, good for initial experiments
- Each UTF-8 byte becomes a token (0-255)

### BPE Tokenization (`data_prep_bpe`)  
- Uses Byte Pair Encoding for more efficient tokenization
- Configurable vocabulary size (default: 8000)
- Requires `tokenizers` library: `pip install tokenizers`
- Better compression and performance for larger models

## Usage

### Command Line (Kedro CLI)

```bash
# Run byte-level tokenization pipeline
kedro run --pipeline data_prep_byte

# Run BPE tokenization pipeline  
kedro run --pipeline data_prep_bpe

# Run both pipelines
kedro run --pipeline data_preparation
```

### Python API

```python
from kedro.framework.session import KedroSession

# Create Kedro session
with KedroSession.create() as session:
    # Run byte tokenization
    session.run(pipeline_name="data_prep_byte")
    
    # Load results
    context = session.load_context()
    validation_stats = context.catalog.load("validation_stats")
    training_data = context.catalog.load("training_data")
```

### Test Script

```bash
# Run the test script to verify pipeline works
python test_data_pipeline.py
```

## Configuration

### Parameters (`conf/base/parameters.yml`)

```yaml
# Data preparation parameters
train_split: 0.9              # Train/validation split ratio
block_size: 256               # Sequence length for training
min_sequence_length: 128      # Minimum length for validation

# BPE tokenization parameters
bpe_vocab_size: 8000         # BPE vocabulary size
special_tokens:              # Special tokens to include
  - "<s>"                    # Start token
  - "</s>"                   # End token  
  - "<pad>"                  # Padding token
  - "<unk>"                  # Unknown token
  - "<mask>"                 # Mask token
```

### Data Catalog (`conf/base/catalog.yml`)

The pipeline uses these datasets:

- `raw_text_path` - Input text file path
- `raw_data` - Loaded text with metadata
- `tokenized_data` - Tokenized sequences
- `dataset_split` - Train/validation split
- `validation_stats` - Data quality metrics
- `training_data` - Final formatted training data

## Input Data Format

### Single Text File
```
data/01_raw/tiny.txt
```

### Multiple Text Files
```
data/01_raw/
├── book1.txt
├── book2.txt  
└── documents/
    ├── doc1.txt
    └── doc2.txt
```

The pipeline automatically discovers and processes all `.txt` files recursively.

## Output Data

### Validation Statistics
```json
{
  "total_tokens": 15420,
  "train_tokens": 13878,
  "val_tokens": 1542,
  "vocab_size": 256,
  "tokenizer_type": "byte_level",
  "compression_ratio": 1.23,
  "validation_passed": true,
  "train_vocab_coverage": 0.85,
  "val_vocab_coverage": 0.78
}
```

### Training Data Format
```python
{
  "train_sequences": torch.Tensor,  # Shape: (N, block_size+1)
  "val_sequences": torch.Tensor,    # Shape: (M, block_size+1) 
  "train_size": N,                  # Number of training sequences
  "val_size": M,                    # Number of validation sequences
  "block_size": 256                 # Sequence length
}
```

Each sequence contains `block_size+1` tokens, where:
- `sequence[:block_size]` = input tokens (X)
- `sequence[1:block_size+1]` = target tokens (Y)

## Pipeline Nodes

### 1. `ingest_raw_text`
- **Input**: `raw_text_path` (string)
- **Output**: `RawTextData` object
- **Function**: Load text files and compute metadata

### 2. `create_byte_tokenizer` / `create_bpe_tokenizer`
- **Input**: `RawTextData`, parameters
- **Output**: `TokenizedData`, tokenizer metadata (BPE only)
- **Function**: Convert text to token sequences

### 3. `split_dataset`
- **Input**: `TokenizedData`, `train_split` parameter
- **Output**: `DatasetSplit` object  
- **Function**: Split tokens into train/validation sets

### 4. `validate_dataset`
- **Input**: `DatasetSplit`, `TokenizedData`, parameters
- **Output**: Validation statistics dictionary
- **Function**: Compute data quality metrics and check for issues

### 5. `prepare_training_data`  
- **Input**: `DatasetSplit`, `block_size` parameter
- **Output**: Training data dictionary
- **Function**: Format sequences for model training

## Data Quality Checks

The pipeline validates:

- ✅ Sufficient training data (≥ 100 sequences)
- ✅ Sufficient validation data (≥ 10 sequences)  
- ✅ Reasonable vocabulary coverage (≥ 50%)
- ✅ Text encoding validity
- ✅ Token sequence integrity

## Integration with Training Phases

This pipeline prepares data for all downstream training phases:

1. **Basic GPT Training** (`basic-gpt-training`) - Uses byte tokenization
2. **Production Training** (`production-training`) - Uses BPE tokenization
3. **Supervised Fine-Tuning** (`supervised-fine-tuning`) - Uses formatted datasets
4. **RLHF Phases** (`reward-modeling`, `rlhf-ppo`, `rlhf-grpo`) - Uses preference data

## Troubleshooting

### Common Issues

**"No .txt files found"**
- Ensure your data directory contains `.txt` files
- Check file permissions and paths

**"Insufficient training data"**  
- Increase text data size or decrease `min_sequence_length`
- Check `block_size` parameter

**"BPE tokenization failed"**
- Install tokenizers: `pip install tokenizers`
- Ensure sufficient text data for BPE training

**"Low vocabulary coverage"**
- Normal for small datasets or specialized text
- Consider using a smaller vocabulary size

### Performance Tips

- Use BPE tokenization for larger datasets (>1MB)
- Adjust `block_size` based on available memory
- Use byte tokenization for quick experiments
- Pre-filter text data to remove unwanted content

## Next Steps

After running this pipeline, you can:

1. Train a basic GPT model using the prepared data
2. Set up production training with the BPE tokenizer
3. Fine-tune with instruction datasets
4. Implement RLHF training phases

The prepared data integrates seamlessly with all subsequent training pipelines in this project.