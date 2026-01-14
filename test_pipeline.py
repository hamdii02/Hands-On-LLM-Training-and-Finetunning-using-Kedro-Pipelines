#!/usr/bin/env python3
"""
Test script for the data preparation pipeline.
This script validates that the pipeline can process sample text data.
"""

import os
import sys
import tempfile
from pathlib import Path

# Add the src directory to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from llm_training_pipeline.pipelines.data_preparation.nodes import (
    ingest_raw_text,
    create_byte_tokenizer,
    split_dataset,
    validate_dataset,
    prepare_training_data
)

def test_pipeline():
    """Test the data preparation pipeline with sample data."""
    
    # Use the sample text file
    sample_file = Path(__file__).parent / "sample_text.txt"
    
    if not sample_file.exists():
        print(f"Error: Sample file {sample_file} not found!")
        return False
    
    print("🚀 Testing Data Preparation Pipeline")
    print("=" * 50)
    
    try:
        # Step 1: Ingest raw text
        print("📂 Step 1: Ingesting raw text data...")
        raw_data = ingest_raw_text(str(sample_file))
        print(f"   ✓ Loaded {raw_data.num_characters:,} characters from {raw_data.source}")
        
        # Step 2: Create byte-level tokenizer
        print("🔤 Step 2: Creating byte-level tokenization...")
        tokenized_data = create_byte_tokenizer(raw_data)
        print(f"   ✓ Tokenized into {len(tokenized_data.token_ids):,} tokens (vocab_size={tokenized_data.vocab_size})")
        
        # Step 3: Split dataset
        print("✂️  Step 3: Splitting dataset...")
        dataset_split = split_dataset(tokenized_data, train_split=0.9)
        print(f"   ✓ Train: {dataset_split.train_size:,} tokens, Val: {dataset_split.val_size:,} tokens")
        
        # Step 4: Validate dataset
        print("✅ Step 4: Validating dataset...")
        validation_stats = validate_dataset(dataset_split, tokenized_data, min_sequence_length=64)
        
        if validation_stats["validation_passed"]:
            print("   ✓ Dataset validation PASSED")
        else:
            print("   ⚠️  Dataset validation had issues:")
            for issue in validation_stats["validation_issues"]:
                print(f"      - {issue}")
        
        # Print key statistics
        print("\n📊 Dataset Statistics:")
        print(f"   • Total tokens: {validation_stats['total_tokens']:,}")
        print(f"   • Compression ratio: {validation_stats['compression_ratio']:.2f}")
        print(f"   • Train vocab coverage: {validation_stats['train_vocab_coverage']:.2%}")
        
        # Step 5: Prepare training data
        print("🎯 Step 5: Preparing training data...")
        training_data = prepare_training_data(dataset_split, block_size=128)
        print(f"   ✓ Created {training_data['train_size']:,} training sequences")
        print(f"   ✓ Created {training_data['val_size']:,} validation sequences")
        
        print("\n🎉 Pipeline test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Pipeline test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_pipeline()
    sys.exit(0 if success else 1)