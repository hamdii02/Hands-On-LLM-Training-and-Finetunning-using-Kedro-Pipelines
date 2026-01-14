#!/usr/bin/env python3
"""
Enhanced Data Preparation Demo Script

This script demonstrates how to use the improved data preparation pipeline
with both local files and HuggingFace datasets.
"""

import os
import sys
from pathlib import Path

# Add the src directory to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

def demo_local_data():
    """Demo using local text files."""
    print("\n🗂️  DEMO: Local File Data Source")
    print("=" * 50)
    
    from llm_training_pipeline.pipelines.data_preparation.nodes import ingest_data_source
    
    # Configuration for local file
    config = {
        "source_type": "local",
        "path_or_name": "data/01_raw/tiny.txt",
        "max_samples": None
    }
    
    preprocessing_config = {
        "normalize_whitespace": True,
        "remove_excess_newlines": True,
        "fix_encoding_issues": True,
        "remove_control_chars": True,
        "min_line_length": 10,
    }
    
    try:
        print("📂 Loading local file...")
        raw_data = ingest_data_source(config, preprocessing_config)
        
        print(f"✅ Successfully loaded data:")
        print(f"   📄 Source: {raw_data.source}")
        print(f"   📊 Characters: {raw_data.num_characters:,}")
        print(f"   📏 Lines: {raw_data.num_lines:,}")
        print(f"   💾 Size: {raw_data.size_bytes:,} bytes")
        print(f"   📈 Total samples: {raw_data.total_samples}")
        
        # Show sample of content
        sample = raw_data.content[:200] + "..." if len(raw_data.content) > 200 else raw_data.content
        print(f"   📝 Sample: {repr(sample)}")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def demo_huggingface_data():
    """Demo using HuggingFace datasets."""
    print("\n🤗 DEMO: HuggingFace Dataset Source") 
    print("=" * 50)
    
    from llm_training_pipeline.pipelines.data_preparation.nodes import ingest_data_source
    
    # Configuration for HuggingFace dataset
    config = {
        "source_type": "huggingface",
        "path_or_name": "wikitext",
        "subset": "wikitext-2-raw-v1",
        "split": "train", 
        "text_column": "text",
        "max_samples": 100,  # Limit for demo
        "streaming": False
    }
    
    preprocessing_config = {
        "normalize_whitespace": True,
        "remove_excess_newlines": True,
        "min_line_length": 20,  # Longer minimum for wiki text
    }
    
    try:
        print("📡 Loading HuggingFace dataset...")
        print(f"   📦 Dataset: {config['path_or_name']}")
        print(f"   🎯 Subset: {config['subset']}")
        print(f"   📊 Split: {config['split']}")
        print(f"   🔢 Max samples: {config['max_samples']}")
        
        raw_data = ingest_data_source(config, preprocessing_config)
        
        print(f"\n✅ Successfully loaded data:")
        print(f"   📄 Source: {raw_data.source}")
        print(f"   📊 Characters: {raw_data.num_characters:,}")
        print(f"   📏 Lines: {raw_data.num_lines:,}")
        print(f"   💾 Size: {raw_data.size_bytes:,} bytes")
        print(f"   📈 Total samples: {raw_data.total_samples}")
        
        # Show sample of content
        sample = raw_data.content[:300] + "..." if len(raw_data.content) > 300 else raw_data.content
        print(f"   📝 Sample: {repr(sample)}")
        
    except ImportError:
        print("⚠️  HuggingFace datasets not available. Install with: uv add datasets")
    except Exception as e:
        print(f"❌ Error: {e}")


def show_configuration_examples():
    """Show different configuration examples."""
    print("\n⚙️  CONFIGURATION EXAMPLES")
    print("=" * 50)
    
    examples = [
        {
            "name": "Local single file",
            "config": {
                "source_type": "local",
                "path_or_name": "data/01_raw/text.txt"
            }
        },
        {
            "name": "Local directory",
            "config": {
                "source_type": "local", 
                "path_or_name": "data/01_raw/",
                "max_samples": 1000
            }
        },
        {
            "name": "Small HuggingFace dataset",
            "config": {
                "source_type": "huggingface",
                "path_or_name": "wikitext",
                "subset": "wikitext-2-raw-v1",
                "split": "train",
                "text_column": "text",
                "max_samples": 1000
            }
        },
        {
            "name": "Large streaming dataset",
            "config": {
                "source_type": "huggingface",
                "path_or_name": "openwebtext",
                "split": "train",
                "text_column": "text",
                "max_samples": 10000,
                "streaming": True,
                "cache_dir": "./hf_cache"
            }
        },
        {
            "name": "C4 dataset (Common Crawl)",
            "config": {
                "source_type": "huggingface",
                "path_or_name": "c4",
                "subset": "en",
                "split": "train", 
                "text_column": "text",
                "max_samples": 5000,
                "streaming": True
            }
        }
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"\n{i}. {example['name']}:")
        for key, value in example['config'].items():
            print(f"     {key}: {value}")


def main():
    """Main demo function."""
    print("🚀 Enhanced LLM Data Preparation Demo")
    print("=" * 60)
    print("This demo shows the improved data pipeline that supports:")
    print("• 📁 Local files and directories") 
    print("• 🤗 HuggingFace datasets")
    print("• 🔧 Flexible preprocessing")
    print("• 📊 Advanced validation")
    
    # Show configuration examples
    show_configuration_examples()
    
    # Demo local data loading
    demo_local_data()
    
    # Demo HuggingFace data loading (if available)  
    demo_huggingface_data()
    
    print(f"\n🎯 NEXT STEPS")
    print("=" * 50)
    print("1. Run pipelines:")
    print("   uv run kedro run --pipeline data_prep_enhanced  # Enhanced pipeline")
    print("   uv run kedro run --pipeline data_prep_byte      # Original pipeline")
    print("")
    print("2. Modify conf/base/parameters.yml to use different data sources")
    print("")
    print("3. For HuggingFace datasets, update data_source_config:")
    print("   - Uncomment HuggingFace examples")
    print("   - Comment out the local config")
    print("")
    print("4. Run training:")
    print("   uv run kedro run --pipeline basic_gpt")


if __name__ == "__main__":
    main()