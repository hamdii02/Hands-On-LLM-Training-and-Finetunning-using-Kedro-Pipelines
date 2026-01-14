#!/usr/bin/env python3
"""
Test script for the data preparation pipeline.
This script demonstrates how to run the data preparation pipeline
and validates that all components work correctly.
"""

import sys
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from kedro.framework.session import KedroSession
from kedro.framework.project import configure_project


def test_data_preparation_pipeline():
    """Test the data preparation pipeline end-to-end."""
    
    # Configure the Kedro project
    project_path = Path(__file__).parent.parent
    configure_project("llm_training_pipeline")
    
    print("🚀 Testing Data Preparation Pipeline")
    print("=" * 50)
    
    # Test byte-level tokenization pipeline
    print("\n📝 Testing Byte-Level Tokenization Pipeline...")
    
    with KedroSession.create(project_path=project_path) as session:
        try:
            # Run the byte tokenization pipeline
            context = session.load_context()
            catalog = context.catalog
            
            # Check if raw data exists
            raw_text_path = project_path / "data" / "01_raw" / "tiny.txt"
            if not raw_text_path.exists():
                print(f"❌ Raw text file not found: {raw_text_path}")
                return False
            
            print(f"✅ Found raw text file: {raw_text_path}")
            print(f"   Size: {raw_text_path.stat().st_size} bytes")
            
            # Run the pipeline
            print("\n🔄 Running byte tokenization pipeline...")
            session.run(pipeline_name="data_prep_byte")
            
            print("✅ Byte tokenization pipeline completed successfully!")
            
            # Check outputs
            if catalog.exists("validation_stats"):
                stats = catalog.load("validation_stats")
                print(f"\n📊 Validation Statistics:")
                for key, value in stats.items():
                    if key != "validation_issues":
                        print(f"   {key}: {value}")
                
                if stats.get("validation_passed", False):
                    print("✅ Dataset validation passed!")
                else:
                    print("❌ Dataset validation failed:")
                    for issue in stats.get("validation_issues", []):
                        print(f"   - {issue}")
            
            if catalog.exists("training_data"):
                training_data = catalog.load("training_data")
                print(f"\n🎯 Training Data Prepared:")
                print(f"   Train sequences: {training_data['train_size']:,}")
                print(f"   Val sequences: {training_data['val_size']:,}")
                print(f"   Block size: {training_data['block_size']}")
                
            return True
            
        except Exception as e:
            print(f"❌ Pipeline failed with error: {e}")
            import traceback
            traceback.print_exc()
            return False


def test_bpe_tokenization_pipeline():
    """Test BPE tokenization pipeline (if tokenizers library is available)."""
    
    print("\n📝 Testing BPE Tokenization Pipeline...")
    
    try:
        import tokenizers
        print("✅ Tokenizers library available")
    except ImportError:
        print("⚠️  Tokenizers library not available, skipping BPE test")
        print("   Install with: pip install tokenizers")
        return True
    
    project_path = Path(__file__).parent.parent
    
    with KedroSession.create(project_path=project_path) as session:
        try:
            print("🔄 Running BPE tokenization pipeline...")
            session.run(pipeline_name="data_prep_bpe")
            
            print("✅ BPE tokenization pipeline completed successfully!")
            
            context = session.load_context()
            catalog = context.catalog
            
            # Check BPE specific outputs
            if catalog.exists("validation_stats"):
                stats = catalog.load("validation_stats") 
                print(f"\n📊 BPE Validation Statistics:")
                print(f"   Vocab size: {stats.get('vocab_size', 'N/A')}")
                print(f"   Compression ratio: {stats.get('compression_ratio', 'N/A'):.2f}")
                print(f"   Train vocab coverage: {stats.get('train_vocab_coverage', 'N/A'):.2%}")
            
            return True
            
        except Exception as e:
            print(f"❌ BPE pipeline failed with error: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Run all pipeline tests."""
    
    print("🧪 LLM Training Pipeline - Data Preparation Tests")
    print("=" * 60)
    
    # Test byte-level pipeline 
    byte_success = test_data_preparation_pipeline()
    
    # Test BPE pipeline
    bpe_success = test_bpe_tokenization_pipeline()
    
    print("\n" + "=" * 60)
    print("📋 Test Summary:")
    print(f"   Byte tokenization: {'✅ PASSED' if byte_success else '❌ FAILED'}")
    print(f"   BPE tokenization: {'✅ PASSED' if bpe_success else '❌ FAILED'}")
    
    if byte_success and bpe_success:
        print("\n🎉 All tests passed! Data preparation pipeline is ready.")
        return 0
    else:
        print("\n💥 Some tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())