#!/usr/bin/env python3
"""
Training Data Inspector - Generate examples of data that will be given to the model
"""

import pickle
import torch
import json
from pathlib import Path

def load_and_inspect_training_data():
    """Load and display examples of training data for both tokenization methods"""
    
    print("🔍 TRAINING DATA INSPECTION")
    print("=" * 60)
    
    # Load validation stats to understand the data
    try:
        with open("data/08_reporting/validation_stats.json", "r") as f:
            stats = json.load(f)
        
        print(f"\n📊 Dataset Statistics:")
        print(f"   • Tokenizer: {stats['tokenizer_type']}")
        print(f"   • Total tokens: {stats['total_tokens']:,}")
        print(f"   • Training tokens: {stats['train_tokens']:,}")
        print(f"   • Validation tokens: {stats['val_tokens']:,}")
        print(f"   • Vocab size: {stats['vocab_size']:,}")
        print(f"   • Compression ratio: {stats['compression_ratio']:.3f}")
        print(f"   • Token diversity: {stats['token_diversity']:.3f}")
        
    except FileNotFoundError:
        print("⚠️  No validation stats found")
    
    # Load training data
    try:
        with open("data/05_model_input/training_data.pkl", "rb") as f:
            training_data = pickle.load(f)
        
        print(f"\n🎯 Training Data Structure:")
        print(f"   • Training sequences shape: {training_data['train_sequences'].shape}")
        print(f"   • Validation sequences shape: {training_data['val_sequences'].shape}")
        print(f"   • Data type: {training_data['train_sequences'].dtype}")
        print(f"   • Block size: {training_data['block_size']}")
        print(f"   • Sequence strategy: {training_data['sequence_strategy']}")
        print(f"   • Total memory: {training_data['total_memory_mb']:.3f} MB")
        
        # Show examples of training sequences
        print(f"\n📝 TRAINING SEQUENCE EXAMPLES:")
        print("-" * 50)
        
        train_sequences = training_data['train_sequences']
        train_targets = training_data['train_targets']
        
        # Show first few sequences
        num_examples = min(5, len(train_sequences))
        
        for i in range(num_examples):
            input_seq = train_sequences[i]
            target_seq = train_targets[i]
            
            print(f"\nExample {i+1}:")
            print(f"  Sequence length: {len(input_seq)}")
            print(f"  Token range: {input_seq.min().item()} - {input_seq.max().item()}")
            print(f"  Input sequence (first 20):  {input_seq[:20].tolist()}")
            print(f"  Target sequence (first 20): {target_seq[:20].tolist()}")
            print(f"  Input sequence (last 20):   {input_seq[-20:].tolist()}")
            print(f"  Target sequence (last 20):  {target_seq[-20:].tolist()}")
            
            # Show unique tokens in this sequence
            unique_tokens = torch.unique(input_seq)
            print(f"  Unique tokens in sequence: {len(unique_tokens)} ({len(unique_tokens)/len(input_seq)*100:.1f}% diversity)")
            
            # Verify the target is shifted by 1
            is_shifted = torch.equal(input_seq[1:], target_seq[:-1])
            print(f"  Target correctly shifted: {is_shifted}")
        
        # Analyze token distribution across all training data
        print(f"\n📈 GLOBAL TOKEN ANALYSIS:")
        print("-" * 40)
        
        all_tokens = train_sequences.flatten()
        unique_tokens, counts = torch.unique(all_tokens, return_counts=True)
        
        print(f"  Total training tokens: {len(all_tokens):,}")
        print(f"  Unique tokens used: {len(unique_tokens):,}")
        print(f"  Most frequent token: {unique_tokens[counts.argmax()].item()} (appears {counts.max().item():,} times)")
        print(f"  Least frequent token: {unique_tokens[counts.argmin()].item()} (appears {counts.min().item()} times)")
        
        # Show token frequency distribution
        sorted_indices = torch.argsort(counts, descending=True)
        top_10_tokens = unique_tokens[sorted_indices[:10]]
        top_10_counts = counts[sorted_indices[:10]]
        
        print(f"\n  Top 10 most frequent tokens:")
        for token, count in zip(top_10_tokens, top_10_counts):
            percentage = (count.item() / len(all_tokens)) * 100
            print(f"    Token {token.item():3d}: {count.item():5,} times ({percentage:5.2f}%)")
        
        # Show what the model input/output looks like
        print(f"\n🤖 MODEL INPUT/OUTPUT FORMAT:")
        print("-" * 45)
        
        example_input = train_sequences[0]
        example_target = train_targets[0]
        
        print(f"  Input sequence:  {example_input[:10].tolist()}...")
        print(f"  Target sequence: {example_target[:10].tolist()}...")
        print(f"  \n  This means the model learns to predict:")
        for i in range(min(8, len(example_input))):
            input_token = example_input[i].item()
            target_token = example_target[i].item()
            print(f"    Position {i:2d}: Input {input_token:3d} → Target {target_token:3d}")
        
        print(f"\n  📚 Training Process:")
        print(f"    • Model receives input sequence of length {training_data['block_size']}")
        print(f"    • For each position, it predicts the next token")
        print(f"    • Loss is computed between predictions and target sequence")
        print(f"    • Target sequence is input sequence shifted by 1 position")
        
        # Memory usage
        print(f"\n💾 Memory Usage:")
        print(f"  Training sequences: {training_data['train_memory_mb']:.3f} MB")
        print(f"  Validation sequences: {training_data['val_memory_mb']:.3f} MB")
        print(f"  Total memory: {training_data['total_memory_mb']:.3f} MB")
        print(f"  Per sequence: {training_data['total_memory_mb'] / training_data['train_size'] * 1024:.2f} KB")
        
    except FileNotFoundError:
        print("⚠️  Training data file not found. Run the pipeline first!")
    except Exception as e:
        print(f"❌ Error loading training data: {e}")

def show_raw_text_samples():
    """Show what the original text looks like"""
    try:
        # Try to read the raw text file
        raw_files = ["sample_text.txt", "data/01_raw/tiny.txt", "data/01_raw/shakespeare.txt"]
        
        for file_path in raw_files:
            if Path(file_path).exists():
                print(f"\n📖 RAW TEXT SAMPLE FROM {file_path}:")
                print("-" * 50)
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Show first 500 characters
                sample = content[:500]
                print(f"First 500 characters:")
                print(f'"{sample}..."')
                
                # Show character-level stats
                print(f"\nText statistics:")
                print(f"  Total characters: {len(content):,}")
                print(f"  Unique characters: {len(set(content)):,}")
                print(f"  Lines: {content.count(chr(10)) + 1:,}")
                
                # Show character frequency
                char_freq = {}
                for char in content:
                    char_freq[char] = char_freq.get(char, 0) + 1
                
                sorted_chars = sorted(char_freq.items(), key=lambda x: x[1], reverse=True)
                print(f"\nTop 10 most frequent characters:")
                for char, count in sorted_chars[:10]:
                    char_repr = repr(char) if char.isprintable() else f"\\x{ord(char):02x}"
                    percentage = (count / len(content)) * 100
                    print(f"    {char_repr:>6}: {count:5,} times ({percentage:5.2f}%)")
                
                break
    
    except Exception as e:
        print(f"⚠️  Could not read raw text: {e}")

if __name__ == "__main__":
    print("🚀 Inspecting LLM Training Data")
    print("This shows examples of what will be fed to the model")
    
    show_raw_text_samples()
    load_and_inspect_training_data()
    
    print(f"\n✅ Inspection complete!")