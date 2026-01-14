#!/usr/bin/env python3
"""
Decode BPE tokens back to text to show what the model actually sees
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import pickle
import torch
from pathlib import Path

# Try to load the tokenizer from the existing training modules
try:
    sys.path.append('src/production-training')
    from tokenizer_bpe import BPETokenizer
    TOKENIZER_AVAILABLE = True
except ImportError:
    try:
        # Try alternative path
        sys.path.append('src/production-training')  
        from tokenizer_bpe import BPETokenizer
        TOKENIZER_AVAILABLE = True
    except ImportError:
        TOKENIZER_AVAILABLE = False
        print("⚠️  BPE tokenizer not available for decoding")

def decode_training_examples():
    """Show what the training data looks like when decoded back to text"""
    
    if not TOKENIZER_AVAILABLE:
        print("Cannot decode tokens without tokenizer")
        return
    
    print("🔤 DECODED TRAINING EXAMPLES")
    print("=" * 60)
    
    try:
        # Load training data
        with open("data/05_model_input/training_data.pkl", "rb") as f:
            training_data = pickle.load(f)
        
        train_sequences = training_data['train_sequences']
        train_targets = training_data['train_targets']
        
        # Create tokenizer instance (we'll need to retrain it on the same data)
        print("🔄 Reconstructing tokenizer...")
        
        # Read the original text
        with open("sample_text.txt", 'r', encoding='utf-8') as f:
            original_text = f.read()
        
        # Create and train tokenizer (same as in pipeline)
        tokenizer = BPETokenizer(vocab_size=8000, special_tokens=["<s>", "</s>", "<pad>", "<unk>", "<mask>"])
        
        # Create temporary file for training
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(original_text)
            temp_file = f.name
        
        try:
            tokenizer.train(temp_file)
            print("✅ Tokenizer reconstructed")
            
            # Now decode some examples
            print(f"\n📖 DECODED TRAINING SEQUENCES:")
            print("-" * 50)
            
            num_examples = min(3, len(train_sequences))
            
            for i in range(num_examples):
                input_seq = train_sequences[i]
                target_seq = train_targets[i]
                
                # Decode sequences
                try:
                    input_text = tokenizer.decode(input_seq.tolist())
                    target_text = tokenizer.decode(target_seq.tolist())
                    
                    print(f"\n🎯 Example {i+1}:")
                    print(f"Token sequence length: {len(input_seq)}")
                    print(f"Input tokens:  {input_seq[:15].tolist()}...")
                    print(f"Target tokens: {target_seq[:15].tolist()}...")
                    
                    # Show first 200 characters of decoded text
                    print(f"\n📝 Decoded input text (first 200 chars):")
                    print(f'"{input_text[:200]}..."')
                    
                    print(f"\n📝 Decoded target text (first 200 chars):")
                    print(f'"{target_text[:200]}..."')
                    
                    # Show the shift relationship
                    print(f"\n🔄 Token-by-token comparison (first 10):")
                    for j in range(10):
                        input_token = input_seq[j].item()
                        target_token = target_seq[j].item()
                        
                        try:
                            input_char = tokenizer.decode([input_token])
                            target_char = tokenizer.decode([target_token])
                            print(f"  Position {j:2d}: {input_token:3d}→'{input_char}' predicts {target_token:3d}→'{target_char}'")
                        except:
                            print(f"  Position {j:2d}: {input_token:3d} predicts {target_token:3d}")
                    
                except Exception as e:
                    print(f"  ❌ Could not decode sequence {i+1}: {e}")
            
            # Show how the sliding window works
            print(f"\n🪟 SLIDING WINDOW VISUALIZATION:")
            print("-" * 45)
            
            if len(train_sequences) > 1:
                seq1 = train_sequences[0]
                seq2 = train_sequences[1]
                
                # Find overlap
                overlap_found = False
                for start in range(len(seq1)):
                    if torch.equal(seq1[start:], seq2[:len(seq1)-start]):
                        overlap_len = len(seq1) - start
                        print(f"Sequence 1 ends with {overlap_len} tokens that start Sequence 2")
                        print(f"Overlap tokens: {seq1[start:start+10].tolist()}...")
                        
                        # Decode the overlap
                        try:
                            overlap_text = tokenizer.decode(seq1[start:start+50].tolist())
                            print(f"Overlap text: '{overlap_text}...'")
                        except:
                            pass
                        overlap_found = True
                        break
                
                if not overlap_found:
                    print("No direct overlap found between consecutive sequences")
        
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.unlink(temp_file)
                
    except Exception as e:
        print(f"❌ Error: {e}")

def show_vocabulary_sample():
    """Show a sample of the BPE vocabulary"""
    print(f"\n📚 BPE VOCABULARY SAMPLE:")
    print("-" * 35)
    
    if not TOKENIZER_AVAILABLE:
        return
    
    try:
        # Recreate tokenizer
        with open("sample_text.txt", 'r', encoding='utf-8') as f:
            original_text = f.read()
        
        tokenizer = BPETokenizer(vocab_size=8000, special_tokens=["<s>", "</s>", "<pad>", "<unk>", "<mask>"])
        
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(original_text)
            temp_file = f.name
        
        try:
            tokenizer.train(temp_file)
            
            # Show some vocabulary entries
            print("Sample vocabulary entries (token_id → text):")
            
            # Show special tokens
            special_tokens = ["<s>", "</s>", "<pad>", "<unk>", "<mask>"]
            for token in special_tokens:
                try:
                    token_ids = tokenizer.encode(token)
                    if token_ids:
                        print(f"  {token_ids[0]:3d} → '{token}'")
                except:
                    pass
            
            # Show some regular tokens
            print("\nSample regular tokens:")
            for token_id in [16, 72, 77, 87, 203, 263, 268, 277, 280, 351]:
                try:
                    decoded = tokenizer.decode([token_id])
                    print(f"  {token_id:3d} → '{decoded}'")
                except Exception as e:
                    print(f"  {token_id:3d} → <decode error>")
        
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)
            
    except Exception as e:
        print(f"❌ Error showing vocabulary: {e}")

if __name__ == "__main__":
    print("🔍 BPE Token Decoder")
    print("This shows what the training data looks like as actual text")
    
    decode_training_examples()
    show_vocabulary_sample()
    
    print(f"\n✅ Decoding complete!")