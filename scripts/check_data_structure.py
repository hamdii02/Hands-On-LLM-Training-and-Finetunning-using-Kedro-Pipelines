#!/usr/bin/env python3
"""
Quick check of the training data structure
"""

import pickle
import torch

def check_training_data_structure():
    """Check what's in the pickle file"""
    try:
        with open("data/05_model_input/training_data.pkl", "rb") as f:
            data = pickle.load(f)
        
        print("Training data structure:")
        print(f"Type: {type(data)}")
        
        if hasattr(data, '__dict__'):
            print("Attributes:")
            for attr in dir(data):
                if not attr.startswith('_'):
                    try:
                        value = getattr(data, attr)
                        if torch.is_tensor(value):
                            print(f"  {attr}: tensor shape {value.shape}, dtype {value.dtype}")
                        else:
                            print(f"  {attr}: {type(value)} = {value}")
                    except:
                        print(f"  {attr}: <could not access>")
        
        elif isinstance(data, dict):
            print("Dictionary keys:")
            for key, value in data.items():
                if torch.is_tensor(value):
                    print(f"  {key}: tensor shape {value.shape}, dtype {value.dtype}")
                else:
                    print(f"  {key}: {type(value)} = {value}")
        
        elif isinstance(data, (list, tuple)):
            print(f"List/tuple with {len(data)} elements:")
            for i, item in enumerate(data):
                if torch.is_tensor(item):
                    print(f"  [{i}]: tensor shape {item.shape}, dtype {item.dtype}")
                else:
                    print(f"  [{i}]: {type(item)}")
        
        return data
        
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    data = check_training_data_structure()