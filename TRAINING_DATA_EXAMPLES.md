# 🎯 LLM Training Data Examples

This document shows exactly what data will be fed to the model during training.

## 📖 Original Raw Text

**Source**: `sample_text.txt` (1,227 characters)

```
"Once upon a time, in a distant kingdom, there lived a brave knight named Sir Galahad. 
He embarked on many adventures across the land, fighting dragons and saving villages from 
terrible monsters.

One day, while traveling through the enchanted forest, Sir Galahad discovered a mysterious 
castle hidden among the ancient trees. The castle was shrouded in magical mist, and strange 
lights danced in its windows.

As he approached the castle gates, he heard a beautiful voice singing a haunting melody..."
```

**Character Statistics:**
- Total characters: 1,227
- Unique characters: 35
- Most frequent: space (15.97%), 'e' (11.33%), 'a' (6.93%)

## 🔤 Tokenization Process

### BPE Tokenization Results:
- **Compression**: 1,227 characters → 519 tokens (2.36x compression)
- **Vocabulary**: Uses 155 unique tokens out of 8,000 possible
- **Token Examples**:
  - Token 16: ','
  - Token 77: 'i' 
  - Token 87: 's'
  - Token 203: '\n' (newline)
  - Token 263: ' a'
  - Token 268: ' the'
  - Token 280: 'on'
  - Token 351: 'On'

## 🎯 Training Data Structure

### Final Training Format:
- **Training sequences**: 163 sequences of 256 tokens each
- **Validation sequences**: 1 sequence of 256 tokens
- **Total memory**: 0.320 MB
- **Data type**: torch.int64 (64-bit integers)

### Sequence Creation Strategy:
- **Method**: Sliding window with stride=1
- **Overlap**: Each sequence shares 255 tokens with the next
- **Example**: Seq1[1:] = Seq2[:-1]

## 🤖 Model Input/Output Examples

### Training Example 1:
```
Input tokens:  [351, 282, 335, 84, 280, 263, 261, 77, 81, 73, 16, ...]
Target tokens: [282, 335, 84, 280, 263, 261, 77, 81, 73, 16, 337, ...]

Decoded input:  "Once upon a time, in a distant kingdom, there lived..."
Decoded target: "ce upon a time, in a distant kingdom, there lived a..."
```

### Token-by-Token Prediction:
```
Position 0: Input 351→'On' predicts 282→'ce'
Position 1: Input 282→'ce' predicts 335→' u'  
Position 2: Input 335→' u' predicts 84→'p'
Position 3: Input 84→'p' predicts 280→'on'
Position 4: Input 280→'on' predicts 263→' a'
Position 5: Input 263→' a' predicts 261→' t'
Position 6: Input 261→' t' predicts 77→'i'
Position 7: Input 77→'i' predicts 81→'m'
Position 8: Input 81→'m' predicts 73→'e'
Position 9: Input 73→'e' predicts 16→','
```

## 📊 Dataset Statistics

### Token Distribution:
- **Most frequent token**: 87→'s' (4.19% of all tokens)
- **Token diversity**: 29.9% (149 unique tokens used)
- **Vocabulary coverage**: Train 1.86%, Val 0.84%

### Quality Metrics:
- **Compression ratio**: 2.364
- **OOV tokens**: 0 (no out-of-vocabulary tokens)
- **Average token length**: 2.81 characters per token

## 🔄 Training Process

### How the Model Learns:
1. **Input**: Sequence of 256 tokens representing text
2. **Task**: For each position, predict the next token
3. **Target**: Same sequence shifted by 1 position
4. **Loss**: Cross-entropy between predictions and targets
5. **Optimization**: Backpropagation adjusts model weights

### Example Training Step:
```
Model receives: [351, 282, 335, 84, 280, ...]
Model predicts: [?, ?, ?, ?, ?, ...]  (probability distributions)
True targets:   [282, 335, 84, 280, 263, ...]
Loss computed:  CrossEntropy(predictions, targets)
```

### Sliding Window Training:
```
Sequence 1: "Once upon a time, in a distant kingdom..."
Sequence 2: "ce upon a time, in a distant kingdom, there..."  
Sequence 3: " upon a time, in a distant kingdom, there lived..."
```

## 💾 Memory Usage

- **Per sequence**: 2.01 KB
- **Training data**: 0.318 MB
- **Validation data**: 0.002 MB  
- **Total**: 0.320 MB

## 🎯 Key Insights

1. **Text Continuity**: Sliding window ensures model sees smooth text transitions
2. **Token Efficiency**: BPE reduces 1,227 chars to 519 tokens while preserving meaning
3. **Pattern Learning**: Model learns to predict common patterns like:
   - "On" → "ce" (completing "Once")
   - " a" → " t" (completing " a time")
   - "ing" (common suffix pattern)

4. **Sequence Length**: 256 tokens ≈ 700+ characters of context
5. **Training Efficiency**: Small dataset allows fast iteration and testing

This training data teaches the model to generate text character-by-character (via BPE tokens) while maintaining coherent narrative structure and language patterns.