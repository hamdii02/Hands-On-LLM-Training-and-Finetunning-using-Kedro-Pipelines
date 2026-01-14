"""
Data ingestion and preprocessing nodes for LLM training pipeline.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List, Tuple, Union, Optional
import torch
import logging
import re
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass, field

# HuggingFace datasets support
try:
    from datasets import load_dataset, Dataset, DatasetDict
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False
    logger.warning("HuggingFace datasets not available. Install with: pip install datasets")


def combine_qa_columns(dataset, config):
    """Combine question and answer columns into training format."""
    strategy = getattr(config, 'text_combination_strategy', 'conversation')
    logger.info(f"Using text combination strategy: {strategy}")
    
    combined_texts = []
    
    for item in dataset:
        question = str(item.get('question', '')).strip()
        answer = str(item.get('answer', '')).strip()
        domain = str(item.get('domain', '')).strip()
        topic = str(item.get('topic', '')).strip()
        
        if strategy == "conversation":
            # Conversation format - best for chat models
            text = f"Human: {question}\n\nAssistant: {answer}"
        elif strategy == "qa_format":
            # Q&A format - good for knowledge models
            text = f"Question: {question}\nAnswer: {answer}"
        elif strategy == "domain_context":
            # Include domain context - best for domain-specific models
            context_parts = []
            if domain:
                context_parts.append(f"Domain: {domain}")
            if topic:
                context_parts.append(f"Topic: {topic}")
            context = "\n".join(context_parts)
            if context:
                text = f"{context}\nQ: {question}\nA: {answer}"
            else:
                text = f"Q: {question}\nA: {answer}"
        elif strategy == "concatenate":
            # Simple concatenation
            text = f"{question} {answer}"
        else:
            # Default fallback
            text = f"Human: {question}\n\nAssistant: {answer}"
        
        if text.strip() and question and answer:
            combined_texts.append(text)
    
    logger.info(f"Combined {len(combined_texts)} Q&A pairs using {strategy} strategy")
    return combined_texts

# Import existing components
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../../basic-gpt-training'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../../../production-training'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../../../supervised-fine-tuning'))

try:
    from tokenizer_bpe import BPETokenizer
except ImportError:
    BPETokenizer = None

logger = logging.getLogger(__name__)


def preprocess_text(text: str, config: Dict[str, Any] = None) -> Tuple[str, List[str]]:
    """
    Apply text preprocessing steps to improve data quality.
    
    Args:
        text: Raw text content
        config: Preprocessing configuration
        
    Returns:
        Tuple of (processed_text, applied_operations)
    """
    if config is None:
        config = {
            "normalize_whitespace": True,
            "remove_excess_newlines": True,
            "fix_encoding_issues": True,
            "remove_control_chars": True,
            "min_line_length": 10,
            "filter_language": None,  # e.g., "en" for English
            "remove_duplicates": True
        }
    
    processed = text
    operations = []
    
    # Fix common encoding issues
    if config.get("fix_encoding_issues", True):
        processed = processed.encode('utf-8', errors='ignore').decode('utf-8')
        operations.append("fix_encoding")
    
    # Remove control characters (except newlines and tabs)
    if config.get("remove_control_chars", True):
        processed = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]', '', processed)
        operations.append("remove_control_chars")
    
    # Normalize whitespace
    if config.get("normalize_whitespace", True):
        processed = re.sub(r'[ \t]+', ' ', processed)
        operations.append("normalize_whitespace")
    
    # Remove excessive newlines (more than 2 consecutive)
    if config.get("remove_excess_newlines", True):
        processed = re.sub(r'\n{3,}', '\n\n', processed)
        operations.append("remove_excess_newlines")
    
    # Filter short lines
    min_line_length = config.get("min_line_length", 10)
    if min_line_length > 0:
        lines = processed.split('\n')
        filtered_lines = [line for line in lines if len(line.strip()) >= min_line_length or line.strip() == '']
        processed = '\n'.join(filtered_lines)
        operations.append("filter_short_lines")
    
    # Remove duplicate lines (optional)
    if config.get("remove_duplicates", False):
        lines = processed.split('\n')
        seen = set()
        unique_lines = []
        for line in lines:
            if line.strip() not in seen or line.strip() == '':
                unique_lines.append(line)
                seen.add(line.strip())
        processed = '\n'.join(unique_lines)
        operations.append("remove_duplicates")
    
    return processed, operations


def analyze_text_quality(text: str) -> Dict[str, Any]:
    """
    Analyze text quality metrics.
    
    Args:
        text: Text content to analyze
        
    Returns:
        Dictionary with quality metrics
    """
    lines = text.split('\n')
    words = text.split()
    
    # Basic statistics
    metrics = {
        "num_lines": len(lines),
        "num_words": len(words),
        "num_chars": len(text),
        "avg_line_length": sum(len(line) for line in lines) / max(len(lines), 1),
        "avg_word_length": sum(len(word) for word in words) / max(len(words), 1),
        "empty_lines_ratio": sum(1 for line in lines if not line.strip()) / max(len(lines), 1)
    }
    
    # Character distribution analysis
    char_counts = Counter(text)
    total_chars = len(text)
    
    metrics.update({
        "whitespace_ratio": (char_counts.get(' ', 0) + char_counts.get('\t', 0)) / max(total_chars, 1),
        "newline_ratio": char_counts.get('\n', 0) / max(total_chars, 1),
        "digit_ratio": sum(char_counts.get(str(i), 0) for i in range(10)) / max(total_chars, 1),
        "punctuation_ratio": sum(char_counts.get(c, 0) for c in '.,!?;:') / max(total_chars, 1),
        "uppercase_ratio": sum(1 for c in text if c.isupper()) / max(total_chars, 1)
    })
    
    # Language detection (simple heuristic)
    english_chars = sum(1 for c in text.lower() if 'a' <= c <= 'z')
    metrics["english_char_ratio"] = english_chars / max(total_chars, 1)
    
    # Repetition analysis
    line_lengths = [len(line) for line in lines if line.strip()]
    if line_lengths:
        metrics["line_length_variance"] = sum((x - metrics["avg_line_length"])**2 for x in line_lengths) / len(line_lengths)
    else:
        metrics["line_length_variance"] = 0
    
    return metrics

@dataclass
class DataSourceConfig:
    """Configuration for data source."""
    source_type: str  # 'local', 'huggingface', 'url'
    path_or_name: str  # file path, HF dataset name, or URL
    subset: Optional[str] = None  # For HF datasets
    split: Optional[str] = None  # For HF datasets (train, test, validation)
    text_column: str = "text"  # Column name containing text in HF datasets
    streaming: bool = False  # For large HF datasets
    trust_remote_code: bool = False  # For HF datasets
    max_samples: Optional[int] = None  # Limit number of samples
    cache_dir: Optional[str] = None  # Cache directory for HF datasets
    # Q&A combination parameters
    text_combination_strategy: str = "conversation"  # Strategy for combining Q&A columns
    qa_separator: str = "\n\n"  # Separator between Q&A pairs

@dataclass
class RawTextData:
    """Container for raw text data with metadata."""
    content: str
    source: str
    size_bytes: int
    num_characters: int
    num_lines: int = 0
    content_hash: str = ""
    quality_metrics: Dict[str, Any] = field(default_factory=dict)
    preprocessing_applied: List[str] = field(default_factory=list)
    source_config: Optional[DataSourceConfig] = None
    total_samples: int = 0  # For datasets with multiple samples
    
@dataclass
class TokenizedData:
    """Container for tokenized data with enhanced vocabulary information."""
    token_ids: List[int]
    vocab_size: int
    tokenizer_type: str
    original_text_size: int
    token_frequencies: Dict[int, int] = field(default_factory=dict)
    oov_count: int = 0
    avg_token_length: float = 0.0
    compression_ratio: float = 0.0
    vocabulary: Dict[int, str] = field(default_factory=dict)  # token_id -> decoded_text
    vocab_coverage: float = 0.0  # percentage of vocab actually used
    subword_stats: Dict[str, int] = field(default_factory=dict)  # subword pattern analysis
    special_token_ids: List[int] = field(default_factory=list)  # IDs of special tokens

@dataclass
class DatasetSplit:
    """Container for train/validation split."""
    train_tokens: torch.Tensor
    val_tokens: torch.Tensor
    train_size: int
    val_size: int
    split_ratio: float


def load_huggingface_dataset(config: DataSourceConfig) -> Tuple[str, int, int]:
    """
    Load dataset from HuggingFace Hub.
    
    Args:
        config: Data source configuration
        
    Returns:
        Tuple of (combined_text, size_bytes, total_samples)
    """
    if not HF_DATASETS_AVAILABLE:
        raise ImportError("HuggingFace datasets not available. Install with: pip install datasets")
    
    logger.info(f"Loading HuggingFace dataset: {config.path_or_name}")
    
    try:
        # Load dataset with configuration
        load_kwargs = {
            "path": config.path_or_name,
            "trust_remote_code": config.trust_remote_code,
        }
        
        if config.subset:
            load_kwargs["name"] = config.subset
        if config.split:
            load_kwargs["split"] = config.split
        if config.cache_dir:
            load_kwargs["cache_dir"] = config.cache_dir
        if config.streaming:
            load_kwargs["streaming"] = True
            
        dataset = load_dataset(**load_kwargs)
        
        # Handle different dataset types
        if isinstance(dataset, DatasetDict):
            # Choose split priority: train > all > first available
            if "train" in dataset:
                dataset = dataset["train"]
            elif "all" in dataset:
                dataset = dataset["all"]
            else:
                split_name = list(dataset.keys())[0]
                logger.info(f"Using split '{split_name}' from available: {list(dataset.keys())}")
                dataset = dataset[split_name]
        
        # Check if it's an iterable dataset (streaming)
        from datasets import IterableDataset
        is_iterable = isinstance(dataset, IterableDataset)
        
        if is_iterable:
            logger.info("Using streaming/iterable dataset")
            # For iterable datasets, we can't check length or select ranges
            if config.max_samples:
                logger.info(f"Will limit to {config.max_samples} samples during processing")
        else:
            # Regular dataset - can use len() and select()
            dataset_size = len(dataset)
            logger.info(f"Dataset size: {dataset_size}")
            
            if config.max_samples and dataset_size > config.max_samples:
                logger.info(f"Limiting to {config.max_samples} samples from {dataset_size}")
                dataset = dataset.select(range(config.max_samples))
                dataset_size = config.max_samples
        
        # Get column names - handle both regular and iterable datasets
        try:
            available_cols = dataset.column_names if hasattr(dataset, 'column_names') else list(next(iter(dataset)).keys())
        except (StopIteration, AttributeError):
            # If we can't get column names, assume the configured text_column exists
            available_cols = [config.text_column]
        
        logger.info(f"Available columns: {available_cols}")
        
        # Check for Q&A dataset and combine columns if available
        if 'question' in available_cols and 'answer' in available_cols:
            logger.info("Detected Q&A dataset - combining question and answer columns")
            
            # Convert streaming dataset to list if needed for Q&A processing
            if is_iterable:
                logger.info("Converting streaming dataset to list for Q&A processing...")
                dataset_items = []
                for i, item in enumerate(dataset):
                    if config.max_samples and i >= config.max_samples:
                        logger.info(f"Reached sample limit of {config.max_samples}")
                        break
                    dataset_items.append(item)
                    if (i + 1) % 100 == 0:
                        logger.info(f"Processed {i + 1} samples from streaming dataset")
            else:
                # Limit samples if specified for regular datasets
                if config.max_samples and len(dataset) > config.max_samples:
                    logger.info(f"Limiting to {config.max_samples} samples from {len(dataset)}")
                    dataset_items = [dataset[i] for i in range(config.max_samples)]
                else:
                    dataset_items = list(dataset)
            
            # Combine Q&A columns
            text_samples = combine_qa_columns(dataset_items, config)
            qa_separator = getattr(config, 'qa_separator', '\n\n')
            combined_text = qa_separator.join(text_samples)
            total_samples = len(text_samples)
            
        else:
            # Fallback to single text column processing
            if config.text_column not in available_cols:
                # Try common text column names
                text_cols = ["text", "content", "article", "body", "document", "sentence", "question", "answer"]
                for col in text_cols:
                    if col in available_cols:
                        logger.info(f"Using column '{col}' as text column (available: {available_cols})")
                        config.text_column = col
                        break
                else:
                    raise ValueError(f"Text column '{config.text_column}' not found. Available: {available_cols}")
            
            # Extract text from single column
            text_samples = []
            
            if is_iterable:
                logger.info("Processing streaming dataset...")
                for i, sample in enumerate(dataset):
                    # Check if we've reached the sample limit
                    if config.max_samples and i >= config.max_samples:
                        logger.info(f"Reached sample limit of {config.max_samples}")
                        break
                    
                    text = sample.get(config.text_column, "")
                    if text and isinstance(text, str) and text.strip():
                        text_samples.append(text.strip())
                    
                    # Progress logging for streaming
                    if (i + 1) % 100 == 0:
                        logger.info(f"Processed {i + 1} samples from streaming dataset")
                
                total_samples = len(text_samples)  # We don't know total size for streaming
            else:
                total_samples = len(dataset)
                logger.info(f"Processing {total_samples} samples...")
                
                for i, sample in enumerate(dataset):
                    text = sample.get(config.text_column, "")
                    if text and isinstance(text, str) and text.strip():
                        text_samples.append(text.strip())
                    
                    if (i + 1) % 1000 == 0:
                        logger.info(f"Processed {i + 1}/{total_samples} samples")
            
            combined_text = "\n\n".join(text_samples)
        
        size_bytes = len(combined_text.encode('utf-8'))
        
        logger.info(f"Loaded {len(text_samples)} valid text samples ({size_bytes:,} bytes)")
        return combined_text, size_bytes, total_samples
        
    except Exception as e:
        logger.error(f"Failed to load HuggingFace dataset '{config.path_or_name}': {e}")
        raise


def load_local_data(config: DataSourceConfig) -> Tuple[str, int, int]:
    """
    Load data from local files.
    
    Args:
        config: Data source configuration
        
    Returns:
        Tuple of (combined_text, size_bytes, total_samples)
    """
    path = Path(config.path_or_name)
    
    if path.is_file():
        # Single file
        raw_content = path.read_text(encoding='utf-8', errors='ignore')
        size_bytes = path.stat().st_size
        return raw_content, size_bytes, 1
    elif path.is_dir():
        # Directory of text files
        content_parts = []
        total_bytes = 0
        supported_extensions = ['.txt', '.md', '.rst', '.text']
        
        all_files = []
        for ext in supported_extensions:
            all_files.extend(path.glob(f"**/*{ext}"))
        
        if not all_files:
            raise ValueError(f"No text files found in directory: {config.path_or_name}")
        
        logger.info(f"Found {len(all_files)} text files")
        
        for text_file in all_files:
            try:
                file_content = text_file.read_text(encoding='utf-8', errors='ignore')
                if file_content.strip():  # Skip empty files
                    content_parts.append(file_content)
                    total_bytes += text_file.stat().st_size
            except Exception as e:
                logger.warning(f"Failed to read {text_file}: {e}")
                continue
        
        # Limit samples if specified
        if config.max_samples and len(content_parts) > config.max_samples:
            content_parts = content_parts[:config.max_samples]
            logger.info(f"Limited to {config.max_samples} files")
            
        raw_content = "\n\n".join(content_parts)
        return raw_content, total_bytes, len(content_parts)
    else:
        raise FileNotFoundError(f"Path does not exist: {config.path_or_name}")


def ingest_data_source(data_config: Union[str, Dict[str, Any]], preprocessing_config: Dict[str, Any] = None) -> RawTextData:
    """
    Load data from various sources (local files, HuggingFace datasets, etc.).
    
    Args:
        data_config: Either a string path or dictionary with data source configuration
        preprocessing_config: Configuration for text preprocessing
        
    Returns:
        RawTextData object containing the loaded text and metadata
    """
    # Parse configuration
    if isinstance(data_config, str):
        # Simple path string - assume local file
        config = DataSourceConfig(
            source_type="local",
            path_or_name=data_config
        )
    else:
        # Dictionary configuration
        config = DataSourceConfig(**data_config)
    
    logger.info(f"Ingesting data from {config.source_type} source: {config.path_or_name}")
    
    # Load data based on source type
    if config.source_type == "local":
        raw_content, size_bytes, total_samples = load_local_data(config)
        source = f"local:{config.path_or_name}"
    elif config.source_type == "huggingface":
        raw_content, size_bytes, total_samples = load_huggingface_dataset(config)
        source_desc = config.path_or_name
        if config.subset:
            source_desc += f"/{config.subset}"
        if config.split:
            source_desc += f":{config.split}"
        source = f"huggingface:{source_desc}"
    else:
        raise ValueError(f"Unsupported source type: {config.source_type}")
    
    # Apply preprocessing if configured
    if preprocessing_config is not None:
        logger.info("Applying text preprocessing...")
        content, operations = preprocess_text(raw_content, preprocessing_config)
        logger.info(f"Applied preprocessing operations: {operations}")
    else:
        content = raw_content
        operations = []
    
    # Analyze text quality
    quality_metrics = analyze_text_quality(content)
    logger.info(f"Text quality analysis: avg_line_length={quality_metrics['avg_line_length']:.1f}, "
                f"english_ratio={quality_metrics['english_char_ratio']:.2f}")
    
    # Generate content hash for deduplication
    content_hash = hashlib.md5(content.encode('utf-8')).hexdigest()
    
    num_characters = len(content)
    num_lines = len(content.split('\n'))
    
    logger.info(f"Processed {num_characters:,} characters ({size_bytes:,} bytes) in {num_lines:,} lines from {source}")
    
    return RawTextData(
        content=content,
        source=source,
        size_bytes=size_bytes,
        num_characters=num_characters,
        num_lines=num_lines,
        content_hash=content_hash,
        quality_metrics=quality_metrics,
        preprocessing_applied=operations,
        source_config=config,
        total_samples=total_samples
    )


# Backwards compatibility wrapper
def ingest_raw_text(raw_data_path: str, preprocessing_config: Dict[str, Any] = None) -> RawTextData:
    """
    Load raw text data from file or directory with preprocessing.
    
    Args:
        raw_data_path: Path to text file or directory containing .txt files
        preprocessing_config: Configuration for text preprocessing
        
    Returns:
        RawTextData object containing the loaded text and metadata
    """
    return ingest_data_source(raw_data_path, preprocessing_config)


def create_byte_tokenizer(raw_data: RawTextData) -> TokenizedData:
    """
    Create byte-level tokenization (vocabulary size 256) with enhanced analysis.
    
    Args:
        raw_data: RawTextData object
        
    Returns:
        TokenizedData with byte-level tokenization and statistics
    """
    logger.info("Creating byte-level tokenization")
    
    # Convert text to bytes, then to token IDs (0-255)
    text_bytes = raw_data.content.encode('utf-8')
    token_ids = list(text_bytes)
    
    # Analyze token frequencies
    token_frequencies = dict(Counter(token_ids))
    
    # Calculate statistics
    compression_ratio = raw_data.num_characters / len(token_ids)
    avg_token_length = 1.0  # Each byte represents one character on average
    
    # Create comprehensive vocabulary mapping for byte-level tokenizer (0-255)
    vocabulary = {}
    subword_patterns = {"printable": 0, "whitespace": 0, "control": 0, "extended": 0}
    
    for i in range(256):
        if 32 <= i <= 126:  # Printable ASCII
            vocabulary[i] = chr(i)
            subword_patterns["printable"] += token_frequencies.get(i, 0)
        elif i in [9, 10, 13, 32]:  # Common whitespace
            vocabulary[i] = repr(chr(i))[1:-1]  # \\t, \\n, \\r, space
            subword_patterns["whitespace"] += token_frequencies.get(i, 0)
        elif i < 32:  # Control characters
            vocabulary[i] = f"\\x{i:02x}"
            subword_patterns["control"] += token_frequencies.get(i, 0)
        else:  # Extended ASCII
            vocabulary[i] = f"\\x{i:02x}"
            subword_patterns["extended"] += token_frequencies.get(i, 0)
    
    vocab_coverage = len(token_frequencies) / 256 * 100
    
    # Log enhanced tokenization statistics
    logger.info(f"Tokenized {raw_data.num_characters:,} characters into {len(token_ids):,} byte tokens")
    logger.info(f"Compression ratio: {compression_ratio:.3f}, Unique tokens: {len(token_frequencies)}/256 ({vocab_coverage:.1f}% coverage)")
    logger.info(f"Character distribution: printable={subword_patterns['printable']}, whitespace={subword_patterns['whitespace']}, control={subword_patterns['control']}, extended={subword_patterns['extended']}")
    
    return TokenizedData(
        token_ids=token_ids,
        vocab_size=256,
        tokenizer_type="byte_level",
        original_text_size=raw_data.num_characters,
        token_frequencies=token_frequencies,
        oov_count=0,  # No OOV in byte tokenization
        avg_token_length=avg_token_length,
        compression_ratio=compression_ratio,
        vocabulary=vocabulary,
        vocab_coverage=vocab_coverage,
        subword_stats=subword_patterns,
        special_token_ids=[]  # No special tokens in byte-level
    )


def create_bpe_tokenizer(raw_data: RawTextData, vocab_size: int, 
                        bpe_config: dict) -> TokenizedData:
    """
    Create BPE tokenization using HuggingFace tokenizers with enhanced analysis.
    
    Args:
        raw_data: RawTextData object
        vocab_size: Size of BPE vocabulary
        bpe_config: Configuration dict containing special tokens and other settings
        
    Returns:
        TokenizedData object with BPE tokenization results
    """
    if BPETokenizer is None:
        raise ImportError("BPE tokenization requires `tokenizers` library. Install with: pip install tokenizers")
    
    logger.info(f"Creating BPE tokenization with vocab_size={vocab_size}")
    
    # Extract and validate configuration
    vocab_source = bpe_config.get('vocab_source', 'local')
    special_tokens = bpe_config.get('special_tokens', ["<s>", "</s>", "<pad>", "<unk>", "<mask>"])
    min_frequency = bpe_config.get('min_frequency', 2)
    
    logger.info(f"Using vocabulary source: {vocab_source}")
    
    if vocab_source == "llama3":
        return create_llama3_tokenizer(raw_data, vocab_size, bpe_config)
    
    # Validate special tokens for local training
    if len(special_tokens) >= vocab_size:
        raise ValueError(f"Too many special tokens ({len(special_tokens)}) for vocab_size ({vocab_size})")
    
    logger.info(f"Using {len(special_tokens)} special tokens: {special_tokens}")
    logger.info(f"BPE training with min_frequency={min_frequency}")
    
    # Validate text size for local BPE training
    if vocab_source == "local":
        min_chars_for_bpe = max(vocab_size // 4, 1000)  # At least 1000 chars or vocab_size/4
        if raw_data.num_characters < min_chars_for_bpe:
            logger.warning(f"Text size ({raw_data.num_characters:,} chars) may be too small for "
                          f"BPE vocab_size={vocab_size}. Recommended: {min_chars_for_bpe:,}+ chars")
    
    # Delegate to local BPE tokenizer for consistency
    return create_local_bpe_tokenizer(raw_data, vocab_size, bpe_config)
    
    # Create temporary file for training
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(raw_data.content)
        temp_file = f.name
    
    try:
        # Train BPE tokenizer with enhanced configuration
        tokenizer = BPETokenizer(
            vocab_size=vocab_size, 
            special_tokens=special_tokens
        )
        tokenizer.train(temp_file)
        
        # Tokenize the text
        token_ids = tokenizer.encode(raw_data.content)
        
        # Comprehensive tokenization analysis
        token_frequencies = dict(Counter(token_ids))
        compression_ratio = raw_data.num_characters / len(token_ids)
        vocab_coverage = len(token_frequencies) / vocab_size * 100
        
        # Build comprehensive vocabulary mapping
        vocabulary = {}
        subword_patterns = {
            "special_tokens": 0,
            "single_chars": 0, 
            "subwords": 0,
            "words": 0,
            "long_tokens": 0
        }
        
        for token_id in token_frequencies:
            try:
                decoded = tokenizer.decode([token_id])
                vocabulary[token_id] = decoded
                
                # Categorize token types for analysis
                if decoded in special_tokens:
                    subword_patterns["special_tokens"] += token_frequencies[token_id]
                elif len(decoded) == 1:
                    subword_patterns["single_chars"] += token_frequencies[token_id]
                elif len(decoded) <= 3:
                    subword_patterns["subwords"] += token_frequencies[token_id]
                elif len(decoded) <= 8:
                    subword_patterns["words"] += token_frequencies[token_id]
                else:
                    subword_patterns["long_tokens"] += token_frequencies[token_id]
                    
            except Exception as e:
                logger.warning(f"Could not decode token {token_id}: {e}")
                vocabulary[token_id] = f"<DECODE_ERROR_{token_id}>"
        
        # Count OOV tokens
        unk_token_id = None
        try:
            if "<unk>" in special_tokens:
                unk_tokens = tokenizer.encode("<unk>")
                unk_token_id = unk_tokens[0] if unk_tokens else None
        except Exception as e:
            logger.warning(f"Could not find <unk> token ID: {e}")
        
        oov_count = token_frequencies.get(unk_token_id, 0) if unk_token_id else 0
        
        # Calculate average token length in characters
        total_chars = sum(len(vocabulary.get(token_id, "")) * count 
                         for token_id, count in token_frequencies.items())
        avg_token_length = total_chars / len(token_ids) if token_ids else 1.0
        
        logger.info(f"Tokenized {raw_data.num_characters:,} characters into {len(token_ids):,} BPE tokens")
        logger.info(f"Compression ratio: {compression_ratio:.3f}, Vocab coverage: {vocab_coverage:.1f}% ({len(token_frequencies):,}/{vocab_size})")
        logger.info(f"OOV tokens: {oov_count:,}, Avg token length: {avg_token_length:.2f} chars")
        logger.info(f"Token distribution: special={subword_patterns['special_tokens']}, single_char={subword_patterns['single_chars']}, subwords={subword_patterns['subwords']}, words={subword_patterns['words']}, long={subword_patterns['long_tokens']}")
        
        tokenizer_metadata = {
            "vocab_size": vocab_size,
            "special_tokens": special_tokens,
            "tokenizer_object": tokenizer,
            "actual_vocab_used": len(token_frequencies),
            "unk_token_id": unk_token_id,
            "compression_ratio": compression_ratio
        }
        
        # Get special token IDs
        special_token_ids = []
        for token in special_tokens:
            try:
                token_ids_for_special = tokenizer.encode(token)
                if token_ids_for_special:
                    special_token_ids.append(token_ids_for_special[0])
            except:
                pass
        
        return TokenizedData(
            token_ids=token_ids,
            vocab_size=vocab_size,
            tokenizer_type="bpe",
            original_text_size=raw_data.num_characters,
            token_frequencies=token_frequencies,
            oov_count=oov_count,
            avg_token_length=avg_token_length,
            compression_ratio=compression_ratio,
            vocabulary=vocabulary,
            vocab_coverage=vocab_coverage,
            subword_stats=subword_patterns,
            special_token_ids=special_token_ids
        )
    finally:
        # Clean up temporary file
        if os.path.exists(temp_file):
            os.unlink(temp_file)


def split_dataset(tokenized_data: TokenizedData, train_split: float = 0.9, 
                 split_strategy: str = "sequential", random_seed: int = 42) -> DatasetSplit:
    """
    Split tokenized data into train and validation sets with multiple strategies.
    
    Args:
        tokenized_data: TokenizedData object
        train_split: Fraction of data to use for training
        split_strategy: Strategy for splitting ('sequential', 'random', 'interleaved')
        random_seed: Random seed for reproducible splits
        
    Returns:
        DatasetSplit object
    """
    logger.info(f"Splitting dataset with train_split={train_split}, strategy={split_strategy}")
    
    tokens = torch.tensor(tokenized_data.token_ids, dtype=torch.long)
    n_tokens = len(tokens)
    n_train = int(n_tokens * train_split)
    
    # Ensure minimum validation size
    min_val_size = max(100, int(n_tokens * 0.01))  # At least 100 tokens or 1%
    if n_tokens - n_train < min_val_size:
        n_train = n_tokens - min_val_size
        logger.warning(f"Adjusted train size to ensure minimum validation size: {min_val_size}")
    
    if split_strategy == "sequential":
        # Traditional sequential split
        train_tokens = tokens[:n_train]
        val_tokens = tokens[n_train:]
        
    elif split_strategy == "random":
        # Random shuffle then split (better for diverse validation)
        torch.manual_seed(random_seed)
        indices = torch.randperm(n_tokens)
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        train_tokens = tokens[train_indices]
        val_tokens = tokens[val_indices]
        
    elif split_strategy == "interleaved":
        # Interleaved sampling for better distribution
        val_step = int(1 / (1 - train_split))
        val_indices = list(range(val_step - 1, n_tokens, val_step))
        train_indices = [i for i in range(n_tokens) if i not in val_indices]
        
        # Adjust if we have too many validation samples
        if len(val_indices) > n_tokens - n_train:
            val_indices = val_indices[:n_tokens - n_train]
            train_indices = [i for i in range(n_tokens) if i not in val_indices]
        
        train_tokens = tokens[train_indices]
        val_tokens = tokens[val_indices]
        
    else:
        raise ValueError(f"Unknown split_strategy: {split_strategy}")
    
    # Verify vocabulary coverage in both splits
    train_vocab = set(train_tokens.unique().tolist())
    val_vocab = set(val_tokens.unique().tolist())
    vocab_overlap = len(train_vocab & val_vocab) / len(train_vocab | val_vocab)
    
    logger.info(f"Created train set: {len(train_tokens):,} tokens, val set: {len(val_tokens):,} tokens")
    logger.info(f"Vocabulary overlap between train/val: {vocab_overlap:.3f}")
    
    return DatasetSplit(
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        train_size=len(train_tokens),
        val_size=len(val_tokens),
        split_ratio=len(train_tokens) / n_tokens
    )


def validate_dataset(dataset_split: DatasetSplit, tokenized_data: TokenizedData, 
                    min_sequence_length: int = 128, quality_thresholds: Dict[str, float] = None) -> Dict[str, Any]:
    """
    Validate the prepared dataset with comprehensive quality checks.
    
    Args:
        dataset_split: DatasetSplit object
        tokenized_data: TokenizedData object
        min_sequence_length: Minimum sequence length for training
        quality_thresholds: Custom thresholds for quality checks
        
    Returns:
        Dictionary with validation metrics and statistics
    """
    logger.info("Validating prepared dataset")
    
    if quality_thresholds is None:
        quality_thresholds = {
            "min_vocab_coverage": 0.1,  # More lenient for small datasets
            "max_oov_ratio": 0.1,
            "min_compression_ratio": 0.5,
            "max_compression_ratio": 10.0,
            "min_token_diversity": 0.1
        }
    
    stats = {
        "total_tokens": len(tokenized_data.token_ids),
        "train_tokens": dataset_split.train_size,
        "val_tokens": dataset_split.val_size,
        "vocab_size": tokenized_data.vocab_size,
        "tokenizer_type": tokenized_data.tokenizer_type,
        "compression_ratio": tokenized_data.compression_ratio,
        "min_sequence_length": min_sequence_length,
        "oov_count": tokenized_data.oov_count,
        "avg_token_length": tokenized_data.avg_token_length
    }
    
    # Check data sufficiency
    min_train_tokens = min_sequence_length * 10  # More reasonable minimum
    stats["sufficient_train_data"] = dataset_split.train_size >= min_train_tokens
    stats["sufficient_val_data"] = dataset_split.val_size >= min_sequence_length * 2
    
    # Vocabulary analysis
    train_unique_tokens = len(torch.unique(dataset_split.train_tokens))
    val_unique_tokens = len(torch.unique(dataset_split.val_tokens))
    
    stats["train_unique_tokens"] = train_unique_tokens
    stats["val_unique_tokens"] = val_unique_tokens
    stats["train_vocab_coverage"] = train_unique_tokens / tokenized_data.vocab_size
    stats["val_vocab_coverage"] = val_unique_tokens / tokenized_data.vocab_size
    
    # Token frequency analysis
    if tokenized_data.token_frequencies:
        freq_values = list(tokenized_data.token_frequencies.values())
        stats["token_freq_mean"] = sum(freq_values) / len(freq_values)
        stats["token_freq_std"] = (sum((x - stats["token_freq_mean"])**2 for x in freq_values) / len(freq_values))**0.5
        stats["most_common_token_freq"] = max(freq_values)
        stats["token_diversity"] = len(freq_values) / sum(freq_values)  # Inverse Simpson index approximation
    
    # OOV analysis
    if tokenized_data.oov_count > 0:
        stats["oov_ratio"] = tokenized_data.oov_count / len(tokenized_data.token_ids)
    else:
        stats["oov_ratio"] = 0.0
    
    # Sequence length distribution analysis
    if dataset_split.train_size >= min_sequence_length:
        # Sample sequences to analyze length distribution
        sample_size = min(1000, dataset_split.train_size // min_sequence_length)
        sequence_lengths = []
        for i in range(0, min(sample_size * min_sequence_length, dataset_split.train_size), min_sequence_length):
            seq_end = min(i + min_sequence_length, dataset_split.train_size)
            sequence_lengths.append(seq_end - i)
        
        if sequence_lengths:
            stats["avg_sequence_length"] = sum(sequence_lengths) / len(sequence_lengths)
            stats["sequence_length_variance"] = sum((x - stats["avg_sequence_length"])**2 for x in sequence_lengths) / len(sequence_lengths)
    
    # Quality checks with detailed issues
    issues = []
    warnings = []
    
    # Critical issues (will prevent training)
    if not stats["sufficient_train_data"]:
        issues.append(f"Insufficient training data (need at least {min_train_tokens:,} tokens, got {dataset_split.train_size:,})")
    
    if not stats["sufficient_val_data"]:
        issues.append(f"Insufficient validation data (need at least {min_sequence_length * 2:,} tokens, got {dataset_split.val_size:,})")
    
    # Quality warnings (training possible but may be suboptimal)
    if stats["train_vocab_coverage"] < quality_thresholds["min_vocab_coverage"]:
        warnings.append(f"Low vocabulary coverage in training data ({stats['train_vocab_coverage']:.3f} < {quality_thresholds['min_vocab_coverage']})")
    
    if stats["compression_ratio"] < quality_thresholds["min_compression_ratio"]:
        warnings.append(f"Low compression ratio ({stats['compression_ratio']:.3f}), tokenizer may be inefficient")
    
    if stats["compression_ratio"] > quality_thresholds["max_compression_ratio"]:
        warnings.append(f"Very high compression ratio ({stats['compression_ratio']:.3f}), may indicate data quality issues")
    
    if stats["oov_ratio"] > quality_thresholds["max_oov_ratio"]:
        warnings.append(f"High OOV ratio ({stats['oov_ratio']:.3f}), consider larger vocabulary")
    
    if "token_diversity" in stats and stats["token_diversity"] < quality_thresholds["min_token_diversity"]:
        warnings.append(f"Low token diversity ({stats['token_diversity']:.3f}), text may be repetitive")
    
    stats["validation_issues"] = issues
    stats["validation_warnings"] = warnings
    stats["validation_passed"] = len(issues) == 0
    
    # Log validation results
    if stats["validation_passed"]:
        logger.info("Dataset validation PASSED")
        if warnings:
            logger.warning(f"Validation warnings: {warnings}")
    else:
        logger.error(f"Dataset validation FAILED with issues: {issues}")
    
    # Log key statistics
    for key, value in stats.items():
        if key not in ["validation_issues", "validation_warnings"]:
            logger.info(f"{key}: {value}")
    
    return stats


def prepare_training_data(dataset_split: DatasetSplit, block_size: int = 256, 
                         sequence_strategy: str = "sliding", stride: Optional[int] = None) -> Dict[str, Any]:
    """
    Prepare final training tensors with advanced sequence handling.
    
    Args:
        dataset_split: DatasetSplit object
        block_size: Sequence length for training
        sequence_strategy: Strategy for creating sequences ('sliding', 'non_overlapping', 'random')
        stride: Step size for sliding window (default: block_size for non-overlapping)
        
    Returns:
        Dictionary with prepared training data and metadata
    """
    logger.info(f"Preparing training data with block_size={block_size}, strategy={sequence_strategy}")
    
    if stride is None:
        stride = 1 if sequence_strategy == "sliding" else block_size
    
    def create_sequences(tokens: torch.Tensor, strategy: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create sequences with input/target pairs using specified strategy."""
        if len(tokens) <= block_size:
            # Handle short sequences with padding
            padded_input = torch.zeros(block_size, dtype=tokens.dtype)
            padded_target = torch.zeros(block_size, dtype=tokens.dtype)
            
            seq_len = len(tokens) - 1 if len(tokens) > 0 else 0
            if seq_len > 0:
                padded_input[:seq_len] = tokens[:seq_len]
                padded_target[:seq_len] = tokens[1:seq_len + 1]
            
            return padded_input.unsqueeze(0), padded_target.unsqueeze(0)
        
        if strategy == "sliding":
            # Sliding window with stride
            num_sequences = (len(tokens) - block_size - 1) // stride + 1
            inputs = torch.stack([
                tokens[i:i + block_size] for i in range(0, num_sequences * stride, stride)
            ])
            targets = torch.stack([
                tokens[i + 1:i + block_size + 1] for i in range(0, num_sequences * stride, stride)
            ])
            
        elif strategy == "non_overlapping":
            # Non-overlapping chunks
            num_full_sequences = (len(tokens) - 1) // block_size
            total_tokens_used = num_full_sequences * block_size
            
            if num_full_sequences == 0:
                return create_sequences(tokens, "sliding")  # Fallback for very short sequences
            
            reshaped_tokens = tokens[:total_tokens_used + 1].view(num_full_sequences, block_size + 1)
            inputs = reshaped_tokens[:, :-1]
            targets = reshaped_tokens[:, 1:]
            
        elif strategy == "random":
            # Random sampling of sequences (good for large datasets)
            max_sequences = min(10000, len(tokens) - block_size - 1)  # Cap for memory
            random_starts = torch.randperm(len(tokens) - block_size - 1)[:max_sequences]
            
            inputs = torch.stack([
                tokens[start:start + block_size] for start in random_starts
            ])
            targets = torch.stack([
                tokens[start + 1:start + block_size + 1] for start in random_starts
            ])
            
        else:
            raise ValueError(f"Unknown sequence_strategy: {strategy}")
        
        return inputs, targets
    
    # Create sequences for training and validation
    train_inputs, train_targets = create_sequences(dataset_split.train_tokens, sequence_strategy)
    val_inputs, val_targets = create_sequences(dataset_split.val_tokens, sequence_strategy)
    
    # Compute additional statistics
    train_size = len(train_inputs)
    val_size = len(val_inputs)
    
    # Analyze sequence statistics
    train_vocab_in_sequences = len(torch.unique(train_inputs))
    val_vocab_in_sequences = len(torch.unique(val_inputs))
    
    # Memory usage estimation (rough)
    train_memory_mb = (train_inputs.numel() + train_targets.numel()) * 4 / (1024 * 1024)  # 4 bytes per float32
    val_memory_mb = (val_inputs.numel() + val_targets.numel()) * 4 / (1024 * 1024)
    
    logger.info(f"Created {train_size:,} training sequences and {val_size:,} validation sequences")
    logger.info(f"Training data shape: {train_inputs.shape}, Validation data shape: {val_inputs.shape}")
    logger.info(f"Memory usage: ~{train_memory_mb:.1f}MB train, ~{val_memory_mb:.1f}MB val")
    
    return {
        # Training data
        "train_sequences": train_inputs,
        "train_targets": train_targets,
        "val_sequences": val_inputs,
        "val_targets": val_targets,
        
        # Metadata
        "train_size": train_size,
        "val_size": val_size,
        "block_size": block_size,
        "sequence_strategy": sequence_strategy,
        "stride": stride,
        
        # Statistics
        "train_vocab_in_sequences": train_vocab_in_sequences,
        "val_vocab_in_sequences": val_vocab_in_sequences,
        "train_memory_mb": train_memory_mb,
        "val_memory_mb": val_memory_mb,
        "total_memory_mb": train_memory_mb + val_memory_mb
    }


def create_llama3_tokenizer(raw_data: RawTextData, vocab_size: int, bpe_config: dict) -> TokenizedData:
    """
    Use Llama 3 tokenizer vocabulary for tokenization.
    
    Args:
        raw_data: RawTextData object
        vocab_size: Target vocab size (will be adjusted to Llama 3 vocab size)
        bpe_config: Configuration with Llama 3 settings
        
    Returns:
        TokenizedData object with Llama 3 tokenization
    """
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise ImportError("Llama 3 tokenization requires transformers library. Install with: pip install transformers")
    
    model_id = bpe_config.get('llama3_model_id', 'meta-llama/Llama-3.2-1B')
    vocab_path = bpe_config.get('llama3_vocab_path')
    
    logger.info(f"Loading Llama 3 tokenizer from: {model_id if not vocab_path else vocab_path}")
    
    try:
        # Load Llama 3 tokenizer
        if vocab_path:
            tokenizer = AutoTokenizer.from_pretrained(vocab_path, local_files_only=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
        
        # Tokenize the text
        encoding = tokenizer(raw_data.content, return_tensors="pt", add_special_tokens=True)
        token_ids = encoding.input_ids.squeeze().tolist()
        
        # Handle single token case
        if not isinstance(token_ids, list):
            token_ids = [token_ids]
        
        # Analyze tokenization
        token_frequencies = dict(Counter(token_ids))
        compression_ratio = raw_data.num_characters / len(token_ids)
        actual_vocab_size = tokenizer.vocab_size
        vocab_coverage = len(token_frequencies) / actual_vocab_size * 100
        
        # Build vocabulary mapping
        vocabulary = {}
        subword_patterns = {
            "special_tokens": 0,
            "single_chars": 0,
            "subwords": 0, 
            "words": 0,
            "long_tokens": 0
        }
        
        # Get special tokens
        special_token_ids = []
        special_tokens_list = []
        
        if hasattr(tokenizer, 'special_tokens_map'):
            for token_type, token in tokenizer.special_tokens_map.items():
                if token:
                    token_id = tokenizer.convert_tokens_to_ids(token)
                    if token_id is not None:
                        special_token_ids.append(token_id)
                        special_tokens_list.append(token)
        
        # Analyze used tokens
        for token_id in token_frequencies:
            try:
                decoded = tokenizer.decode([token_id], skip_special_tokens=False)
                vocabulary[token_id] = decoded
                
                # Categorize tokens
                if token_id in special_token_ids:
                    subword_patterns["special_tokens"] += token_frequencies[token_id]
                elif len(decoded) == 1:
                    subword_patterns["single_chars"] += token_frequencies[token_id]
                elif len(decoded) <= 3:
                    subword_patterns["subwords"] += token_frequencies[token_id]
                elif len(decoded) <= 8:
                    subword_patterns["words"] += token_frequencies[token_id]
                else:
                    subword_patterns["long_tokens"] += token_frequencies[token_id]
                    
            except Exception as e:
                logger.warning(f"Could not decode Llama 3 token {token_id}: {e}")
                vocabulary[token_id] = f"<DECODE_ERROR_{token_id}>"
        
        # Calculate average token length
        total_chars = sum(len(vocabulary.get(token_id, "")) * count 
                         for token_id, count in token_frequencies.items())
        avg_token_length = total_chars / len(token_ids) if token_ids else 1.0
        
        logger.info(f"Llama 3 tokenization: {raw_data.num_characters:,} chars → {len(token_ids):,} tokens")
        logger.info(f"Actual vocab size: {actual_vocab_size:,}, Coverage: {vocab_coverage:.2f}%")
        logger.info(f"Compression ratio: {compression_ratio:.3f}, Avg token length: {avg_token_length:.2f}")
        logger.info(f"Special tokens found: {len(special_token_ids)} ({special_tokens_list})")
        logger.info(f"Token distribution: special={subword_patterns['special_tokens']}, single_char={subword_patterns['single_chars']}, subwords={subword_patterns['subwords']}, words={subword_patterns['words']}, long={subword_patterns['long_tokens']}")
        
        return TokenizedData(
            token_ids=token_ids,
            vocab_size=actual_vocab_size,
            tokenizer_type="llama3_bpe",
            original_text_size=raw_data.num_characters,
            token_frequencies=token_frequencies,
            oov_count=0,  # Llama 3 handles unknown tokens internally
            avg_token_length=avg_token_length,
            compression_ratio=compression_ratio,
            vocabulary=vocabulary,
            vocab_coverage=vocab_coverage,
            subword_stats=subword_patterns,
            special_token_ids=special_token_ids
        )
        
    except Exception as e:
        logger.error(f"Failed to load Llama 3 tokenizer: {e}")
        logger.info("Falling back to local BPE training")
        # Fallback to local training
        return create_local_bpe_tokenizer(raw_data, vocab_size, bpe_config)


def create_local_bpe_tokenizer(raw_data: RawTextData, vocab_size: int, bpe_config: dict) -> TokenizedData:
    """
    Create local BPE tokenizer (original implementation).
    """
    special_tokens = bpe_config.get('special_tokens', ["<s>", "</s>", "<pad>", "<unk>", "<mask>"])
    
    # Validate special tokens for local training
    if len(special_tokens) >= vocab_size:
        raise ValueError(f"Too many special tokens ({len(special_tokens)}) for vocab_size ({vocab_size})")
    
    # Create temporary file for training
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(raw_data.content)
        temp_file = f.name
    
    try:
        # Train BPE tokenizer with enhanced configuration
        tokenizer = BPETokenizer(
            vocab_size=vocab_size, 
            special_tokens=special_tokens
        )
        tokenizer.train(temp_file)
        
        # Continue with existing local BPE logic...
        token_ids = tokenizer.encode(raw_data.content)
        token_frequencies = dict(Counter(token_ids))
        compression_ratio = raw_data.num_characters / len(token_ids)
        vocab_coverage = len(token_frequencies) / vocab_size * 100
        
        # Build vocabulary mapping (existing code)
        vocabulary = {}
        subword_patterns = {
            "special_tokens": 0,
            "single_chars": 0, 
            "subwords": 0,
            "words": 0,
            "long_tokens": 0
        }
        
        for token_id in token_frequencies:
            try:
                decoded = tokenizer.decode([token_id])
                vocabulary[token_id] = decoded
                
                if decoded in special_tokens:
                    subword_patterns["special_tokens"] += token_frequencies[token_id]
                elif len(decoded) == 1:
                    subword_patterns["single_chars"] += token_frequencies[token_id]
                elif len(decoded) <= 3:
                    subword_patterns["subwords"] += token_frequencies[token_id]
                elif len(decoded) <= 8:
                    subword_patterns["words"] += token_frequencies[token_id]
                else:
                    subword_patterns["long_tokens"] += token_frequencies[token_id]
                    
            except Exception as e:
                logger.warning(f"Could not decode token {token_id}: {e}")
                vocabulary[token_id] = f"<DECODE_ERROR_{token_id}>"
        
        # Get special token IDs
        special_token_ids = []
        for token in special_tokens:
            try:
                token_ids_for_special = tokenizer.encode(token)
                if token_ids_for_special:
                    special_token_ids.append(token_ids_for_special[0])
            except:
                pass
        
        avg_token_length = sum(len(vocabulary.get(token_id, "")) * count 
                              for token_id, count in token_frequencies.items()) / len(token_ids)
        
        logger.info(f"Local BPE: {raw_data.num_characters:,} chars → {len(token_ids):,} tokens")
        logger.info(f"Compression ratio: {compression_ratio:.3f}, Vocab coverage: {vocab_coverage:.1f}%")
        
        return TokenizedData(
            token_ids=token_ids,
            vocab_size=vocab_size,
            tokenizer_type="local_bpe",
            original_text_size=raw_data.num_characters,
            token_frequencies=token_frequencies,
            oov_count=0,
            avg_token_length=avg_token_length,
            compression_ratio=compression_ratio,
            vocabulary=vocabulary,
            vocab_coverage=vocab_coverage,
            subword_stats=subword_patterns,
            special_token_ids=special_token_ids
        )
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)


def save_vocabulary_info(tokenized_data: TokenizedData, output_path: str = "data/06_models/vocabulary_info.json") -> Dict[str, Any]:
    """
    Save comprehensive vocabulary information to file.
    
    Args:
        tokenized_data: TokenizedData with vocabulary information
        output_path: Path to save vocabulary info
        
    Returns:
        Dictionary with vocabulary statistics
    """
    import json
    from pathlib import Path
    
    vocab_info = {
        "tokenizer_type": tokenized_data.tokenizer_type,
        "vocab_size": tokenized_data.vocab_size,
        "vocab_coverage": tokenized_data.vocab_coverage,
        "tokens_used": len(tokenized_data.token_frequencies),
        "compression_ratio": tokenized_data.compression_ratio,
        "avg_token_length": tokenized_data.avg_token_length,
        "subword_stats": tokenized_data.subword_stats,
        "special_token_ids": tokenized_data.special_token_ids,
        "top_20_tokens": [],
        "vocabulary_sample": {}
    }
    
    # Get top 20 most frequent tokens
    sorted_tokens = sorted(tokenized_data.token_frequencies.items(), 
                          key=lambda x: x[1], reverse=True)[:20]
    
    for token_id, count in sorted_tokens:
        token_text = tokenized_data.vocabulary.get(token_id, f"<UNKNOWN_{token_id}>")
        vocab_info["top_20_tokens"].append({
            "token_id": token_id,
            "text": token_text,
            "frequency": count,
            "percentage": count / len(tokenized_data.token_ids) * 100
        })
    
    # Save a sample of the vocabulary (first 100 used tokens)
    used_tokens = list(tokenized_data.token_frequencies.keys())[:100]
    for token_id in used_tokens:
        token_text = tokenized_data.vocabulary.get(token_id, f"<UNKNOWN_{token_id}>")
        vocab_info["vocabulary_sample"][str(token_id)] = token_text
    
    # Save to file
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(vocab_info, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Saved vocabulary info to {output_path}")
    logger.info(f"Vocabulary utilization: {len(tokenized_data.token_frequencies)}/{tokenized_data.vocab_size} tokens ({vocab_info['vocab_coverage']:.1f}%)")
    
    return vocab_info


def create_data_samples(training_data: Dict[str, Any], tokenizer_metadata: Dict[str, Any], 
                       num_samples: int = 5) -> Dict[str, Any]:
    """
    Create representative data samples for inspection and debugging.
    
    Args:
        training_data: Prepared training data
        tokenizer_metadata: Tokenizer metadata for decoding
        num_samples: Number of samples to create
        
    Returns:
        Dictionary with sample data and analysis
    """
    logger.info(f"Creating {num_samples} data samples for inspection")
    
    samples = {
        "input_samples": [],
        "target_samples": [],
        "decoded_samples": [],
        "sequence_lengths": [],
        "sample_statistics": {}
    }
    
    train_sequences = training_data["train_sequences"]
    train_targets = training_data["train_targets"]
    
    # Sample random sequences
    num_available = len(train_sequences)
    sample_indices = torch.randperm(num_available)[:min(num_samples, num_available)]
    
    tokenizer = tokenizer_metadata.get("tokenizer_object")
    
    for i, idx in enumerate(sample_indices):
        input_seq = train_sequences[idx]
        target_seq = train_targets[idx]
        
        samples["input_samples"].append(input_seq.tolist())
        samples["target_samples"].append(target_seq.tolist())
        samples["sequence_lengths"].append(len(input_seq))
        
        # Decode if tokenizer available
        if tokenizer is not None:
            try:
                decoded_input = tokenizer.decode(input_seq.tolist())
                decoded_target = tokenizer.decode(target_seq.tolist())
                samples["decoded_samples"].append({
                    "input": decoded_input[:200] + "..." if len(decoded_input) > 200 else decoded_input,
                    "target": decoded_target[:200] + "..." if len(decoded_target) > 200 else decoded_target
                })
            except Exception as e:
                logger.warning(f"Failed to decode sample {i}: {e}")
                samples["decoded_samples"].append({"input": "<decode_error>", "target": "<decode_error>"})
        
        # Log first sample for immediate inspection
        if i == 0:
            logger.info(f"Sample sequence shape: {input_seq.shape}")
            logger.info(f"Sample input tokens (first 20): {input_seq[:20].tolist()}")
            if tokenizer and len(samples["decoded_samples"]) > 0:
                logger.info(f"Sample decoded (first 100 chars): {samples['decoded_samples'][0]['input'][:100]}")
    
    # Compute sample statistics
    if samples["sequence_lengths"]:
        samples["sample_statistics"] = {
            "avg_length": sum(samples["sequence_lengths"]) / len(samples["sequence_lengths"]),
            "min_length": min(samples["sequence_lengths"]),
            "max_length": max(samples["sequence_lengths"]),
            "num_samples": len(samples["sequence_lengths"])
        }
    
    logger.info(f"Created {len(samples['input_samples'])} samples with avg length {samples['sample_statistics'].get('avg_length', 0):.1f}")
    
    return samples


def compute_dataset_fingerprint(raw_data: RawTextData, tokenized_data: TokenizedData, 
                               dataset_split: DatasetSplit) -> Dict[str, Any]:
    """
    Compute a comprehensive fingerprint of the dataset for reproducibility and comparison.
    
    Args:
        raw_data: Raw text data
        tokenized_data: Tokenized data
        dataset_split: Dataset split
        
    Returns:
        Dictionary with dataset fingerprint
    """
    logger.info("Computing dataset fingerprint")
    
    fingerprint = {
        "content_hash": raw_data.content_hash,
        "tokenizer_type": tokenized_data.tokenizer_type,
        "vocab_size": tokenized_data.vocab_size,
        "total_tokens": len(tokenized_data.token_ids),
        "train_size": dataset_split.train_size,
        "val_size": dataset_split.val_size,
        "compression_ratio": tokenized_data.compression_ratio,
        "split_ratio": dataset_split.split_ratio
    }
    
    # Token frequency fingerprint (top tokens)
    if tokenized_data.token_frequencies:
        top_tokens = sorted(tokenized_data.token_frequencies.items(), key=lambda x: x[1], reverse=True)[:20]
        fingerprint["top_token_frequencies"] = dict(top_tokens)
    
    # Train/val token hashes for split verification
    # Convert tensors to bytes for hashing
    if hasattr(dataset_split.train_tokens, 'numpy'):
        train_bytes = dataset_split.train_tokens.numpy().tobytes()
    else:
        train_bytes = bytes(dataset_split.train_tokens)
    
    if hasattr(dataset_split.val_tokens, 'numpy'):
        val_bytes = dataset_split.val_tokens.numpy().tobytes()
    else:
        val_bytes = bytes(dataset_split.val_tokens)
        
    train_hash = hashlib.md5(train_bytes).hexdigest()
    val_hash = hashlib.md5(val_bytes).hexdigest()
    
    fingerprint["train_hash"] = train_hash
    fingerprint["val_hash"] = val_hash
    fingerprint["fingerprint_version"] = "1.0"
    
    logger.info(f"Dataset fingerprint: content={fingerprint['content_hash'][:8]}, "
                f"train={train_hash}, val={val_hash}")
    
    return fingerprint