"""
Data preparation pipeline for LLM training.
"""

from kedro.pipeline import Pipeline, node, pipeline

from .nodes import (
    ingest_raw_text,
    ingest_data_source,
    create_byte_tokenizer,
    create_bpe_tokenizer,
    split_dataset,
    validate_dataset,
    prepare_training_data,
    create_data_samples,
    compute_dataset_fingerprint,
    save_vocabulary_info,
)


def create_pipeline(**kwargs) -> Pipeline:
    """
    Create the data preparation pipeline.
    
    This pipeline includes:
    1. Raw text data ingestion
    2. Tokenization (byte-level or BPE)
    3. Train/validation splitting
    4. Dataset validation
    5. Training data preparation
    
    Returns:
        A Pipeline object for data preparation
    """
    
    # Base pipeline for byte-level tokenization
    byte_tokenization_pipeline = pipeline([
        node(
            func=ingest_raw_text,
            inputs="params:raw_text_path",
            outputs="raw_data",
            name="ingest_raw_text_node",
        ),
        node(
            func=create_byte_tokenizer,
            inputs="raw_data",
            outputs="tokenized_data_byte",
            name="create_byte_tokenizer_node",
        ),
        node(
            func=split_dataset,
            inputs=["tokenized_data_byte", "params:train_split"],
            outputs="dataset_split_byte",
            name="split_dataset_byte_node",
        ),
        node(
            func=validate_dataset,
            inputs=["dataset_split_byte", "tokenized_data_byte", "params:min_sequence_length"],
            outputs="validation_stats_byte",
            name="validate_dataset_byte_node",
        ),
        node(
            func=prepare_training_data,
            inputs=["dataset_split_byte", "params:block_size"],
            outputs="training_data_byte",
            name="prepare_training_data_byte_node",
        ),
    ], namespace="byte_tokenization")
    
    # BPE tokenization pipeline (alternative to byte-level)
    bpe_tokenization_pipeline = pipeline([
        node(
            func=ingest_raw_text,
            inputs="params:raw_text_path",
            outputs="raw_data",
            name="ingest_raw_text_node",
        ),
        node(
            func=create_bpe_tokenizer,
            inputs=["raw_data", "params:bpe_vocab_size", "params:special_tokens"],
            outputs=["tokenized_data_bpe", "tokenizer_metadata_bpe"],
            name="create_bpe_tokenizer_node",
        ),
        node(
            func=split_dataset,
            inputs=["tokenized_data_bpe", "params:train_split"],
            outputs="dataset_split_bpe",
            name="split_dataset_bpe_node",
        ),
        node(
            func=validate_dataset,
            inputs=["dataset_split_bpe", "tokenized_data_bpe", "params:min_sequence_length"],
            outputs="validation_stats_bpe",
            name="validate_dataset_bpe_node",
        ),
        node(
            func=prepare_training_data,
            inputs=["dataset_split_bpe", "params:block_size"],
            outputs="training_data_bpe",
            name="prepare_training_data_bpe_node",
        ),
    ], namespace="bpe_tokenization")
    
    return byte_tokenization_pipeline + bpe_tokenization_pipeline


def create_byte_pipeline(**kwargs) -> Pipeline:
    """Create enhanced pipeline for byte-level tokenization with all improvements."""
    return pipeline([
        node(
            func=ingest_raw_text,
            inputs=["params:raw_text_path", "params:preprocessing_config"],
            outputs="raw_data",
            name="ingest_raw_text",
        ),
        node(
            func=create_byte_tokenizer,
            inputs="raw_data",
            outputs="tokenized_data",
            name="create_byte_tokenizer",
        ),
        node(
            func=split_dataset,
            inputs=["tokenized_data", "params:train_split", "params:split_strategy", "params:random_seed"],
            outputs="dataset_split",
            name="split_dataset",
        ),
        node(
            func=validate_dataset,
            inputs=["dataset_split", "tokenized_data", "params:min_sequence_length", "params:quality_thresholds"],
            outputs="validation_stats",
            name="validate_dataset",
        ),
        node(
            func=prepare_training_data,
            inputs=["dataset_split", "params:block_size", "params:sequence_strategy", "params:stride"],
            outputs="training_data",
            name="prepare_training_data",
        ),
        node(
            func=compute_dataset_fingerprint,
            inputs=["raw_data", "tokenized_data", "dataset_split"],
            outputs="dataset_fingerprint",
            name="compute_fingerprint",
        ),
        node(
            func=save_vocabulary_info,
            inputs="tokenized_data",
            outputs="vocabulary_info",
            name="save_vocabulary_info",
        ),
    ])


def create_bpe_pipeline(**kwargs) -> Pipeline:
    """Create enhanced pipeline for BPE tokenization with all improvements."""
    return pipeline([
        node(
            func=ingest_raw_text,
            inputs=["params:raw_text_path", "params:preprocessing_config"],
            outputs="raw_data",
            name="ingest_raw_text",
        ),
        node(
            func=create_bpe_tokenizer,
            inputs=["raw_data", "params:vocab_size", "params:bpe_config"],
            outputs="tokenized_data",
            name="create_bpe_tokenizer",
        ),
        node(
            func=split_dataset,
            inputs=["tokenized_data", "params:train_split", "params:split_strategy", "params:random_seed"],
            outputs="dataset_split",
            name="split_dataset",
        ),
        node(
            func=validate_dataset,
            inputs=["dataset_split", "tokenized_data", "params:min_sequence_length", "params:quality_thresholds"],
            outputs="validation_stats",
            name="validate_dataset",
        ),
        node(
            func=prepare_training_data,
            inputs=["dataset_split", "params:block_size", "params:sequence_strategy", "params:stride"],
            outputs="training_data",
            name="prepare_training_data",
        ),
        node(
            func=compute_dataset_fingerprint,
            inputs=["raw_data", "tokenized_data", "dataset_split"],
            outputs="dataset_fingerprint",
            name="compute_fingerprint",
        ),
        node(
            func=save_vocabulary_info,
            inputs="tokenized_data",
            outputs="vocabulary_info",
            name="save_vocabulary_info",
        ),
    ])


def create_enhanced_pipeline(**kwargs) -> Pipeline:
    """Create enhanced pipeline with flexible data source support."""
    return pipeline([
        node(
            func=ingest_data_source,
            inputs=["params:data_source_config", "params:preprocessing_config"],
            outputs="raw_data",
            name="ingest_data_source",
        ),
        node(
            func=create_byte_tokenizer,
            inputs="raw_data",
            outputs="tokenized_data",
            name="create_byte_tokenizer",
        ),
        node(
            func=save_vocabulary_info,
            inputs="tokenized_data",
            outputs="vocabulary_info",
            name="save_vocabulary_info",
        ),
        node(
            func=split_dataset,
            inputs=["tokenized_data", "params:train_split", "params:split_strategy", "params:random_seed"],
            outputs="dataset_split",
            name="split_dataset",
        ),
        node(
            func=prepare_training_data,
            inputs=["dataset_split", "params:block_size", "params:sequence_strategy", "params:stride"],
            outputs="training_data",
            name="prepare_training_data",
        ),
        node(
            func=validate_dataset,
            inputs=["dataset_split", "tokenized_data", "params:min_sequence_length", "params:quality_thresholds"],
            outputs="validation_stats",
            name="validate_dataset",
        ),
        node(
            func=compute_dataset_fingerprint,
            inputs=["raw_data", "tokenized_data", "dataset_split"],
            outputs="dataset_fingerprint",
            name="compute_fingerprint",
        ),
    ])
