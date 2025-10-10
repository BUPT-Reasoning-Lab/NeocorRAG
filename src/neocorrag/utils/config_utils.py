import os
from dataclasses import dataclass, field
from typing import (
    Literal,
    Union,
    Optional
)

from .logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class BaseConfig:
    """One and only configuration."""
    # LLM specific attributes 
    llm_name: str = field(
        default="llama-3.2-3b-instruct",
        metadata={"help": "Class name indicating which LLM model to use."}
    )
    llm_base_url: str = field(
        default=None,
        metadata={"help": "Base URL for the LLM model, if none, means using OPENAI service."}
    )
    llm_api_key: str = field(
        default=None,
        metadata={"help": "API key for the LLM model."}
    )
    # Graph building LLM specific attributes
    graph_llm_name: str = field(
        default="llama-3.3-70b-instruct",
        metadata={"help": "Class name indicating which LLM model to use for graph building (OpenIE)."}
    )
    graph_llm_base_url: str = field(
        default=None,
        metadata={"help": "Base URL for the graph building LLM model, if none, means using OPENAI service."}
    )
    graph_llm_api_key: str = field(
        default=None,
        metadata={"help": "API key for the graph building LLM model."}
    )
    max_new_tokens: Union[None, int] = field(
        default=2048,
        metadata={"help": "Max new tokens to generate in each inference."}
    )
    num_gen_choices: int = field(
        default=1,
        metadata={"help": "How many chat completion choices to generate for each input message."}
    )
    seed: Union[None, int] = field(
        default=None,
        metadata={"help": "Random seed."}
    )
    temperature: float = field(
        default=0,
        metadata={"help": "Temperature for sampling in each inference."}
    )
    response_format: Union[dict, None] = field(
        default_factory=lambda: { "type": "json_object" },
        metadata={"help": "Specifying the format that the model must output."}
    )
    
    ## LLM specific attributes -> Async hyperparameters
    max_retry_attempts: int = field(
        default=5,
        metadata={"help": "Max number of retry attempts for an asynchronous API calling."}
    )
    # Storage specific attributes
    force_openie_from_scratch: bool = field(
        default=False,
        metadata={"help": "If set to True, will ignore all existing openie files and rebuild them from scratch."}
    )

    # Storage specific attributes 
    force_index_from_scratch: bool = field(
        default=False,
        metadata={"help": "If set to True, will ignore all existing storage files and graph data and will rebuild from scratch."}
    )
    rerank_dspy_file_path: str = field(
        default=None,
        metadata={"help": "Path to the rerank dspy file."}
    )
    passage_node_weight: float = field(
        default=0.05,
        metadata={"help": "Multiplicative factor that modified the passage node weights in PPR."}
    )
    save_openie: bool = field(
        default=True,
        metadata={"help": "If set to True, will save the OpenIE model to disk."}
    )
    
    # Preprocessing specific attributes
    text_preprocessor_class_name: str = field(
        default="TextPreprocessor",
        metadata={"help": "Name of the text-based preprocessor to use in preprocessing."}
    )
    preprocess_encoder_name: str = field(
        default="gpt-4o",
        metadata={"help": "Name of the encoder to use in preprocessing (currently implemented specifically for doc chunking)."}
    )
    preprocess_chunk_overlap_token_size: int = field(
        default=128,
        metadata={"help": "Number of overlap tokens between neighbouring chunks."}
    )
    preprocess_chunk_max_token_size: int = field(
        default=None,
        metadata={"help": "Max number of tokens each chunk can contain. If set to None, the whole doc will treated as a single chunk."}
    )
    preprocess_chunk_func: Literal["by_token", "by_word"] = field(default='by_token')
    
    
    # Information extraction specific attributes
    information_extraction_model_name: Literal["openie_openai_gpt", ] = field(
        default="openie_openai_gpt",
        metadata={"help": "Class name indicating which information extraction model to use."}
    )
    openie_mode: Literal["offline", "online"] = field(
        default="online",
        metadata={"help": "Mode of the OpenIE model to use."}
    )
    generate_mode: Literal["offline", "online"] = field(
        default="offline",
        metadata={"help": "Mode of the generation model to use."}
    )
    skip_graph: bool = field(
        default=False,
        metadata={"help": "Whether to skip graph construction or not. Set it to be true when running vllm offline indexing for the first time."}
    )
    
    
    # Embedding specific attributes
    embedding_model_name: str = field(
        default="nvidia/NV-Embed-v2",
        metadata={"help": "Class name indicating which embedding model to use."}
    )
    embedding_use:bool = field(
        default=True,
        metadata={"help": "Whether to use the embedding model to embed the text."}
    )
    embedding_batch_size: int = field(
        default=16,
        metadata={"help": "Batch size of calling embedding model."}
    )
    embedding_return_as_normalized: bool = field(
        default=True,
        metadata={"help": "Whether to normalize encoded embeddings not."}
    )
    embedding_max_seq_len: int = field(
        default=2048,
        metadata={"help": "Max sequence length for the embedding model."}
    )
    
    
    
    # Graph construction specific attributes
    synonymy_edge_topk: int = field(
        default=2047,
        metadata={"help": "k for knn retrieval in buiding synonymy edges."}
    )
    synonymy_edge_query_batch_size: int = field(
        default=1000,
        metadata={"help": "Batch size for query embeddings for knn retrieval in buiding synonymy edges."}
    )
    synonymy_edge_key_batch_size: int = field(
        default=10000,
        metadata={"help": "Batch size for key embeddings for knn retrieval in buiding synonymy edges."}
    )
    synonymy_edge_sim_threshold: float = field(
        default=0.8,
        metadata={"help": "Similarity threshold to include candidate synonymy nodes."}
    )
    is_directed_graph: bool = field(
        default=False,
        metadata={"help": "Whether the graph is directed or not."}
    )
    
    #gcd_top_k
    gcd_top_k: int =field(
        default=5,
        metadata={"help": "The number of text at graph constraint encoding for each step"}
    )
    
    # GCD methods specific attributes
    gcd_methods: list = field(
        default_factory=lambda: ["add-relation", "relation_filter", "dynamic_search"],
        metadata={"help": "List of GCD method variants to enable (e.g., add-relation)"}
    )
    
    # Dynamic search specific attributes (only effective when dynamic_search method is enabled)
    dynamic_search_enable_top_control: bool = field(
        default=False,
        metadata={"help": "Whether to enable top control for dynamic search results"}
    )
    dynamic_search_top_type: Literal["fixed", "ratio"] = field(
        default="fixed",
        metadata={"help": "Type of top control: 'fixed' for fixed number, 'ratio' for percentage"}
    )
    dynamic_search_top_value: Union[int, float] = field(
        default=150,
        metadata={"help": "Top control value: integer for fixed number (e.g., 50), float for ratio (e.g., 0.67 for 2/3)"}
    )
    max_search_paths: Optional[int] = field(
        default=50,
        metadata={"help": "Number of Candidate Evidence Chains"}
    )
    
    # Path filter specific attributes
    enable_path_filter: bool = field(
        default=True,
        metadata={"help": "Whether to enable path filtering for GCD prediction results"}
    )
    path_filter_top_k: Optional[int] = field(
        default=None,
        metadata={"help": "Number of top paths to keep after filtering (None to keep all filtered paths)"}
    )
    
    # Path reflection analysis specific attributes
    enable_path_reflection_analysis: bool = field(
        default=True,
        metadata={"help": "Whether to enable path-passage reflection analysis after GCD prediction"}
    )
    
    # Path formatting specific attributes
    use_path_tags: bool = field(
        default=False,
        metadata={"help": "Whether to use <PATH></PATH> tags in path string formatting"}
    )
    
    # Filter model type specific attributes
    filter_model_type: Literal["llm", "graph_llm"] = field(
        default="llm",
        metadata={"help": "Choose model type for DSPyPathFilter: llm (regular LLM model) or graph_llm (graph building LLM model)"}
    )
    
    # Path reflection specific attributes
    enable_path_reflection: bool = field(
        default=True,
        metadata={"help": "Whether to enable path reflection processing, replacing passages with reflected documents"}
    )
    reflection_top_n: int = field(
        default=3,
        metadata={"help": "Number of top documents to keep directly in path reflection"}
    )
    reflection_way: Literal["full_triple", "partial_triple"] = field(
        default="full_triple",
        metadata={"help": "Path reflection way: full_triple (complete triple matching) or partial_triple (partial triple matching)"}
    )
    reflection_qa_strategy: Literal["default_qa", "gcd_qa"] = field(
        default="default_qa",
        metadata={"help": "QA strategy after path reflection: default_qa (direct QA) or gcd_qa (regenerate GCD then QA). Default is default_qa (no repetition of retrieval quality optimization as used in paper results)."}
    )
    openie_results_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to OpenIE results file for path reflection processing"}
    )
    
    # Retrieval specific attributes
    linking_top_k: int = field(
        default=30,
        metadata={"help": "The number of linked nodes at each retrieval step"}
    )
    retrieval_top_k: int = field(
        default=300,
        metadata={"help": "Retrieving k documents at each step"}
    )
    damping: float = field(
        default=0.5,
        metadata={"help": "Damping factor for ppr algorithm."}
    )
    
    
    # QA specific attributes
    max_qa_steps: int = field(
        default=3,
        metadata={"help": "For answering a single question, the max steps that we use to interleave retrieval and reasoning."}
    )
    qa_top_k: int = field(
        default=5,
        metadata={"help": "Feeding top k documents to the QA model for reading."}
    )
    qa_inference_mode: Literal["single", "batch"] = field(
        default="batch",
        metadata={"help": "Inference mode for QA: 'single' for individual calls, 'batch' for batch processing."}
    )
    max_concurrent_requests: int = field(
        default=10,
        metadata={"help": "Maximum number of concurrent requests for batch inference (only applies to API-based LLMs)."}
    )
    
    # Save dir (highest level directory)
    save_dir: str = field(
        default=None,
        metadata={"help": "Directory to save all related information. If it's given, will overwrite all default save_dir setups. If it's not given, then if we're not running specific datasets, default to `outputs`, otherwise, default to a dataset-customized output dir."}
    )
    
    # Base save dir (for files that should not be affected by output_method_name)
    base_save_dir: str = field(
        default=None,
        metadata={"help": "Base directory for files that should not be affected by output_method_name (e.g., openie_results)"}
    )
    
    
    
    # Dataset running specific attributes
    ## Dataset running specific attributes -> General
    dataset: Optional[Literal['hotpotqa', 'hotpotqa_train', 'musique', '2wikimultihopqa']] = field(
        default=None,
        metadata={"help": "Dataset to use. If specified, it means we will run specific datasets. If not specified, it means we're running freely."}
    )
    ## Dataset running specific attributes -> Graph
    graph_type: Literal[
        'dpr_only', 
        'entity', 
        'passage_entity', 'relation_aware_passage_entity',
        'passage_entity_relation', 
        'facts_and_sim_passage_node_unidirectional',
    ] = field(
        default="facts_and_sim_passage_node_unidirectional",
        metadata={"help": "Type of graph to use in the experiment."}
    )
    corpus_len: Optional[int] = field(
        default=None,
        metadata={"help": "Length of the corpus to use."}
    )
    
    
    def __post_init__(self):
        if self.save_dir is None: # If save_dir not given
            if self.dataset is None: 
                self.save_dir = os.path.abspath('outputs') # running freely, use absolute path
            else: 
                self.save_dir = os.path.abspath(os.path.join('outputs', self.dataset)) # customize your dataset's output dir here, use absolute path
        else:
            # If user provided save_dir, ensure it's an absolute path
            if not os.path.isabs(self.save_dir):
                self.save_dir = os.path.abspath(self.save_dir)
        
        # Set base_save_dir to original save_dir for files not affected by output_method_name
        if self.base_save_dir is None:
            self.base_save_dir = self.save_dir
        
        logger.debug(f"Initializing the highest level of save_dir to be {self.save_dir}")
        logger.debug(f"Initializing the base_save_dir to be {self.base_save_dir}")