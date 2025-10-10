import os
from typing import List
import json

# Set basic environment variables

from src.neocorrag import NeocorRAG
from src.neocorrag.utils.config_utils import BaseConfig

import argparse

# os.environ["LOG_LEVEL"] = "DEBUG"
# os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"  # Force to use only GPU 5 and 6

import logging


# Used to get gold standard documents from dataset
def get_gold_docs(samples: List, dataset_name: str = None) -> List:
    gold_docs = []
    for sample in samples:
        if 'supporting_facts' in sample:  # hotpotqa, 2wikimultihopqa
            gold_title = set([item[0] for item in sample['supporting_facts']])
            gold_title_and_content_list = [item for item in sample['context'] if item[0] in gold_title]
            if dataset_name.startswith('hotpotqa'):
                gold_doc = [item[0] + '\n' + ''.join(item[1]) for item in gold_title_and_content_list]
            else:
                gold_doc = [item[0] + '\n' + ' '.join(item[1]) for item in gold_title_and_content_list]
        elif 'contexts' in sample:
            gold_doc = [item['title'] + '\n' + item['text'] for item in sample['contexts'] if item['is_supporting']]
        else:
            assert 'paragraphs' in sample, "`paragraphs` should be in sample, or consider the setting not to evaluate retrieval"
            gold_paragraphs = []
            for item in sample['paragraphs']:
                if 'is_supporting' in item and item['is_supporting'] is False:
                    continue
                gold_paragraphs.append(item)
            gold_doc = [item['title'] + '\n' + (item['text'] if 'text' in item else item['paragraph_text']) for item in
                        gold_paragraphs]

        gold_doc = list(set(gold_doc))
        gold_docs.append(gold_doc)
    return gold_docs


# Get standard answers from dataset
def get_gold_answers(samples):
    gold_answers = []
    for sample_idx in range(len(samples)):
        gold_ans = None
        sample = samples[sample_idx]

        if 'answer' in sample or 'gold_ans' in sample:
            gold_ans = sample['answer'] if 'answer' in sample else sample['gold_ans']
        elif 'reference' in sample:
            gold_ans = sample['reference']
        elif 'obj' in sample:
            gold_ans = set(
                [sample['obj']] + [sample['possible_answers']] + [sample['o_wiki_title']] + [sample['o_aliases']])
            gold_ans = list(gold_ans)
        assert gold_ans is not None
        if isinstance(gold_ans, str):
            gold_ans = [gold_ans]
        assert isinstance(gold_ans, list)
        gold_ans = set(gold_ans)
        if 'answer_aliases' in sample:
            gold_ans.update(sample['answer_aliases'])

        gold_answers.append(gold_ans)

    return gold_answers


def main():
    parser = argparse.ArgumentParser(description="NeocorRAG retrieval and QA")
    parser.add_argument('--dataset', type=str, default='nq_rear', help='Dataset name')#hotpotqa
    parser.add_argument('--graph_llm_name', type=str, default='llama-3.3-70b-instruct', help='building graph`s LLM name')
    parser.add_argument('--graph_llm_base_url', type=str, default=None,
                        help='building graph`s LLM base URL')
    parser.add_argument('--graph_llm_api_key', type=str, default=None,
                        help='building graph`s LLM API key')
    parser.add_argument('--llm_base_url', type=str, default=None,
                        help='the LLM base URL to generate')
    parser.add_argument('--llm_name', type=str,
                        default='llama-3.2-3b-instruct',
                        help='the LLM name to generate')
    parser.add_argument('--llm_api_key', type=str,
                        default=None,
                        help='the LLM API key to generate')
    parser.add_argument('--embedding_name', type=str,
                        default="NV-Embed-v2",
                        help='embedding model name')
    parser.add_argument('--Reretrieval_embedding_name', type=str,
                        default="bge-large-en-v1.5",
                        help='embedding model name')
    parser.add_argument('--openie_mode', choices=['online', 'offline'], default='online',
                        help="OpenIE mode, offline denotes using VLLM offline batch mode for indexing, while online denotes")
    parser.add_argument('--generate_mode', choices=['online', 'offline'], default='online',
                        help="Generate mode, offline denotes using VLLM offline mode for generation, while online denotes using API")
    parser.add_argument('--Reretrieval_llm_name', type=str,
                        default='llama-3.2-3b-instruct',
                        help='the LLM name to gcd generate')
    parser.add_argument(
        "--generation_mode",
        type=str,
        default="beam",
        choices=["greedy", "beam", "sampling", "group-beam", "beam-early-stopping", "group-beam-early-stopping"],
    )
    parser.add_argument(
        "--k", type=int, default=5, help="number of paths to generate"
    )
    parser.add_argument(
        "--output_method_name", type=str, default=None,
        help="Output method name for organizing output files in subfolders. If not specified, will be auto-generated based on current configuration"
    )
    parser.add_argument(
        "--reflection_top_n", type=int, default=2,
        help="Number of top documents to keep directly in path reflection, default is 2"
    )
    parser.add_argument(
        "--reflection_qa_strategy", type=str, default="default_qa",
        choices=["default_qa", "gcd_qa"],
        help="QA strategy after path reflection: default_qa (direct QA) or gcd_qa (regenerate GCD then QA). Default is default_qa (no repetition of retrieval quality optimization as used in paper results)."
    )
    args = parser.parse_args()

    dataset_name = args.dataset
    llm_base_url = args.llm_base_url
    llm_name= args.llm_name
    llm_api_key = args.llm_api_key
    graph_llm_base_url = args.graph_llm_base_url
    graph_llm_name = args.graph_llm_name
    graph_llm_api_key = args.graph_llm_api_key
    
    # Process output method name, create subfolder
    if args.output_method_name:
        method_output_dir = args.output_method_name
    else:
        # Auto-generate method name
        method_parts = []
        method_parts.append(f"dataset_{args.dataset}")
        method_parts.append(f"gen_{args.generation_mode}_k{args.k}")
        
        method_output_dir = "_".join(method_parts)
    
    # Create complete output directory path
    base_save_dir = os.path.abspath(os.path.join('outputs', args.dataset)) if args.dataset else os.path.abspath('outputs')
    full_save_dir = os.path.join(base_save_dir, method_output_dir)
    
    # Get corresponding dataset knowledge base
    corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               f"reproduce/dataset/{dataset_name}_corpus.json")
    with open(corpus_path, "r") as f:
        corpus = json.load(f)
    
    # Prepa re datasets and evaluation - get corresponding dataset questions, gold documents (from supporting_facts), and gold answers
    samples = json.load(
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"reproduce/dataset/{dataset_name}.json"), "r"))

    docs = [f"{doc['title']}\n{doc['text']}" for doc in corpus]

    all_queries = [s['question'] for s in samples]#[:1]
    
    gold_docs = get_gold_docs(samples, dataset_name)
    gold_answers = get_gold_answers(samples)#[:1]
    
    # Create complete save directory path
    os.makedirs(full_save_dir, exist_ok=True)
    print(f"📁 Output files will be saved to: {full_save_dir}")


    config = BaseConfig(
        llm_base_url=llm_base_url,
        llm_name=llm_name,
        llm_api_key=llm_api_key,
        graph_llm_base_url=graph_llm_base_url,
        graph_llm_name=graph_llm_name,
        graph_llm_api_key=graph_llm_api_key,
        dataset=dataset_name,
        embedding_model_name=args.embedding_name,
        save_dir=full_save_dir,  # Use complete save directory including output_method_name
        base_save_dir=base_save_dir,  # Set base save directory for files not affected by output_method_name
        rerank_dspy_file_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "src/neocorrag/prompts/dspy_prompts/filter_llama3.3-70B-Instruct.json"),
        corpus_len=len(corpus),
        openie_mode=args.openie_mode,
        generate_mode=args.generate_mode,
        reflection_top_n=args.reflection_top_n,
        reflection_qa_strategy=args.reflection_qa_strategy,
        max_search_paths=args.max_search_paths
    )

    logging.basicConfig(level=logging.INFO)

    neocorrag = NeocorRAG(global_config=config)

    neocorrag.index(docs)

    neocorrag.rag_qa_Reretrieval( queries=all_queries,
        gold_docs=gold_docs,
        gold_answers=gold_answers,
        Reretrieval_embedding=args.Reretrieval_embedding_name,
        Reretrieval_LLM_name=args.Reretrieval_llm_name,
        generation_mode=args.generation_mode,
        k=args.k)




if __name__ == "__main__":
    """
    使用示例：
    
    1. 基本使用（使用默认配置）：
    python main.py
    
    2. 指定数据集：
    python main.py --dataset hotpotqa
    
    3. 指定生成模式和路径数量：
    python main.py --dataset hotpotqa --generation_mode beam --k 3
    
    4. 指定输出方法名：
    python main.py --dataset hotpotqa --output_method_name "experiment_v1_beam_search"
    
    5. 指定反射Top-N：
    python main.py --dataset hotpotqa --reflection_top_n 5
    
    6. 指定模型配置：
    python main.py --dataset hotpotqa --llm_name "meta-llama/llama-3.3-70b-instruct" --graph_llm_name "gpt-4"
    
    7. 指定嵌入模型：
    python main.py --dataset hotpotqa --embedding_name "/path/to/embedding/model" --Reretrieval_embedding_name "bge-large-en-v1.5"
    
    8. 指定OpenIE和生成模式：
    python main.py --dataset hotpotqa --openie_mode offline --generate_mode offline
    
    9. 综合示例：
    python main.py --dataset hotpotqa --generation_mode beam --k 2 --output_method_name "hotpotqa_beam_search" --reflection_top_n 3 --Reretrieval_embedding_name "bge-large-en-v1.5"
    """
    main()
