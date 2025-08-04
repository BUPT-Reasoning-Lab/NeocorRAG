import os
from typing import List
import json

# 设置基本环境变量

from src.neocorrag.NeocorRAG import NeocorRAG
from src.neocorrag.utils.misc_utils import string_to_bool, compute_mdhash_id
from src.neocorrag.utils.config_utils import BaseConfig

import argparse

# os.environ["LOG_LEVEL"] = "DEBUG"
# os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"  # 强制只使用GPU 5和6

import logging


# 用于获取数据集中的黄金标准文档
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


# 获取数据集中的标准答案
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
    parser.add_argument('--graph_llm_name', type=str, default='deepseek-chat', help='building graph`s LLM name')
    parser.add_argument('--graph_llm_base_url', type=str, default='https://api.deepseek.com/v1',
                        help='building graph`s LLM base URL')
    parser.add_argument('--graph_llm_api_key', type=str, default="sk-6a2ba7ec77e644ffa196efabfde0e2d9",
                        help='building graph`s LLM API key')
    parser.add_argument('--llm_base_url', type=str, default='https://openrouter.ai/api/v1',
                        help='the LLM base URL to generate')
    parser.add_argument('--llm_name', type=str,
                        default='/home/pengshiyao/RAG_X/RAG_platfrom/paper/model/Llama-3.2-3B-Instruct',
                        help='the LLM name to generate')  # meta-llama/llama-3.3-70b-instruct
    parser.add_argument('--llm_api_key', type=str,
                        default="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",
                        help='the LLM API key to generate')
    parser.add_argument('--embedding_name', type=str,
                        default="/home/pengshiyao/RAG_X/RAG_platfrom/RAG_platfrom/rag/Model/bge-large-en-v1.5",#'/home/pengshiyao/RAG_X/RAG_platfrom/RAG_platfrom/rag/Model/NV-Embed-v2',
                        help='embedding model name')  # /Volumes/Elements/model/bge-large-en-v1.5
    parser.add_argument('--openie_mode', choices=['online', 'offline'], default='online',
                        help="OpenIE mode, offline denotes using VLLM offline batch mode for indexing, while online denotes")
    parser.add_argument('--generate_mode', choices=['online', 'offline'], default='online',
                        help="Generate mode, offline denotes using VLLM offline mode for generation, while online denotes using API")
    parser.add_argument('--gcd_llm_name', type=str,
                        default='/home/pengshiyao/RAG_X/RAG_platfrom/paper/model/Llama-3.2-3B-Instruct',
                        help='the LLM name to gcd generate')  # meta-llama/llama-3.3-70b-instruct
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
        help="指定输出方法名称，用于创建子文件夹组织输出文件。如果未指定，将根据当前配置自动生成"
    )
    parser.add_argument(
        "--reflection_top_n", type=int, default=3,
        help="路径反射时前n个文档直接保留，默认为3"
    )
    args = parser.parse_args()

    dataset_name = args.dataset
    llm_base_url = args.llm_base_url
    llm_name= args.llm_name
    llm_api_key = args.llm_api_key
    graph_llm_base_url = args.graph_llm_base_url
    graph_llm_name = args.graph_llm_name
    graph_llm_api_key = args.graph_llm_api_key
    
    # 处理输出方法名称，创建子文件夹
    if args.output_method_name:
        method_output_dir = args.output_method_name
    else:
        # 自动生成方法名称
        method_parts = []
        method_parts.append(f"dataset_{args.dataset}")
        method_parts.append(f"gen_{args.generation_mode}_k{args.k}")
        
        method_output_dir = "_".join(method_parts)
    
    # 创建完整的输出目录路径
    base_save_dir = os.path.abspath(os.path.join('outputs', args.dataset)) if args.dataset else os.path.abspath('outputs')
    full_save_dir = os.path.join(base_save_dir, method_output_dir)
    
    # 获取对应数据集的知识库
    corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               f"reproduce/dataset/{dataset_name}_corpus.json")
    with open(corpus_path, "r") as f:
        corpus = json.load(f)
    
    # Prepare datasets and evaluation 获取对应的数据集的问句、黄金文档（supporting_facts中的）、黄金答案
    samples = json.load(
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"reproduce/dataset/{dataset_name}.json"), "r"))

    docs = [f"{doc['title']}\n{doc['text']}" for doc in corpus]

    all_queries = [s['question'] for s in samples]#[:1]
    
    gold_docs = get_gold_docs(samples, dataset_name)
    gold_answers = get_gold_answers(samples)#[:1]
    
    # 创建完整的保存目录路径
    os.makedirs(full_save_dir, exist_ok=True)
    print(f"📁 输出文件将保存到: {full_save_dir}")


    config = BaseConfig(
        llm_base_url=llm_base_url,
        llm_name=llm_name,
        llm_api_key=llm_api_key,
        graph_llm_base_url=graph_llm_base_url,
        graph_llm_name=graph_llm_name,
        graph_llm_api_key=graph_llm_api_key,
        dataset=dataset_name,
        embedding_model_name=args.embedding_name,
        save_dir=full_save_dir,  # 使用包含 output_method_name 的完整保存目录
        base_save_dir=base_save_dir,  # 设置基础保存目录，用于不受 output_method_name 影响的文件
        rerank_dspy_file_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "src/neocorrag/prompts/dspy_prompts/filter_llama3.3-70B-Instruct.json"),
        corpus_len=len(corpus),
        openie_mode=args.openie_mode,
        generate_mode=args.generate_mode,
        reflection_top_n=args.reflection_top_n
    )

    logging.basicConfig(level=logging.INFO)

    neocorrag = NeocorRAG(global_config=config)

    neocorrag.index(docs)

    # neocorrag.rag_qa(queries=all_queries, gold_docs=gold_docs, gold_answers=gold_answers,  use_saved_retrieval="retrieval_results_NV-Embed-v2_deepseek-chat_30_300.json")

    # neocorrag.rag_qa_test(queries=all_queries, gold_docs=gold_docs, gold_answers=gold_answers,  use_saved_retrieval="retrieval_results_NV-Embed-v2_deepseek-chat_30_300.json",
    #                      test_LLM=generate_model,
    #                      generate_method='default')



    neocorrag.qa_test_only(
        queries=all_queries,
        gold_docs=gold_docs,
        gold_answers=gold_answers,
        # 目前test_LLM_name仅仅用于GCD了
        test_LLM_name=args.gcd_llm_name,
        # test_LLM_name="/home/pengshiyao/RAG_X/RAG_platfrom/paper/model/Llama-3.2-3B-Instruct",#"/home/pengshiyao/RAG_X/RAG_platfrom/RAG_platfrom/rag/Model/LLM-Research:Llama-3.3-70B-Instruct",#"/home/pengshiyao/RAG_X/RAG_platfrom/paper/model/Llama-3.2-3B-Instruct",
        generate_method='gcd',  # gcd
        generation_mode=args.generation_mode,
        k=args.k
    )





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
    python main.py --dataset hotpotqa --embedding_name "/path/to/embedding/model"
    
    8. 指定OpenIE和生成模式：
    python main.py --dataset hotpotqa --openie_mode offline --generate_mode offline
    
    9. 综合示例：
    python main.py --dataset hotpotqa --generation_mode beam --k 2 --output_method_name "hotpotqa_beam_search" --reflection_top_n 3
    """
    main()
