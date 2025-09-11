# gold_path_test.py


import json
import logging
from typing import List
from src.neocorrag.NeocorRAG import NeocorRAG
from src.neocorrag.utils.config_utils import BaseConfig
def load_retrieval_results_as_gold_docs(retrieval_results_file: str, top_k: int = 5) -> List[List[str]]:
    """
    从检索结果文件中提取每个问题的前k个文档作为gold_docs

    参数:
        retrieval_results_file (str): 检索结果文件路径
        top_k (int): 每个问题提取的文档数量，默认为5

    返回:
        List[List[str]]: 每个问题对应的前k个文档列表
    """
    try:
        # 读取检索结果文件
        with open(retrieval_results_file, 'r', encoding='utf-8') as f:
            retrieval_data = json.load(f)

        # 提取retrieval_results
        retrieval_results = retrieval_data.get('retrieval_results', [])

        if not retrieval_results:
            print(f"Warning: No retrieval_results found in {retrieval_results_file}")
            return []

        # 提取每个问题的前k个文档
        gold_docs = []
        for result in retrieval_results:
            docs = result.get('docs', [])
            # 取前k个文档，如果不足k个则取全部
            top_docs = docs[:top_k]
            gold_docs.append(top_docs)

        print(f"Successfully loaded {len(gold_docs)} queries with top-{top_k} documents from {retrieval_results_file}")
        print(f"Average documents per query: {sum(len(docs) for docs in gold_docs) / len(gold_docs):.2f}")

        return gold_docs

    except FileNotFoundError:
        print(f"Error: File {retrieval_results_file} not found")
        return []
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format in {retrieval_results_file}: {e}")
        return []
    except Exception as e:
        print(f"Error loading retrieval results: {e}")
        return []

def extract_queries_from_retrieval_results(retrieval_results_file: str) -> List[str]:
    """
    从检索结果文件中提取所有问题

    参数:
        retrieval_results_file (str): 检索结果文件路径

    返回:
        List[str]: 问题列表
    """
    try:
        # 读取检索结果文件
        with open(retrieval_results_file, 'r', encoding='utf-8') as f:
            retrieval_data = json.load(f)

        # 提取retrieval_results
        retrieval_results = retrieval_data.get('retrieval_results', [])

        if not retrieval_results:
            print(f"Warning: No retrieval_results found in {retrieval_results_file}")
            return []

        # 提取所有问题
        queries = []
        for result in retrieval_results:
            question = result.get('question', '')
            if question:
                queries.append(question)

        print(f"Successfully extracted {len(queries)} queries from {retrieval_results_file}")

        return queries

    except FileNotFoundError:
        print(f"Error: File {retrieval_results_file} not found")
        return []
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format in {retrieval_results_file}: {e}")
        return []
    except Exception as e:
        print(f"Error extracting queries: {e}")
        return []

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
            assert 'paragraphs' in sample
            gold_paragraphs = []
            for item in sample['paragraphs']:
                if 'is_supporting' in item and item['is_supporting'] is False:
                    continue
                gold_paragraphs.append(item)
            gold_doc = [item['title'] + '\n' + (item['text'] if 'text' in item else item['paragraph_text']) for item in gold_paragraphs]

        gold_doc = list(set(gold_doc))
        gold_docs.append(gold_doc)
    return gold_docs

def get_gold_answers(samples):
    gold_answers = []
    for sample in samples:
        gold_ans = None
        if 'answer' in sample or 'gold_ans' in sample:
            gold_ans = sample['answer'] if 'answer' in sample else sample['gold_ans']
        elif 'reference' in sample:
            gold_ans = sample['reference']
        elif 'obj' in sample:
            gold_ans = set([sample['obj']] + [sample['possible_answers']] + [sample['o_wiki_title']] + [sample['o_aliases']])
            gold_ans = list(gold_ans)
        assert gold_ans is not None
        if isinstance(gold_ans, str):
            gold_ans = [gold_ans]
        gold_answers.append(gold_ans) 
    return gold_answers

def test_golden_path_generation():
    """测试golden path生成功能"""
    # 设置日志级别为INFO
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logger = logging.getLogger(__name__)
    
    # 配置参数
    dataset_name = "hotpotqa"
    
    # 修改基础配置，使用Deepseek API
    config = BaseConfig(
        # Deepseek API配置
        llm_base_url="https://api.deepseek.com/v1",
        llm_name="deepseek-chat",
        llm_api_key="sk-6a2ba7ec77e644ffa196efabfde0e2d9",
        
        # 其他必要配置
        dataset=dataset_name,
        save_dir="./path",
        max_new_tokens=512,
        generate_mode="online",
        qa_inference_mode="batch",
        max_concurrent_requests=100,
        embedding_use=False,
        force_index_from_scratch='false',
        force_openie_from_scratch='false'
    )
    
    try:
        # 加载数据集
        dataset_path = f"/home/zhengqianhe/rag/dataset/{dataset_name}.json"
        print(f"加载数据集: {dataset_path}")
        
        with open(dataset_path, "r") as f:
            samples = json.load(f)
            
        # 获取问题、黄金文档和答案
        all_queries = [s['question'] for s in samples]
        gold_docs = get_gold_docs(samples, dataset_name)
        gold_answers = get_gold_answers(samples)
        
        print(f"加载了 {len(all_queries)} 个问题")
        
        # 初始化NeocorRAG
        neocorrag = NeocorRAG(global_config=config)
        
        # 运行测试（使用test_mode只处理前5个样本）
        print("\n开始生成golden paths...")
        queries_solutions, save_path = neocorrag.golden_path_generation(
            queries=all_queries,
            gold_docs=gold_docs,
            gold_answers=gold_answers,
            test_mode=True
        )
        
        # 打印结果
        print(f"\n结果已保存到: {save_path}")
        print("\n生成的路径示例:")
        
        for idx, query_solution in enumerate(queries_solutions):
            print(f"\n问题 {idx + 1}: {query_solution.question}")
            print(f"标准答案: {gold_answers[idx][0]}")  # 现在可以直接用索引访问了
            print("生成的路径:")
            if hasattr(query_solution, 'reasoning_paths'):
                for path in query_solution.reasoning_paths:
                    print(f"  {path}")
            else:
                print("  未生成路径")
                
        print("\n测试完成!")
        
    except Exception as e:
        print(f"错误: {str(e)}")
        raise e

if __name__ == "__main__":
    # test_golden_path_generation()
    pass