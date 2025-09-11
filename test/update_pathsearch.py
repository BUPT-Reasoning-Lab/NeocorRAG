import json
import os
from typing import List

import numpy as np
from tqdm import tqdm
import src.neocorrag.constrained_decoding.utils as utils
from gold_path_test import get_gold_docs, get_gold_answers,load_retrieval_results_as_gold_docs

from src.neocorrag.utils.misc_utils import QuerySolution, compute_mdhash_id
from src.neocorrag import NeocorRAG
from src.neocorrag.embedding_model import _get_embedding_model_class
from src.neocorrag.constrained_decoding.qa_prompt_builder import PathGenerationWithAnswerPromptBuilder
from src.neocorrag.utils.config_utils import BaseConfig
import logging

logger = logging.getLogger(__name__)


# 本函数用于接受数据，进行path粗粒度搜索的测试
def path_search_test(queries: List[str],
                     gold_docs: List[List[str]] = None,
                     config=BaseConfig(),
                     save_results=True,
                     output_file_path=None
                     ):
    neocorrag = NeocorRAG(global_config=config)

    # 将查询转换为QuerySolution对象，这里的黄金文档实际是实际召回的文档
    queries_solutions = []
    for idx, query in enumerate(queries):
        if gold_docs and idx < len(gold_docs):
            docs = gold_docs[idx]
            # 为每个文档分配一个默认分数
            doc_scores = np.ones(len(docs))
        else:
            docs = []
            doc_scores = np.array([])

        query_solution = QuerySolution(
            question=query,
            docs=docs,
            doc_scores=doc_scores
        )
        queries_solutions.append(query_solution)

    # 进行对应的路径搜索
    # 1.初始化 模型
    test_embedding_model_name = config.embedding_model_name
    logger.info(f"Initializing embedding model for GCD: {test_embedding_model_name}")
    embedding_model = _get_embedding_model_class(
        embedding_model_name=test_embedding_model_name)(global_config=BaseConfig(),
                                                        embedding_model_name=test_embedding_model_name)
    neocorrag.embedding_model = embedding_model

    # 2.初始化数据
    # 批量处理优化：预先收集所有需要处理的passages和queries
    logger.info("开始批量收集和处理数据...")

    # 收集所有唯一的passages和queries
    all_passages = set()
    all_queries = set()
    query_to_passages = {}  # 记录每个query对应的passages

    for query_idx, query_solution in enumerate(queries_solutions):
        retrieved_passages = query_solution.docs[:config.gcd_top_k]
        all_passages.update(retrieved_passages)
        all_queries.add(query_solution.question)
        query_to_passages[query_solution.question] = retrieved_passages

    logger.info(f"收集到 {len(all_passages)} 个唯一passages，{len(all_queries)} 个唯一queries")

    # 批量获取所有passages的三元组
    logger.info("批量处理passages的三元组抽取...")
    all_passage_triples = neocorrag.batch_get_passage_triples(list(all_passages), re_extract_existing=True)

    # 如果启用动态搜索，则处理三元组向量化
    triple_embeddings_cache = None
    if "dynamic_search" in config.gcd_methods:
        logger.info("启用动态搜索方法，开始处理三元组向量化...")
        triple_embeddings_cache = neocorrag.process_triples_embedding(all_passage_triples, neocorrag.embedding_model)

    # 批量获取所有queries的实体
    logger.info("批量处理queries的实体抽取...")
    all_query_entities_original, all_query_entities_with_relation = neocorrag.batch_get_query_entities(
        list(all_queries), re_extract_existing=True)

    # 3.进行path搜索
    # 使用原有的单个处理模式
    logger.info("使用GCD单个处理模式")
    all_gcd_results = []

    for query_idx, query_solution in tqdm(enumerate(queries_solutions), desc="Processing GCD predictions"):
        retrieved_passages = query_solution.docs[:config.gcd_top_k]
        query_gcd_results = []
        passage_triples = []

        # 从批量结果中获取当前query对应的数据
        for passage in retrieved_passages:
            passage_hash = compute_mdhash_id(passage, prefix="chunk-")
            if passage_hash in all_passage_triples:
                passage_triples.extend(all_passage_triples[passage_hash])

        # 获取当前query的实体
        query_entities_original = all_query_entities_original.get(query_solution.question, [])
        query_entities_with_relation = all_query_entities_with_relation.get(query_solution.question, [])
        logger.info(f"query_entities_original: {query_entities_original}")
        logger.info(f"query_entities_with_relation: {query_entities_with_relation}")

        # 构建data
        data = {
            "id": f"{hash(query_solution.question)}",
            "question": query_solution.question,
            "docs": retrieved_passages,
            "q_entity": query_entities_with_relation,  # 带relation的entities用于图搜索
            "gcd_entity": query_entities_original,  # 原始entities用于最终生成
            "graph": passage_triples,
            "choices": []
        }

        # TODO 这里调用gcd_prediction中的search部分
        # 步骤4: 初始化输入构建器
        input_builder = PathGenerationWithAnswerPromptBuilder(
            None,
            use_path_tags=False,
            gcd_methods=config.gcd_methods,
            undirected=True,
            index_path_length=10  # 图索引路径最大长度
        )

        # 如果启用动态搜索，传递额外的参数
        if "dynamic_search" in config.gcd_methods:
            # 优化：只传入当前查询相关的三元组嵌入，而不是整个缓存
            current_triple_embeddings_cache = {}
            if triple_embeddings_cache is not None:
                # 从passage_triples中收集当前查询的所有三元组
                for triple in passage_triples:
                    if isinstance(triple, (list, tuple)) and len(triple) >= 3:
                        triple_key = (triple[0], triple[1], triple[2])
                        if triple_key in triple_embeddings_cache:
                            current_triple_embeddings_cache[triple_key] = triple_embeddings_cache[triple_key]

            logger.debug(f"当前查询传递 {len(current_triple_embeddings_cache)} 个三元组嵌入，"
                         f"总缓存大小 {len(triple_embeddings_cache) if triple_embeddings_cache else 0}")

            result = gcd_search(input_builder, data, embedding_model,
                                fact_embedding_store=neocorrag.fact_embedding_store,
                                enable_dynamic_search=True,
                                triple_embeddings_cache=current_triple_embeddings_cache,
                                enable_top_control=neocorrag.global_config.dynamic_search_enable_top_control,
                                top_type=neocorrag.global_config.dynamic_search_top_type,
                                top_value=neocorrag.global_config.dynamic_search_top_value)
        else:
            result = gcd_search(input_builder, data, embedding_model)

        # 将结果添加到总结果列表中
        all_gcd_results.append(result)

        # 打印当前结果
        print(f"问题 {query_idx + 1}: {result}")

    # 保存结果到JSON文件
    if save_results and output_file_path:
        try:
            # 确保目录存在
            output_dir = os.path.dirname(output_file_path)
            print(f"尝试创建目录: {output_dir}")
            os.makedirs(output_dir, exist_ok=True)
            print(f"目录创建成功: {output_dir}")

            # 保存文件
            print(f"尝试保存文件: {output_file_path}")
            with open(output_file_path, 'w', encoding='utf-8') as f:
                json.dump(all_gcd_results, f, ensure_ascii=False, indent=2)

            # 验证文件是否真的被创建
            if os.path.exists(output_file_path):
                file_size = os.path.getsize(output_file_path)
                print(f"文件保存成功: {output_file_path}")
                print(f"文件大小: {file_size} 字节")
                logger.info(f"结果已保存到: {output_file_path}")
            else:
                print(f"警告：文件保存后未找到: {output_file_path}")
                logger.warning(f"文件保存后未找到: {output_file_path}")

        except Exception as e:
            print(f"保存文件时出错: {e}")
            logger.error(f"保存文件时出错: {e}")
            # 尝试保存到当前目录作为备用
            backup_path = f"backup_path_search_results_{len(all_gcd_results)}samples.json"
            try:
                with open(backup_path, 'w', encoding='utf-8') as f:
                    json.dump(all_gcd_results, f, ensure_ascii=False, indent=2)
                print(f"结果已保存到备用位置: {backup_path}")
                logger.info(f"结果已保存到备用位置: {backup_path}")
            except Exception as backup_e:
                print(f"备用保存也失败: {backup_e}")
                logger.error(f"备用保存也失败: {backup_e}")

    return all_gcd_results


def get_graph_index_with_dynamic_search(input_builder, question_dict, query, embedding_model, fact_embedding_store,
                                        all_entities=None, top_k=1, max_length=5, triple_embeddings_cache=None,
                                        enable_top_control=True, top_type="fixed", top_value=50):
    """
    使用动态搜索方法找到所有与实体相关的路径

    Args:
        question_dict: 问题数据字典
        query: 查询文本
        embedding_model: 嵌入模型
        fact_embedding_store: 事实嵌入存储
        all_entities: 所有问题中的实体列表
        top_k: 为每个实体找到相似度最高的前k个图节点
        max_length: 最大路径长度
        triple_embeddings_cache: 三元组嵌入缓存字典
        enable_top_control: 是否启用Top控制，默认True
        top_type: Top控制类型，'fixed'为固定数量，'ratio'为比例，默认'fixed'
        top_value: Top控制值，整数表示固定数量，浮点数表示比例，默认50

    Returns:
        MarisaTrie对象，包含所有有效路径的前缀树
    """
    # 如果没有提供all_entities，则从question_dict中提取
    if all_entities is None:
        all_entities = question_dict.get("q_entity", [])

    # 尝试加载预构建的索引
    if "paths" in question_dict:
        paths_list = question_dict["paths"]
    else:
        # 构建知识图谱
        g = utils.build_graph(question_dict["graph"], input_builder.undirected)

        # 步骤1：实体到图节点的关联
        expanded_entities, expanded_relations = utils.find_similar_nodes_for_entities(
            g, all_entities, embedding_model, top_k
        )

        print(f"Original entities and relations: {all_entities}")
        print(f"Expanded entities: {expanded_entities}")
        print(f"Expanded relations: {expanded_relations}")

        # 步骤2：使用动态搜索方法
        enable_dynamic_search = "dynamic_search" in input_builder.gcd_methods

        if enable_dynamic_search:
            logger.info("使用动态搜索路径方法")
            paths_list = utils.dfs_dynamic_search(
                graph=g,
                entity_list=expanded_entities,
                query=query,
                embedding_model=embedding_model,
                fact_embedding_store=fact_embedding_store,
                relation_list=expanded_relations,
                max_length=max_length,
                triple_embeddings_cache=triple_embeddings_cache,
                enable_top_control=enable_top_control,
                top_type=top_type,
                top_value=top_value
            )
        else:
            # 降级到默认方法
            enable_relation_filter = "relation_filter" in input_builder.gcd_methods
            paths_list = utils.dfs_all_paths(g, expanded_entities, relation_list=expanded_relations,
                                             max_length=max_length, enable_relation_filter=enable_relation_filter)

    # TODO 去重路径
    unique_paths = []
    seen_paths = set()
    for path in paths_list:
        path_str = utils.path_to_string(path, use_path_tags=input_builder.use_path_tags)
        if path_str not in seen_paths:
            unique_paths.append(path)
            seen_paths.add(path_str)

    print(f"Total paths found: {len(paths_list)}")
    print(f"Unique paths after deduplication: {len(unique_paths)}")

    # 将路径转换为字符串格式
    paths_list_str = [utils.path_to_string(p, use_path_tags=input_builder.use_path_tags) for p in unique_paths]
    return paths_list_str


def process_input(input_builder, question_dict, embedding_model=None, top_k=1, max_length=5):
    """
       使用新的dfs_all_paths函数，找到所有与实体相关的路径

       Args:
           question_dict: 问题数据字典
           all_entities: 所有问题中的实体列表
           embedding_model: 嵌入模型，用于计算相似度
           top_k: 为每个实体找到相似度最高的前k个图节点
           max_length: 最大路径长度，如果为None则不限制长度

       Returns:
           paths_list_str list
       """
    question = question_dict["question"]
    docs = question_dict.get("docs", [])

    # 如果没有提供all_entities，则从question_dict中提取
    all_entities = question_dict.get("q_entity", [])

    # 尝试加载预构建的索引
    if "paths" in question_dict:
        paths_list = question_dict["paths"]
    else:
        # 构建知识图谱 TODO 现在无向图 但是后续可能修改有向图的消融
        g = utils.build_graph(question_dict["graph"], input_builder.undirected)

        # 步骤1：实体到图节点的关联
        expanded_entities, expanded_relations = utils.find_similar_nodes_for_entities(
            g, all_entities, embedding_model, top_k
        )

        print(f"Original entities and relations: {all_entities}")
        print(f"Expanded entities: {expanded_entities}")
        print(f"Expanded relations: {expanded_relations}")

        # 步骤2：使用新的dfs_all_paths函数找到所有相关路径
        # 检查是否启用关系过滤
        enable_relation_filter = "relation_filter" in input_builder.gcd_methods
        # 检查是否启用动态搜索
        enable_dynamic_search = "dynamic_search" in input_builder.gcd_methods

        if enable_dynamic_search:
            # 使用动态搜索方法
            logger.info("启用动态搜索路径方法")
            # 需要传递查询、嵌入模型和fact_embedding_store
            # 这些参数需要从外部传入，暂时使用默认的dfs_all_paths
            # 在实际调用时会在NeocorRAG中处理
            paths_list = utils.dfs_all_paths(g, expanded_entities, relation_list=expanded_relations,
                                             max_length=max_length, enable_relation_filter=enable_relation_filter)
        elif input_builder.add_rule:
            # 如果启用规则推理，先应用规则，然后使用dfs_all_paths
            rules = question_dict.get('predicted_paths', [])
            if len(rules) > 0:
                paths_list = input_builder.apply_rules(g, rules, expanded_entities)
            else:
                # 如果没有规则，直接使用dfs_all_paths
                paths_list = utils.dfs_all_paths(g, expanded_entities, relation_list=expanded_relations,
                                                 max_length=max_length, enable_relation_filter=enable_relation_filter)
        else:
            # 直接使用dfs_all_paths找到所有相关路径
            paths_list = utils.dfs_all_paths(g, expanded_entities, relation_list=expanded_relations,
                                             max_length=max_length, enable_relation_filter=enable_relation_filter)

    # TODO 去重路径,是否有意义
    unique_paths = []
    seen_paths = set()
    for path in paths_list:
        path_str = utils.path_to_string(path, use_path_tags=input_builder.use_path_tags)
        if path_str not in seen_paths:
            unique_paths.append(path)
            seen_paths.add(path_str)

    print(f"Total paths found: {len(paths_list)}")
    print(f"Unique paths after deduplication: {len(unique_paths)}")

    # 将路径转换为字符串格式
    paths_list_str = [utils.path_to_string(p, use_path_tags=input_builder.use_path_tags) for p in unique_paths]
    return paths_list_str


def gcd_search(input_builder, data, embedding_model=None, fact_embedding_store=None, enable_dynamic_search=False,
               triple_embeddings_cache=None, enable_top_control=True, top_type="fixed", top_value=50):
    """
    核心预测函数：在当前文档构成的子图中进行候选证据链的搜索

    Args:
        data: 单个问题数据样本
        embedding_model: 嵌入模型
        fact_embedding_store: 事实嵌入存储
        enable_dynamic_search: 是否启用动态搜索
        triple_embeddings_cache: 三元组嵌入缓存字典
        enable_top_control: 是否启用Top控制，默认True
        top_type: Top控制类型，'fixed'为固定数量，'ratio'为比例，默认'fixed'
        top_value: Top控制值，整数表示固定数量，浮点数表示比例，默认50

    Returns:
        预测结果字典或None
    """
    question = data["question"]
    # answer = data["answer"]
    id = data["id"]

    # 步骤1: 构建输入查询、真实路径和前缀树约束
    if enable_dynamic_search and embedding_model is not None and fact_embedding_store is not None:
        # 使用动态搜索方法
        logger.info(f"为问题 {id} 使用动态搜索方法")
        paths = get_graph_index_with_dynamic_search(
            input_builder,
            data,
            question,
            embedding_model,
            fact_embedding_store,
            triple_embeddings_cache=triple_embeddings_cache,
            enable_top_control=enable_top_control,
            top_type=top_type,
            top_value=top_value
        )

    else:
        paths = process_input(input_builder, data, embedding_model=embedding_model)

    if paths is None:
        # TODO 修改为使用直接生成的方式
        logger.warning(f"问题 {id} 没有找到有效路径")
        return {
            "id": id,
            "question": question,
            "search_path": "",  #
        }  # 如果没有有效路径，
    else:
        return {
            "id": id,
            "question": question,
            "search_path": paths,  # 搜索的潜在推理路径
        }


def prepare_search(dataset_name, save_dir, docs_type="golden", question_filter=None):
    """
    准备搜索数据并进行路径搜索测试

    Args:
        dataset_name: 数据集名称
        save_dir: 保存目录
        docs_type: 文档类型，"golden"表示黄金文档，"retrieval"表示检索文档
        question_filter: 问题过滤器，可以是问题列表或问题ID列表，None表示处理所有样本
    """
    # 检查当前工作目录和保存路径
    current_dir = os.getcwd()
    print(f"当前工作目录: {current_dir}")
    print(f"目标保存目录: {save_dir}")

    # 检查保存目录的绝对路径
    if not os.path.isabs(save_dir):
        abs_save_dir = os.path.join(current_dir, save_dir)
        print(f"绝对保存路径: {abs_save_dir}")
    else:
        abs_save_dir = save_dir
        print(f"绝对保存路径: {abs_save_dir}")

    # 检查目录是否存在，如果不存在则尝试创建
    if not os.path.exists(abs_save_dir):
        print(f"保存目录不存在，尝试创建: {abs_save_dir}")
        try:
            os.makedirs(abs_save_dir, exist_ok=True)
            print(f"目录创建成功: {abs_save_dir}")
        except Exception as e:
            print(f"创建目录失败: {e}")
            # 使用当前目录作为备用
            abs_save_dir = current_dir
            print(f"使用备用目录: {abs_save_dir}")
    else:
        print(f"保存目录已存在: {abs_save_dir}")
        # 检查写入权限
        if os.access(abs_save_dir, os.W_OK):
            print("目录具有写入权限")
        else:
            print("警告：目录没有写入权限")

    # 初始化参数和数据
    print("=== 从检索结果文件中提取文档 ===")
    retrieval_file_path = "/Users/pppsy/code/python/NeocorRAG/outputs/hotpotqa/retrieval_results_NV-Embed-v2_deepseek-chat_30_300.json"

    gold_docs_from_retrieval = load_retrieval_results_as_gold_docs(retrieval_file_path, top_k=5)

    # Prepare datasets and evaluation 获取对应的数据集的问句、黄金文档（supporting_facts中的）、黄金答案
    samples = json.load(
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"reproduce/dataset/{dataset_name}.json"), "r"))

    # 根据问题过滤器筛选样本
    if question_filter:
        if isinstance(question_filter, list):
            if len(question_filter) > 0:
                # 如果提供的是问题文本列表
                if isinstance(question_filter[0], str):
                    # 按问题文本过滤
                    filtered_samples = []
                    for sample in samples:
                        if sample['question'] in question_filter:
                            filtered_samples.append(sample)
                    samples = filtered_samples
                    print(f"根据问题列表过滤，处理 {len(samples)} 个样本")
                else:
                    # 如果提供的是问题ID列表
                    filtered_samples = []
                    for sample in samples:
                        if sample.get('_id') in question_filter or str(sample.get('_id')) in [str(qid) for qid in
                                                                                              question_filter]:
                            filtered_samples.append(sample)
                    samples = filtered_samples
                    print(f"根据问题ID列表过滤，处理 {len(samples)} 个样本")
            else:
                print("问题过滤器列表为空，处理所有样本")
        else:
            print("问题过滤器格式错误，处理所有样本")
    else:
        print("未设置问题过滤器，处理所有样本")

    all_queries = [s['question'] for s in samples]

    gold_docs = get_gold_docs(samples, dataset_name)
    gold_answers = get_gold_answers(samples)
    assert len(all_queries) == len(gold_docs) == len(
        gold_answers), "Length of queries, gold_docs, and gold_answers should be the same."

    config = BaseConfig(
        llm_base_url='https://openrouter.ai/api/v1',
        llm_name='meta-llama/llama-3.3-70b-instruct',
        llm_api_key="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",
        graph_llm_base_url='https://openrouter.ai/api/v1',
        graph_llm_name='meta-llama/llama-3.3-70b-instruct',
        graph_llm_api_key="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",
        # graph_llm_base_url='https://api.deepseek.com/v1',
        # graph_llm_name='deepseek-chat',
        # graph_llm_api_key="sk-6a2ba7ec77e644ffa196efabfde0e2d9",
        openie_mode='online',
        generate_mode='online',
        dataset=dataset_name,
        embedding_model_name="/Users/pppsy/Desktop/bge-large-en-v1.5",
        save_dir=save_dir,  # 使用包含 output_method_name 的完整保存目录
        retrieval_top_k=300,
        linking_top_k=30,
        max_qa_steps=3,
        gcd_top_k=5,  # 用于决定约束编码的时候取前多少
        qa_top_k=5,
        qa_inference_mode="batch",  # "single",#"batch",  # 使用批量推理模式
        max_concurrent_requests=100,  # 最大并发请求数
        graph_type="facts_and_sim_passage_node_unidirectional",
        embedding_batch_size=8,
        max_new_tokens=None,
        gcd_methods=["add-relation", "relation_filter", "dynamic_search"]
    )
    # 根据文档类型选择对应的文档
    if docs_type == "golden":
        selected_docs = gold_docs
        print("使用黄金文档进行路径搜索")
    else:
        selected_docs = gold_docs_from_retrieval
        print("使用检索文档进行路径搜索")

    # 确保queries和docs的对应关系
    if len(selected_docs) < len(all_queries):
        print(f"警告：检索文档数量({len(selected_docs)})少于问题数量({len(all_queries)})")
        # 截取对应数量的queries
        all_queries = all_queries[:len(selected_docs)]
        gold_answers = gold_answers[:len(selected_docs)]
        print(f"调整后处理 {len(all_queries)} 个问题")
    elif len(selected_docs) > len(all_queries):
        print(f"警告：检索文档数量({len(selected_docs)})多于问题数量({len(all_queries)})")
        # 截取对应数量的docs
        selected_docs = selected_docs[:len(all_queries)]
        print(f"调整后使用 {len(selected_docs)} 个文档")

    # 构建输出文件路径
    output_filename = f"path_search_results_{dataset_name}_{docs_type}_{len(all_queries)}samples.json"
    output_file_path = os.path.join(abs_save_dir, output_filename)

    print(f"准备保存结果到: {output_file_path}")
    print(f"保存目录: {abs_save_dir}")
    print(f"文件名: {output_filename}")

    # 调用路径搜索测试函数
    results = path_search_test(
        queries=all_queries,
        gold_docs=selected_docs,
        config=config,
        save_results=True,
        output_file_path=output_file_path
    )

    print(f"路径搜索完成，共处理 {len(results)} 个问题")
    print(f"结果已保存到: {output_file_path}")

    # 再次验证文件是否存在
    if os.path.exists(output_file_path):
        file_size = os.path.getsize(output_file_path)
        print(f"确认文件存在: {output_file_path}")
        print(f"文件大小: {file_size} 字节")
    else:
        print(f"警告：文件不存在: {output_file_path}")
        # 检查目录是否存在
        if os.path.exists(save_dir):
            print(f"目录存在: {save_dir}")
            print(f"目录内容: {os.listdir(save_dir)}")
        else:
            print(f"目录不存在: {save_dir}")

    return results


if __name__ == "__main__":
    # 示例1：根据问题列表过滤，只处理特定问题
    # 您可以在这里添加您想要处理的具体问题
    # specific_questions = [
    #     # 添加您想要处理的具体问题文本
    #     # 例如：
    #     # "Which team did Lionel Messi play for before joining Paris Saint-Germain?",
    #     # "What is the capital of Australia?",
    #     "what is one of the stars of The Newcomers known for"
    # ]

    # 示例2：根据问题ID列表过滤（如果数据集有ID字段）
    # specific_question_ids = ["5a8b57f25542995d1e6f1371", "5a8b57f25542995d1e6f1372"]

    # 示例3：处理所有样本
    # specific_questions = None

    # 如果specific_questions为空列表，则处理所有样本
    # if not specific_questions:
    #     print("问题列表为空，将处理所有样本")
    #     question_filter = None
    # else:
    #     question_filter = specific_questions
    #     print(f"将处理以下 {len(specific_questions)} 个特定问题:")
    #     for i, q in enumerate(specific_questions, 1):
    #         print(f"  {i}. {q}")

    results = prepare_search(
        dataset_name="hotpotqa",
        save_dir="outputs/search_path/hotpotqa/",
        docs_type="golden",  # 或 "retrieval"
        question_filter=None
        # ["Sparking the Marian civil war, who helped the recently abdicated queen to escape her imprisonment?"],
        # ["Sparking the Marian civil war, who helped the recently abdicated queen to escape her imprisonment?"],#None,#question_filter  # 设置为None处理所有样本
    )

    print(f"处理完成，返回结果数量: {len(results) if results else 0}")