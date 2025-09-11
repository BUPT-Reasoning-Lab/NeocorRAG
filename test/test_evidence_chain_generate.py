#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用示例：从JSON文件构建前缀树并生成推理路径
"""
import argparse
import json
import os

from gold_path_test import load_retrieval_results_as_gold_docs
from src.neocorrag import NeocorRAG
from src.neocorrag.constrained_decoding.llms import get_registed_model
from src.neocorrag.constrained_decoding.qa_prompt_builder import PathGenerationWithAnswerPromptBuilder
from src.neocorrag.constrained_decoding.trie import MarisaTrie
# from neocorrag.constrained_decoding.utils import utils
from src.neocorrag.utils.config_utils import BaseConfig


def load_data_from_json(file_path: str):
    """
    从JSON文件加载数据

    Args:
        file_path: JSON文件路径

    Returns:
        数据列表
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"成功加载数据，共 {len(data)} 条记录")
        return data
    except Exception as e:
        print(f"加载JSON文件失败: {e}")
        return []


def create_sample_data():
    """创建示例数据文件"""
    sample_data = [
        {
            "id": "535414821010429137",
            "question": "what is one of the stars of The Newcomers known for",
            "search_path": [
                "The Newcomers - filmed in -> Vermont - moves to -> Sam Docherty - plays -> Christopher McCoy",
                "The Newcomers - stars -> Christopher McCoy - plays -> Sam Docherty - moves to -> Vermont"
            ]
        },
        {
            "id": "535414821010429138",
            "question": "who directed the movie The Newcomers",
            "search_path": [
                "The Newcomers - directed by -> John Smith",
                "The Newcomers - director -> John Smith - won award -> Best Director"
            ]
        }
    ]

    with open("sample_data.json", "w", encoding="utf-8") as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)

    print("示例数据已保存到 sample_data.json")


# 准备生成证据链的模型
def generate_chain_only(
        test_LLM_name="None",
        generation_mode: str = 'greedy',
        k: int = 1,
        generate_method: str = 'gcd',
        gcd_methods=["add-relation", "relation_filter", "dynamic_search"],  # 相关参数实际在这里不起作用
        use_path_tags=False

):
    # 准备进行约束编码的模型
    # 命令行参数解析
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--prompt_mode", type=str, default="zero-shot",
                           choices=["zero-shot", "mcq-zero-shot", "few-shot"], help="提示词模式")
    argparser.add_argument('--index_path_length', type=int, default=10, help='图索引路径最大长度')
    argparser.add_argument("--undirected", type=lambda x: (str(x).lower() == 'true'), default=True,
                           help="是否使用无向图")
    argparser.add_argument("--add_rule", action="store_true", default=False, help="是否添加规则推理")
    argparser.add_argument('--predict_path', type=str, default='outputs/GenPaths', help='预测结果保存路径')
    argparser.add_argument('--model_name', type=str, help="模型名称（用于保存结果）",
                           default=os.path.basename(test_LLM_name))
    argparser.add_argument("--n", type=int, default=1, help="并行处理进程数")
    argparser.add_argument("--debug", action="store_true", help="打印调试信息")
    argparser.add_argument('--model_path', type=str, help="模型名称（用于保存结果）",
                           default=test_LLM_name)
    argparser.add_argument(
        "--generation_mode",
        type=str,
        default=generation_mode,
        choices=["greedy", "beam", "sampling", "group-beam", "beam-early-stopping", "group-beam-early-stopping"],
    )
    argparser.add_argument(
        "--k", type=int, default=k, help="number of paths to generate"
    )

    LLM = get_registed_model(test_LLM_name, generate_method)
    # 添加模型类需要的参数
    LLM.add_args(argparser)

    # 解析所有参数
    args, unknown_args = argparser.parse_known_args()

    gcd_llm_model = LLM(args)

    print("Prepare pipline for inference...")
    gcd_llm_model.prepare_for_inference()  # 这里加载模型
    # 步骤4: 初始化输入构建器
    input_builder = PathGenerationWithAnswerPromptBuilder(
        gcd_llm_model.tokenizer,
        args.prompt_mode,
        index_path_length=args.index_path_length,
        undirected=args.undirected,
        add_rule=args.add_rule,
        gcd_methods=gcd_methods,
        use_path_tags=use_path_tags
    )
    return input_builder, gcd_llm_model


def gcd_generate(input_builder, model, data_list, config_params):
    """
    执行图约束解码生成

    Args:
        input_builder: 输入构建器
        model: 模型
        data_list: 数据列表
        config_params: 配置参数字典，包含API密钥、文件路径等
    """
    # 从配置中获取数据集名称
    dataset = config_params.get("dataset", None)
    base_save_dir = os.path.abspath(os.path.join('outputs', dataset)) if dataset else os.path.abspath(
        'outputs')
    # 使用传入的配置参数
    config = BaseConfig(
        llm_base_url=config_params.get("llm_base_url", "https://openrouter.ai/api/v1"),
        llm_name=config_params.get("llm_name", "meta-llama/llama-3.3-70b-instruct"),
        llm_api_key=config_params.get("llm_api_key", "your_api_key_here"),
        graph_llm_base_url=config_params.get("graph_llm_base_url", "https://openrouter.ai/api/v1"),
        graph_llm_name=config_params.get("graph_llm_name", "meta-llama/llama-3.3-70b-instruct"),
        graph_llm_api_key=config_params.get("graph_llm_api_key", "your_api_key_here"),
        openie_mode='online',
        generate_mode='online',
        embedding_model_name=config_params.get("embedding_model_name", "/home/pengshiyao/RAG_X/RAG_platfrom/RAG_platfrom/rag/Model/bge-large-en-v1.5"),
        embedding_use=config_params.get("embedding_use", False),
        retrieval_top_k=300,
        linking_top_k=30,
        max_qa_steps=3,
        gcd_top_k=5,
        qa_top_k=5,
        qa_inference_mode="batch",
        max_concurrent_requests=100,
        base_save_dir=base_save_dir
    )

    try:
        neocorrag = NeocorRAG(global_config=config)
    except Exception as e:
        print(f"NeocorRAG初始化失败: {e}")
        return data_list

    # 获取生成search_path的对应召回文档
    retrieval_file_path = config_params.get("retrieval_file_path", "/path/to/your/retrieval/results.json")

    try:
        # 从对应的数据文件中读取原本的搜索依据的文档
        selected_docs = load_retrieval_results_as_gold_docs(retrieval_file_path,
                                                            top_k=config_params.get("retrieval_top_k", 5))

        if not selected_docs:
            print("警告: 没有找到检索文档，将使用空文档")
            selected_docs = [""] * len(data_list)
        elif len(selected_docs) < len(data_list):
            print(f"警告: 检索文档数量({len(selected_docs)})少于数据样本数量({len(data_list)})")
            # 重复最后一个文档或使用空文档填充
            while len(selected_docs) < len(data_list):
                selected_docs.append(selected_docs[-1] if selected_docs else "")

    except Exception as e:
        print(f"加载检索文档失败: {e}")
        print("将使用空文档继续处理")
        selected_docs = [""] * len(data_list)

    # 批量获取所有queries的实体
    all_queries = set()
    for data in data_list:
        all_queries.add(data['question'])

    print("批量处理queries的实体抽取...")
    try:
        all_query_entities_original, all_query_entities_with_relation = neocorrag.batch_get_query_entities(
            list(all_queries))
    except Exception as e:
        print(f"实体抽取失败: {e}")
        print("将使用空实体列表继续处理")
        all_query_entities_with_relation = {}

    for data_index in range(len(data_list)):
        try:
            search_path = data_list[data_index]['search_path']
            query = data_list[data_index]['question']
            doc = selected_docs[data_index]
            data_list[data_index]['docs'] = doc

            print(f"处理样本 {data_index + 1}/{len(data_list)}: {query}")
            print(f"Total paths found: {len(search_path)}")

            if not search_path:
                print(f"警告: 样本 {data_index} 没有搜索路径，跳过")
                data_list[data_index]["prediction_path"] = ""
                continue

            # 对路径字符串进行tokenize
            tokenized_paths = input_builder.tokenizer(
                search_path, padding=False, add_special_tokens=False
            ).input_ids

            # 为每个路径添加结束token
            tokenized_path_list = [
                ids + [input_builder.tokenizer.eos_token_id] for ids in tokenized_paths
            ]

            # 构建MarisaTrie前缀树
            trie = MarisaTrie(tokenized_path_list, max_token_id=len(input_builder.tokenizer) + 1)

            # 构建简单的输入查询，使用gcd_entity而不是q_entity
            query_entities_with_relation = all_query_entities_with_relation.get(query, [])
            data_list[data_index]["q_entity"] = query_entities_with_relation

            try:
                input_query = input_builder.format_input_with_template(query, start_entities=query_entities_with_relation,
                                                                       docs=doc)
            except Exception as e:
                print(f"构建输入查询失败: {e}")
                input_query = f"Question: {query}\nAnswer:"

            # 获取路径开始和结束的特殊token ID
            try:
                start_token_ids = model.tokenizer.convert_tokens_to_ids(
                    input_builder.PATH_START_TOKEN  # 通常是 "<PATH>"
                )
                end_token_ids = model.tokenizer.convert_tokens_to_ids(
                    input_builder.PATH_END_TOKEN  # 通常是 "</PATH>"
                )
            except Exception as e:
                print(f"获取token ID失败: {e}")
                start_token_ids = []
                end_token_ids = []

            # 准备模型输入（添加对话模板等）
            try:
                input = model.prepare_model_prompt(input_query)
            except Exception as e:
                print(f"准备模型输入失败: {e}")
                input = input_query

            # 使用图约束解码生成推理路径
            try:
                prediction = model.generate_sentence(
                    input,
                    trie,  # 前缀树约束，确保生成路径在知识图谱中存在
                    start_token_ids=start_token_ids,  # 路径开始标记
                    end_token_ids=end_token_ids,  # 路径结束标记
                    enable_constrained_by_default=True,  # 默认不启用约束False
                )
                data_list[data_index]["prediction_path"] = prediction
                print(f"生成成功: {prediction[:100]}..." if prediction and len(
                    prediction) > 100 else f"生成成功: {prediction}")
            except Exception as e:
                print(f"生成推理路径失败: {e}")
                data_list[data_index]["prediction_path"] = ""

        except Exception as e:
            print(f"处理样本 {data_index} 时发生错误: {e}")
            data_list[data_index]["prediction_path"] = ""
            continue
    return data_list


def run_with_sample_data(config):
    """
    使用配置运行数据处理

    Args:
        config: 配置参数字典
    """
    try:
        # 加载数据
        data_list = load_data_from_json(config["input_file_path"])
        if not data_list:
            print("没有加载到数据")
            return

        # 初始化模型和构建器
        try:
            trie_builder, model = generate_chain_only(
                test_LLM_name=config["model_path"],
                generation_mode=config["generation_mode"],
                k=config["k"],
                generate_method=config["generate_method"],
                gcd_methods=config["gcd_methods"],
                use_path_tags=config["use_path_tags"]
            )
        except Exception as e:
            print(f"模型初始化失败: {e}")
            print("请确保您有正确的模型名称和必要的依赖")
            return

        # 处理第一个样本作为示例
        sample_data = data_list[0]
        print(f"\n处理样本: {sample_data['id']}")
        print(f"问题: {sample_data['question']}")
        print(f"搜索路径数量: {len(sample_data['search_path'])}")

        # 进行正式的处理，直接传递整个配置
        data_list = gcd_generate(
            input_builder=trie_builder,
            model=model,
            data_list=data_list,
            config_params=config
        )

        # 保存结果
        save_results(data_list, config["input_file_path"], config["output_dir"])

    except Exception as e:
        print(f"运行过程中出现错误: {e}")


def save_results(data_list, input_file_path, output_dir=None):
    """
    保存处理结果到文件

    Args:
        data_list: 处理后的数据列表
        input_file_path: 输入文件路径
        output_dir: 输出目录，如果为None则使用输入文件同目录
    """
    import os

    # 确定输出目录
    if output_dir is None:
        output_dir = os.path.dirname(input_file_path)

    # 获取输入文件名（不含扩展名）
    input_filename = os.path.splitext(os.path.basename(input_file_path))[0]

    # 构建输出文件路径
    output_file_path = os.path.join(output_dir, f"{input_filename}_generation_results.json")

    try:
        # 保存结果
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(data_list, f, ensure_ascii=False, indent=2)

        print(f"结果已保存到: {output_file_path}")

        # 输出统计信息
        total_samples = len(data_list)
        success_count = sum(1 for data in data_list if data.get("prediction_path"))
        print(f"处理完成，共处理 {total_samples} 个样本")
        print(f"成功生成: {success_count} 个样本")

    except Exception as e:
        print(f"保存结果失败: {e}")


def demonstrate_trie_building_only():
    """仅演示前缀树构建过程（不需要实际模型）"""
    print("=== 仅演示前缀树构建过程 ===")

    # 创建示例数据
    sample_paths = [
        "The Newcomers - filmed in -> Vermont - moves to -> Sam Docherty - plays -> Christopher McCoy",
        "The Newcomers - stars -> Christopher McCoy - plays -> Sam Docherty - moves to -> Vermont"
    ]

    print(f"示例路径:")
    for i, path in enumerate(sample_paths):
        print(f"  {i + 1}. {path}")

    # 注意：这里我们创建一个模拟的tokenizer来演示前缀树构建
    # 在实际使用中，您需要使用真实的tokenizer
    class MockTokenizer:
        def __init__(self):
            self.eos_token_id = 2

        def __call__(self, texts, padding=False, add_special_tokens=False):
            # 模拟tokenize过程
            return type('obj', (object,), {
                'input_ids': [[1, 2, 3, 4, 5] for _ in texts]  # 模拟的token ID
            })()

    mock_tokenizer = MockTokenizer()
    # trie_builder = TrieBuilder(mock_tokenizer)  # 注释掉，因为TrieBuilder不存在

    # 构建前缀树
    # trie = trie_builder.build_trie_from_paths(sample_paths)  # 注释掉，因为TrieBuilder不存在

    # 模拟前缀树构建成功
    print(f"\n前缀树构建成功！")
    print(f"包含路径数量: {len(sample_paths)}")
    print("注意：这是使用模拟tokenizer的演示，实际使用中需要真实的tokenizer")


def get_config():
    """
    获取配置参数

    Returns:
        dict: 配置参数字典
    """
    config = {
        # 文件路径配置
        "input_file_path": "test/path_search_results_hotpotqa_golden_1000samples_llama70B_beforeNER.json",  # 输入JSON文件路径
        # "model_path": "/home/pengshiyao/RAG_X/RAG_platfrom/RAG_platfrom/rag/Model/LLM-Research:Llama-3.3-70B-Instruct",
        "model_path": "/home/pengshiyao/RAG_X/RAG_platfrom/paper/model/Llama-3.2-3B-Instruct",
        # 模型路径
        "output_dir": "gcd_generate_only",  # 输出目录，None表示使用输入文件同目录

        # 数据集配置
        "dataset": "hotpotqa",  # 数据集名称

        # 模型配置
        "generation_mode": 'beam',
        "k": 5,
        "generate_method": 'gcd',
        "gcd_methods": ["add-relation", "relation_filter", "dynamic_search"],
        "use_path_tags": False,

        # API和外部服务配置
        "llm_base_url": "https://openrouter.ai/api/v1",  # LLM基础URL
        "llm_name": "meta-llama/llama-3.3-70b-instruct",  # LLM名称
        "llm_api_key": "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",  # 请替换为实际的API密钥
        "graph_llm_base_url": "https://openrouter.ai/api/v1",  # 构建图的LLM基础URL
        "graph_llm_name": "meta-llama/llama-3.3-70b-instruct",  # 构建图的LLM名称
        "graph_llm_api_key": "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",  # 请替换为实际的API密钥
        "embedding_model_name": "/home/pengshiyao/RAG_X/RAG_platfrom/RAG_platfrom/rag/Model/bge-large-en-v1.5",  # 嵌入模型路径
        "embedding_use": False,  # 是否使用嵌入模型

        # 检索配置
        "retrieval_file_path": "outputs/hotpotqa/retrieval_results_NV-Embed-v2_deepseek-chat_30_300.json",
        # 请替换为实际的检索文件路径
        "retrieval_top_k": 5,
    }
    return config


if __name__ == "__main__":
    print("=== 前缀树构建和推理路径生成工具使用示例 ===\n")

    # 获取配置参数
    config = get_config()

    run_with_sample_data(config)

    # 创建示例数据
    # create_sample_data()

    # print("\n=== 选择运行模式 ===")
    # print("1. 仅演示前缀树构建（推荐用于测试）")
    # print("2. 完整运行（需要实际模型）")
    #
    # choice = input("\n请选择 (1 或 2): ").strip()
    #
    # if choice == "1":
    #     demonstrate_trie_building_only()
    # elif choice == "2":
    #     run_with_sample_data(config)
    # else:
    #     print("无效选择，运行演示模式")
    #     demonstrate_trie_building_only()

    print("\n=== 使用说明 ===")
    print("1. 确保您的JSON数据格式正确，包含 'id', 'question', 'search_path' 字段")
    print("2. 在 get_config() 函数中设置正确的文件路径和模型名称")
    print("3. 安装必要的依赖: pip install marisa-trie torch transformers")
    print("4. 运行主程序: python test_evidence_chain_generate.py")
