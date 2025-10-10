import argparse
import json
import os
from dataclasses import asdict
from datetime import datetime
from typing import List, Set, Dict, Tuple

from tqdm import tqdm
import igraph as ig
from collections import defaultdict


from .constrained_decoding.constrained_generate_api import Reretrieval_prediction
from .constrained_decoding.llms import BaseLanguageModel, get_registed_model
from .constrained_decoding.qa_prompt_builder import PathGenerationWithAnswerPromptBuilder
from .llm import _get_llm_class, BaseLLM
from .embedding_model import _get_embedding_model_class, BaseEmbeddingModel
from .embedding_store import EmbeddingStore
from .information_extraction import OpenIE
from .information_extraction.openie_vllm_offline import VLLMOfflineOpenIE
from .evaluation.retrieval_eval import RetrievalRecall
from .evaluation.qa_eval import QAExactMatch, QAF1Score
from .llm.vllm_offline import VLLMOffline
from .prompts.linking import get_query_instruction
from .prompts.prompt_template_manager import PromptTemplateManager
from src.neocorrag.utils.rerank import  DSPyPathFilter
from src.neocorrag.utils.rerank_filter import DSPyFilter
from .utils.misc_utils import *
from .utils.embed_utils import retrieve_knn
# from .utils.typing import Triple
from .utils.config_utils import BaseConfig
# from .utils.llm_utils import TextChatMessage

logger = logging.getLogger(__name__)

class NeocorRAG:
    """
    NeocorRAG类 - 一个基于检索增强生成的问答系统
    实现了文档索引、检索和问答的完整流程
    """

    def __init__(self, global_config=None,
                 save_dir=None,
                 llm_model_name=None,
                 llm_base_url=None,
                 llm_api_key=None,
                 embedding_model_name=None,
                 embedding_base_url=None,
                 embedding_api_key=None,
                 ):
        """
        初始化NeocorRAG实例及其相关组件

        属性:
            global_config (BaseConfig): 实例的全局配置设置。如果未提供值，则使用BaseConfig的实例
            saving_dir (str): 存储特定NeocorRAG实例的目录。如果未提供值，默认为`outputs`
            llm_model (BaseLLM): 基于全局配置设置用于处理的语言模型
            openie (Union[OpenIE, VLLMOfflineOpenIE]): 根据全局设置配置的开放信息抽取模块，可以是在线或离线模式
            graph: 由`initialize_graph`方法初始化的图实例
            embedding_model (BaseEmbeddingModel): 与当前配置关联的嵌入模型
            chunk_embedding_store (EmbeddingStore): 处理文本块嵌入的嵌入存储
            entity_embedding_store (EmbeddingStore): 处理实体嵌入的嵌入存储
            fact_embedding_store (EmbeddingStore): 处理事实嵌入的嵌入存储
            prompt_template_manager (PromptTemplateManager): 处理提示模板和角色映射的管理器
            openie_results_path (str): 基于数据集和全局配置中的LLM名称存储开放信息抽取结果的文件路径
            rerank_filter (Optional[DSPyFilter]): 当在全局配置中指定重排序文件路径时，负责重排序信息的过滤器
            ready_to_retrieve (bool): 指示系统是否准备好进行检索操作的标志

        参数:
            global_config: 全局配置对象。默认为None，导致初始化新的BaseConfig对象
            working_dir: 存储工作文件的目录。默认为None，基于类名和时间戳构建默认目录
            llm_model_name: LLM模型名称，可以直接插入或通过配置文件插入
            embedding_model_name: 嵌入模型名称，可以直接插入或通过配置文件插入
            llm_base_url: 已部署LLM模型的URL，可以直接插入或通过配置文件插入
        """
        # 初始化全局配置
        if global_config is None:
            self.global_config = BaseConfig()
        else:
            self.global_config = global_config
        # 覆盖配置参数（如果指定）
        #Overwriting Configuration if Specified
        if save_dir is not None:
            self.global_config.save_dir = save_dir

        if llm_model_name is not None:
            self.global_config.llm_name = llm_model_name

        if embedding_model_name is not None:
            self.global_config.embedding_model_name = embedding_model_name

        if llm_base_url is not None:
            self.global_config.llm_base_url = llm_base_url

        if llm_api_key is not None:
            self.global_config.llm_api_key = llm_api_key

        if embedding_api_key is not None:
            self.global_config.embedding_api_key = embedding_api_key

        if embedding_base_url is not None:
            self.global_config.embedding_base_url = embedding_base_url

        _print_config = ",\n  ".join([f"{k} = {v}" for k, v in asdict(self.global_config).items()])
        logger.debug(f"NeocorRAG init with config:\n  {_print_config}\n")

        #LLM and embedding model specific working directories are created under every specified saving directories
        graph_llm_label = self.global_config.graph_llm_name.replace("/", "_")
        embedding_label = self.global_config.embedding_model_name.replace("/", "_")
        self.working_dir = os.path.join(self.global_config.base_save_dir, f"{graph_llm_label}_{embedding_label}")

        if not os.path.exists(self.working_dir):
            logger.info(f"Creating working directory: {self.working_dir}")
            os.makedirs(self.working_dir, exist_ok=True)

        # TODO 初始化语言模型，使用的最后生成的模型
        self.llm_model: BaseLLM = _get_llm_class(self.global_config)
        self.Reretrieval_llm_model :BaseLanguageModel

        # 创建专门用于图构建的配置
        graph_config = BaseConfig()
        graph_config.llm_name = self.global_config.graph_llm_name
        graph_config.llm_base_url = self.global_config.graph_llm_base_url
        graph_config.llm_api_key = self.global_config.graph_llm_api_key
        graph_config.save_dir = self.global_config.save_dir

        # 检查是否可以使用同一个模型实例（都是本地加载且路径相同且API key相同）
        use_same_model = (self.global_config.openie_mode == 'offline' and
                         self.global_config.generate_mode == 'offline' and
                         self.global_config.graph_llm_name == self.global_config.llm_name)

        # 初始化OpenIE（开放信息抽取）模块，使用图构建的LLM
        if self.global_config.openie_mode == 'online':
            self.graph_llm_model = _get_llm_class(graph_config)
            self.openie = OpenIE(llm_model=self.graph_llm_model)
        elif self.global_config.openie_mode == 'offline':
            self.openie = VLLMOfflineOpenIE(graph_config)
            # 为了保持一致性，即使在离线模式下也创建graph_llm_model
            self.graph_llm_model = _get_llm_class(graph_config)

        # 初始化生成模型
        if self.global_config.generate_mode == 'online':
            # 使用API模式，使用原有的llm_model
            self.generate_model = self.llm_model
        elif self.global_config.generate_mode == 'offline':
            if use_same_model:
                # 如果OpenIE也是离线模式且使用相同模型，复用OpenIE的模型
                if hasattr(self.openie, 'llm_model'):
                    self.generate_model = self.openie.llm_model
                else:
                    # 如果OpenIE没有直接暴露llm_model，创建新的VLLMOffline实例
                    self.generate_model = VLLMOffline(self.global_config)
            else:
                # 使用不同的模型或模式，创建新的VLLMOffline实例
                self.generate_model = VLLMOffline(self.global_config)

        # 初始化图结构
        self.graph = self.initialize_graph()
        # 初始化嵌入模型
        if self.global_config.openie_mode == 'offline':
            self.embedding_model = None
        elif self.global_config.embedding_model_name == '':
            #提供一种情况用于不加载编码模型
            self.embedding_model = None
        else:
            if self.global_config.embedding_use==False:
                self.embedding_model = None
            else:
                self.embedding_model: BaseEmbeddingModel = _get_embedding_model_class(
                    embedding_model_name=self.global_config.embedding_model_name)(global_config=self.global_config,
                                                                                  embedding_model_name=self.global_config.embedding_model_name)
        # 初始化三个嵌入存储
        # 1. 文档块嵌入存储
        self.chunk_embedding_store = EmbeddingStore(self.embedding_model,
                                                    os.path.join(self.working_dir, "chunk_embeddings"),
                                                    self.global_config.embedding_batch_size, 'chunk')
        # 2. 实体嵌入存储
        self.entity_embedding_store = EmbeddingStore(self.embedding_model,
                                                     os.path.join(self.working_dir, "entity_embeddings"),
                                                     self.global_config.embedding_batch_size, 'entity')
        # 3. 事实嵌入存储
        self.fact_embedding_store = EmbeddingStore(self.embedding_model,
                                                   os.path.join(self.working_dir, "fact_embeddings"),
                                                   self.global_config.embedding_batch_size, 'fact')
        # 初始化提示模板管理器
        self.prompt_template_manager = PromptTemplateManager(role_mapping={"system": "system", "user": "user", "assistant": "assistant"})
        # 设置OpenIE结果保存路径-chunk 文档的NER
        self.openie_results_path = os.path.join(self.global_config.base_save_dir,f'openie_results_ner_{self.global_config.graph_llm_name.replace("/", "_")}.json')
        logger.info(f"self.openie_results_path:{self.openie_results_path}")
        # 设置OpenIE结果保存路径-query的NER
        self.openie_query_path = os.path.join(self.global_config.base_save_dir,f'openie_query_ner_{self.global_config.graph_llm_name.replace("/", "_")}.json')
        logger.info(f"self.openie_query_path:{self.openie_query_path}")
        # 初始化重排序过滤器
        self.rerank_filter = DSPyFilter(self)
        # 初始化Path过滤重排器
        self.path_filter = DSPyPathFilter(self)
        # 设置检索准备标志
        self.ready_to_retrieve = False


    def initialize_graph(self):
        """
        初始化图结构：如果存在GraphML文件则加载，否则新建一个有向或无向图。

        功能：
            - 优先尝试从GraphML文件加载已存在的图结构。
            - 如果文件不存在或需要从头创建，则根据全局配置新建图。
            - 加载成功时会记录节点和边的数量。

        返回：
            ig.Graph：已加载或新建的图对象。
        """
        self._graphml_xml_file = os.path.join(
            self.working_dir, f"graph.graphml"
        )


        preloaded_graph = None

        if not self.global_config.force_index_from_scratch:
            if os.path.exists(self._graphml_xml_file):
                preloaded_graph = ig.Graph.Read_GraphML(self._graphml_xml_file)

        if preloaded_graph is None:
            #决定是否是有向图
            return ig.Graph(directed=self.global_config.is_directed_graph)
        else:
            logger.info(
                f"Loaded graph from {self._graphml_xml_file} with {preloaded_graph.vcount()} nodes, {preloaded_graph.ecount()} edges"
            )
            return preloaded_graph

    def pre_openie(self,  docs: List[str]):
        """
        离线模式下对文档进行OpenIE信息抽取。

        功能：
            - 获取需要处理的文档块。
            - 加载已有的OpenIE结果，处理未处理的块。
            - 批量进行NER和三元组抽取，并合并结果。
            - 如需保存，写入OpenIE结果文件。
        参数：
            docs: List[str]，待处理的文档列表。
        """
        logger.info(f"Indexing Documents")
        logger.info(f"Performing OpenIE Offline")

        chunks = self.chunk_embedding_store.get_missing_string_hash_ids(docs)

        all_openie_info, chunk_keys_to_process = self.load_existing_openie(chunks.keys())
        new_openie_rows = {k : chunks[k] for k in chunk_keys_to_process}

        if len(chunk_keys_to_process) > 0:
            new_ner_results_dict, new_triple_results_dict = self.openie.batch_openie(new_openie_rows)
            #all_openie_info是现有的本地存储的那些NER结果
            self.merge_openie_results(all_openie_info, new_openie_rows, new_ner_results_dict, new_triple_results_dict)

        if self.global_config.save_openie:
            #将收录了新的抽取结果一起存储
            self.save_openie_results(all_openie_info)

        assert False, logger.info('Done with OpenIE, run online indexing for future retrieval.')

    def index(self, docs: List[str]):
        """
        基于NeocorRAG框架对给定文档进行索引，该框架基于给定文档生成OpenIE知识图，
        并分别对段落、实体和事实进行编码以供后续检索。

        参数:
            docs : List[str]
                要索引的文档列表。
        """
        logger.info(f"Indexing Documents")
        logger.info(f"Performing OpenIE")

        #离线模式则进行本地处理结果的过滤与加载，基于文本内容的哈希值判断是否存在重复
        if self.global_config.openie_mode == 'offline':
            self.pre_openie(docs)

        #编码结果是本地存储的，对于没有存储的文本进行编码和存储，也是进行hash判断，但如何区分不同的编码器呢？
        self.chunk_embedding_store.insert_strings(docs)
        #获取所有的h: {"hash_id": h, "content": t}
        chunks = self.chunk_embedding_store.get_text_for_all_rows()

        #加载已有的OpenIE结果合并新内容chunk_keys_to_process是本地未存储且本地也无NER结果的
        all_openie_info, chunk_keys_to_process = self.load_existing_openie(chunks.keys())
        #new_openie_rows是剩下的需要抽取的那些chunk
        new_openie_rows = {k : chunks[k] for k in chunk_keys_to_process}

        if len(chunk_keys_to_process) > 0:
            #进行批量抽取
            new_ner_results_dict, new_triple_results_dict = self.openie.batch_openie(new_openie_rows)
            self.merge_openie_results(all_openie_info, new_openie_rows, new_ner_results_dict, new_triple_results_dict)

        if self.global_config.save_openie:
            #保存命名实体抽取结果到json文件
            self.save_openie_results(all_openie_info)

        ner_results_dict, triple_results_dict = reformat_openie_results(all_openie_info)

        assert len(chunks) == len(ner_results_dict) == len(triple_results_dict)

        # prepare data_store
        chunk_ids = list(chunks.keys())

        chunk_triples = [[text_processing(t) for t in triple_results_dict[chunk_id].triples] for chunk_id in chunk_ids]
        entity_nodes, chunk_triple_entities = extract_entity_nodes(chunk_triples)
        #去重后的三元组
        facts = flatten_facts(chunk_triples)

        logger.info(f"Encoding Entities")
        self.entity_embedding_store.insert_strings(entity_nodes)

        logger.info(f"Encoding Facts")
        self.fact_embedding_store.insert_strings([str(fact) for fact in facts])

        logger.info(f"Constructing Graph")

        self.node_to_node_stats = {}#记录图中任意两个节点之间的连接权重 疑似每次有重复的边则权重加一
        self.ent_node_to_num_chunk = {}#记录每个实体节点在多少个文本块中出现

        #添加三元组的事实变于图
        self.add_fact_edges(chunk_ids, chunk_triples)
        #添加段落节点和短语节点于图
        num_new_chunks = self.add_passage_edges(chunk_ids, chunk_triple_entities)

        #当段落与实体连接数量>0时，也即新增实体（段落）>0
        if num_new_chunks > 0:
            logger.info(f"Found {num_new_chunks} new chunks to save into graph.")
            #进行KNN搜索 在图中添加同义边，以增强节点之间的连通性。
            self.add_synonymy_edges()

            #todo 增强图结构：添加新节点和新边。？？
            self.augment_graph()
            self.save_igraph()

    def retrieve(self,
                 queries: List[str],
                 num_to_retrieve: int = None,
                 gold_docs: List[List[str]] = None) -> Tuple[List[QuerySolution], List] | Tuple[List[QuerySolution], Dict, List]:
        """
        使用NeocorRAG框架执行检索，包括以下步骤：
        - 事实检索
        - 使用识别记忆改进事实选择
        - 密集段落评分
        - 基于个性化PageRank的重排序

        参数:
            queries: List[str]
                要检索文档的查询字符串列表。
            num_to_retrieve: int, 可选
                每个查询要检索的最大文档数。如果未指定，默认为全局配置中定义的`retrieval_top_k`值。
            gold_docs: List[List[str]], 可选
                包含与每个查询对应的标准文档的列表列表。如果启用了检索性能评估（全局配置中的`do_eval_retrieval`），则需要。

        返回:
            List[QuerySolution] 或 (List[QuerySolution], Dict)
                如果未启用检索性能评估，返回QuerySolution对象列表，每个对象包含相应查询的检索文档及其分数。
                如果启用了评估，还会返回一个字典，包含在检索结果上计算的评估指标。

        注意
        -----
        - 重排序后没有相关事实的长查询将默认使用密集段落检索的结果。
        """
        # 设置检索数量
        if num_to_retrieve is None:
            num_to_retrieve = self.global_config.retrieval_top_k
        # 初始化检索评估器（如果需要）
        if gold_docs is not None:
            retrieval_recall_evaluator = RetrievalRecall(global_config=self.global_config)
        # 准备检索对象
        if not self.ready_to_retrieve:
            self.prepare_retrieval_objects()
        #获取所有查询的三元组相关编码  相关文档编码
        self.get_query_embeddings(queries)
        # 执行检索
        retrieval_results = []
        rerank_logs=[]
        for q_idx, query in tqdm(enumerate(queries), desc="Retrieving", total=len(queries)):
            #直接基于三元组获取相关相似度查询分数,也就是所谓的事实相似度分数
            query_fact_scores = self.get_fact_scores(query)
            # 对事实进行重排序
            top_k_fact_indices, top_k_facts, rerank_log = self.rerank_facts(query, query_fact_scores)
            rerank_logs.append({"query":query,
                                "rerank_log":rerank_log})
            #TODO 将rerank_log存储进json日志中
            # 如果没有找到相关事实，使用密集段落检索
            if len(top_k_facts) == 0:
                logger.info('No facts found after reranking, return DPR results')
                sorted_doc_ids, sorted_doc_scores = self.dense_passage_retrieval(query)#就一个最基本的向量相似度计算？？？？还是用的点积
            else:
                # 使用图搜索进行检索，得到图各节点在当前query下的分数，
                sorted_doc_ids, sorted_doc_scores = self.graph_search_with_fact_entities(query=query,
                                                                                         link_top_k=self.global_config.linking_top_k,
                                                                                         query_fact_scores=query_fact_scores,
                                                                                         top_k_facts=top_k_facts,
                                                                                         top_k_fact_indices=top_k_fact_indices,
                                                                                         passage_node_weight=self.global_config.passage_node_weight)
            # 获取检索到的文档内容
            top_k_docs = [self.chunk_embedding_store.get_row(self.passage_node_keys[idx])["content"] for idx in sorted_doc_ids[:num_to_retrieve]]

            retrieval_results.append(QuerySolution(question=query, docs=top_k_docs, doc_scores=sorted_doc_scores[:num_to_retrieve]))

        # Evaluate retrieval
        if gold_docs is not None:
            k_list = [1, 2, 5, 10, 20, 30, 50, 100, 150, 200]
            overall_retrieval_result, example_retrieval_results = retrieval_recall_evaluator.calculate_metric_scores(gold_docs=gold_docs, retrieved_docs=[retrieval_result.docs for retrieval_result in retrieval_results], k_list=k_list)
            logger.info(f"Evaluation results for retrieval: {overall_retrieval_result}")

            return retrieval_results, overall_retrieval_result, rerank_logs
        else:
            return retrieval_results, rerank_logs
    def rag_retrieve(self,
                     queries: List[str | QuerySolution],
                     gold_docs: List[List[str]] = None,
                     ) :
        """
        使用NeocorRAG框架执行检索增强生成增强的问答。

        该方法可以处理基于字符串的查询和预处理的QuerySolution对象。根据其输入，
        它只返回答案或额外使用recall @ k、exact match和F1分数指标评估检索和答案质量。

        参数:
            queries (List[Union[str, QuerySolution]]): 检索增强生成问答的查询列表，可以是字符串或QuerySolution实例。
                如果是字符串，将执行检索。
            gold_docs (Optional[List[List[str]]]): 包含每个查询的标准文档的
            """
        overall_retrieval_result = None
        rerank_log={}
        if not isinstance(queries[0], QuerySolution):
            if gold_docs is not None:
                queries, overall_retrieval_result, rerank_log = self.retrieve(queries=queries, gold_docs=gold_docs)
            else:
                queries, rerank_log = self.retrieve(queries=queries)
        # 将QuerySolution对象转换为可序列化的字典格式
        serializable_queries = []
        for query_solution in queries:
            serializable_query = {
                'question': query_solution.question,
                'docs': query_solution.docs,
                'doc_scores': query_solution.doc_scores.tolist() if hasattr(query_solution.doc_scores,
                                                                            'tolist') else query_solution.doc_scores
            }
            serializable_queries.append(serializable_query)

        #结果写入json文件
        path=os.path.join(self.global_config.base_save_dir,f"retrieval_results_{self.global_config.embedding_model_name.split('/')[-1]}_{self.global_config.llm_name.replace('/', '_')}_{self.global_config.linking_top_k}_{self.global_config.retrieval_top_k}.json")
        retrieval_result={
            'overall_retrieval_result': overall_retrieval_result,
            # 'retrieval_results':queries
            'retrieval_results': serializable_queries,
            'rerank_logs': rerank_log ,
        }
        try:
            with open(path,'w',encoding='utf-8') as f:
                json.dump(retrieval_result, f, ensure_ascii=False)
            print(f"检索结果已保存到：{path}")
        except Exception as e:
            print(f"保存检索结果时出错：{e}")
            with open(f"retrieval_results_{self.global_config.embedding_model_name.split('/')[-1]}_{self.global_config.llm_name.replace('/', '_')}_{self.global_config.linking_top_k}_{self.global_config.retrieval_top_k}.json",'w',encoding='utf-8') as f:
                json.dump(retrieval_result, f, ensure_ascii=False)


    def rag_qa(self,
               queries: List[str|QuerySolution],
               gold_docs: List[List[str]] = None,
               gold_answers: List[List[str]] = None,
               use_saved_retrieval: str = None) -> Tuple[List[QuerySolution], List[str], List[Dict]] | Tuple[List[QuerySolution], List[str], List[Dict], Dict, Dict]:
        """
        使用NeocorRAG框架执行检索增强生成增强的问答。

        该方法可以处理基于字符串的查询和预处理的QuerySolution对象。根据其输入，
        它只返回答案或额外使用recall @ k、exact match和F1分数指标评估检索和答案质量。

        参数:
            queries (List[Union[str, QuerySolution]]): 查询列表，可以是字符串或QuerySolution实例。
                如果是字符串，将执行检索。
            gold_docs (Optional[List[List[str]]]): 包含每个查询的标准文档的列表列表。
                如果要执行文档级评估，则使用此参数。默认为None。
            gold_answers (Optional[List[List[str]]]): 包含每个查询的标准答案的列表列表。
                如果启用了问答(QA)答案评估，则需要。默认为None。
            use_saved_retrieval (Optional[str]): 要使用的已保存检索结果的文件名。默认为None。

        返回:
            Union[
                Tuple[List[QuerySolution], List[str], List[Dict]],
                Tuple[List[QuerySolution], List[str], List[Dict], Dict, Dict]
            ]: 一个元组，始终包含：
                - 包含每个查询的答案和元数据的QuerySolution对象列表。
                - 提供的查询的响应消息列表。
                - 每个查询的元数据字典列表。
                如果启用了评估，元组还包括：
                - 检索阶段的整体结果字典（如果适用）。
                - 问答评估指标（exact match和F1分数）的整体结果字典。
        """
        if gold_answers is not None:
            qa_em_evaluator = QAExactMatch(global_config=self.global_config)
            qa_f1_evaluator = QAF1Score(global_config=self.global_config)

        # Retrieving (if necessary)
        overall_retrieval_result = None
        rerank_log = None
        if not isinstance(queries[0], QuerySolution):
            if use_saved_retrieval is not None:
                queries, overall_retrieval_result, rerank_log = self.load_retrieval_results(queries, use_saved_retrieval)
            else:
                if gold_docs is not None:
                    queries, overall_retrieval_result, rerank_log = self.retrieve(queries=queries, gold_docs=gold_docs)
                else:
                    queries, rerank_log = self.retrieve(queries=queries)

        # Performing QA
        queries_solutions, all_response_message, all_metadata, all_qa_messages = self.qa(queries)

        # 准备详细的评估结果
        detailed_results = []
        for idx, (query_solution, response_msg, metadata, qa_message) in enumerate(
                zip(queries_solutions, all_response_message, all_metadata, all_qa_messages)):
            result_entry = {
                'query': query_solution.question,
                 'retrieved_docs': query_solution.docs[:self.global_config.qa_top_k],
                'doc_scores': query_solution.doc_scores[:self.global_config.qa_top_k].tolist() if hasattr(query_solution.doc_scores, 'tolist') else query_solution.doc_scores[:self.global_config.qa_top_k],
                'answer': query_solution.answer,
                'response_message': response_msg,
                'metadata': metadata,
                'final_prompt': qa_message
            }


            if gold_answers is not None:
                result_entry['gold_answers'] = gold_answers[idx]
            if gold_docs is not None:
                result_entry['gold_docs'] = gold_docs[idx]

            detailed_results.append(result_entry)

        # Evaluating QA
        if gold_answers is not None:
            overall_qa_em_result, example_qa_em_results = qa_em_evaluator.calculate_metric_scores(
                gold_answers=gold_answers, predicted_answers=[qa_result.answer for qa_result in queries_solutions],
                aggregation_fn=np.max)
            overall_qa_f1_result, example_qa_f1_results = qa_f1_evaluator.calculate_metric_scores(
                gold_answers=gold_answers, predicted_answers=[qa_result.answer for qa_result in queries_solutions],
                aggregation_fn=np.max)

            # round off to 4 decimal places for QA results
            overall_qa_em_result.update(overall_qa_f1_result)
            overall_qa_results = overall_qa_em_result
            overall_qa_results = {k: round(float(v), 4) for k, v in overall_qa_results.items()}
            logger.info(f"Evaluation results for QA: {overall_qa_results}")

            # 将评估结果添加到详细结果中
            for idx, result_entry in enumerate(detailed_results):
                result_entry['evaluation_scores'] = {
                    'exact_match': example_qa_em_results[idx],
                    'f1_score': example_qa_f1_results[idx]
                }

            # Save retrieval and QA results
            for idx, q in enumerate(queries_solutions):
                q.gold_answers = list(gold_answers[idx])
                if gold_docs is not None:
                    q.gold_docs = gold_docs[idx]

            # 保存详细结果到文件
            save_path = os.path.join(
                self.global_config.base_save_dir,
                f"detailed_qa_results_{self.global_config.embedding_model_name.split('/')[-1]}_{self.global_config.llm_name.replace('/', '_')}.json"
            )

            # 处理需要序列化的数据
            def convert_to_serializable(obj):
                if isinstance(obj, set):
                    return list(obj)
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, (np.ndarray, np.generic)):
                    return obj.tolist()
                return obj

            save_data = {
                'overall_retrieval_result': convert_to_serializable(overall_retrieval_result),
                'overall_qa_results': convert_to_serializable(overall_qa_results),
                'detailed_results': convert_to_serializable(detailed_results),
                'rerank_log': convert_to_serializable(rerank_log)
            }

            try:
                with open(save_path, 'w', encoding='utf-8') as f:
                    json.dump(save_data, f, ensure_ascii=False, indent=2)
                logger.info(f"详细评估结果已保存到：{save_path}")
            except Exception as e:
                logger.error(f"保存详细评估结果时出错：{e}")
                # 打印出具体是哪个对象无法序列化
                logger.error(f"无法序列化的数据类型：{type(e.__cause__) if hasattr(e, '__cause__') else '未知'}")

            return queries_solutions, all_response_message, all_metadata, overall_retrieval_result, overall_qa_results
        else:
            # 即使没有评估数据，也保存检索和生成结果
            save_path = os.path.join(
                self.global_config.base_save_dir,
                f"qa_results_{self.global_config.embedding_model_name.split('/')[-1]}_{self.global_config.llm_name.replace('/', '_')}.json"
            )

            # 处理需要序列化的数据
            def convert_to_serializable(obj):
                if isinstance(obj, set):
                    return list(obj)
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, (np.ndarray, np.generic)):
                    return obj.tolist()
                return obj

            save_data = {
                'detailed_results': convert_to_serializable(detailed_results),
                'rerank_log': convert_to_serializable(rerank_log)
            }

            try:
                with open(save_path, 'w', encoding='utf-8') as f:
                    json.dump(save_data, f, ensure_ascii=False, indent=2)
                logger.info(f"问答结果已保存到：{save_path}")
            except Exception as e:
                logger.error(f"保存问答结果时出错：{e}")
                # 打印出具体是哪个对象无法序列化
                logger.error(f"无法序列化的数据类型：{type(e.__cause__) if hasattr(e, '__cause__') else '未知'}")
            return queries_solutions, all_response_message, all_metadata

    def rag_qa_test(self,
               queries: List[str|QuerySolution],
               gold_docs: List[List[str]] = None,
               gold_answers: List[List[str]] = None,
               use_saved_retrieval: str = None,
                test_LLM:VLLMOffline = None,
                generate_method: str = 'default'):
        """
            用于直接指定模型和方法对最后一步的答案生成进行测试

             参数:
            queries (List[Union[str, QuerySolution]]): 查询列表，可以是字符串或QuerySolution实例。
                如果是字符串，将执行检索。
            gold_docs (Optional[List[List[str]]]): 包含每个查询的标准文档的列表列表。
                如果要执行文档级评估，则使用此参数。默认为None。
            gold_answers (Optional[List[List[str]]]): 包含每个查询的标准答案的列表列表。
                如果启用了问答(QA)答案评估，则需要。默认为None。
            use_saved_retrieval (Optional[str]): 要使用的已保存检索结果的文件名。默认为None。
            test_LLM 测试生成使用的大模型
            generate_method 生成大模型所使用的方法，若是Reretrieval则进行约束编码


        """
        if gold_answers is not None:
            qa_em_evaluator = QAExactMatch(global_config=self.global_config)
            qa_f1_evaluator = QAF1Score(global_config=self.global_config)

        # Retrieving (if necessary)
        overall_retrieval_result = None
        rerank_log = None
        if not isinstance(queries[0], QuerySolution):
            if use_saved_retrieval is not None:
                queries, overall_retrieval_result, rerank_log = self.load_retrieval_results(queries, use_saved_retrieval)
            else:
                if gold_docs is not None:
                    queries, overall_retrieval_result, rerank_log = self.retrieve(queries=queries, gold_docs=gold_docs)
                else:
                    queries, rerank_log = self.retrieve(queries=queries)

        #TODO 从这里开始启用选定模型进行生成
        self.generate_model = test_LLM
        # Performing QA
        #TODO 使用对应的生成方法
        queries_solutions, all_response_message, all_metadata, all_qa_messages = self.qa(queries,
                                                                                         generate_method=generate_method)

        # 准备详细的评估结果
        detailed_results = []
        for idx, (query_solution, response_msg, metadata, qa_message) in enumerate(
                zip(queries_solutions, all_response_message, all_metadata, all_qa_messages)):
            result_entry = {
                'query': query_solution.question,
                 'retrieved_docs': query_solution.docs[:self.global_config.qa_top_k],
                'doc_scores': query_solution.doc_scores[:self.global_config.qa_top_k].tolist() if hasattr(query_solution.doc_scores, 'tolist') else query_solution.doc_scores[:self.global_config.qa_top_k],
                'answer': query_solution.answer,
                'response_message': response_msg,
                'metadata': metadata,
                'final_prompt': qa_message
            }


            if gold_answers is not None:
                result_entry['gold_answers'] = gold_answers[idx]
            if gold_docs is not None:
                result_entry['gold_docs'] = gold_docs[idx]

            detailed_results.append(result_entry)

        # Evaluating QA - 移到循环外部
        if gold_answers is not None:
            overall_qa_em_result, example_qa_em_results = qa_em_evaluator.calculate_metric_scores(
                gold_answers=gold_answers, predicted_answers=[qa_result.answer for qa_result in queries_solutions],
                aggregation_fn=np.max)
            overall_qa_f1_result, example_qa_f1_results = qa_f1_evaluator.calculate_metric_scores(
                gold_answers=gold_answers, predicted_answers=[qa_result.answer for qa_result in queries_solutions],
                aggregation_fn=np.max)

            # round off to 4 decimal places for QA results
            overall_qa_em_result.update(overall_qa_f1_result)
            overall_qa_results = overall_qa_em_result
            overall_qa_results = {k: round(float(v), 4) for k, v in overall_qa_results.items()}
            logger.info(f"Evaluation results for QA: {overall_qa_results}")

            # 将评估结果添加到详细结果中
            for idx, result_entry in enumerate(detailed_results):
                result_entry['evaluation_scores'] = {
                    'exact_match': example_qa_em_results[idx],
                    'f1_score': example_qa_f1_results[idx]
                }

            # Save retrieval and QA results
            for idx, q in enumerate(queries_solutions):
                q.gold_answers = list(gold_answers[idx])
                if gold_docs is not None:
                    q.gold_docs = gold_docs[idx]

            # 保存详细结果到文件
            save_path = os.path.join(
                self.global_config.save_dir,
                f"detailed_qa_results_{self.global_config.embedding_model_name.split('/')[-1]}_{test_LLM.model_name.replace('/', '_')}.json"
            )

            # 处理需要序列化的数据
            def convert_to_serializable(obj):
                if isinstance(obj, set):
                    return list(obj)
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, (np.ndarray, np.generic)):
                    return obj.tolist()
                return obj

            save_data = {
                'overall_retrieval_result': convert_to_serializable(overall_retrieval_result),
                'overall_qa_results': convert_to_serializable(overall_qa_results),
                'detailed_results': convert_to_serializable(detailed_results),
                'rerank_log': convert_to_serializable(rerank_log)
            }

            try:
                with open(save_path, 'w', encoding='utf-8') as f:
                    json.dump(save_data, f, ensure_ascii=False, indent=2)
                logger.info(f"详细评估结果已保存到：{save_path}")
            except Exception as e:
                logger.error(f"保存详细评估结果时出错：{e}")
                # 打印出具体是哪个对象无法序列化
                logger.error(f"无法序列化的数据类型：{type(e.__cause__) if hasattr(e, '__cause__') else '未知'}")

        else:
            # 即使没有评估数据，也保存检索和生成结果
            save_path = os.path.join(
                self.global_config.base_save_dir,
                f"qa_results_{self.global_config.embedding_model_name.split('/')[-1]}_{self.global_config.llm_name.replace('/', '_')}.json"
            )

            # 处理需要序列化的数据
            def convert_to_serializable(obj):
                if isinstance(obj, set):
                    return list(obj)
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, (np.ndarray, np.generic)):
                    return obj.tolist()
                return obj

            save_data = {
                'detailed_results': convert_to_serializable(detailed_results),
                'rerank_log': convert_to_serializable(rerank_log)
            }

            try:
                with open(save_path, 'w', encoding='utf-8') as f:
                    json.dump(save_data, f, ensure_ascii=False, indent=2)
                logger.info(f"问答结果已保存到：{save_path}")
            except Exception as e:
                logger.error(f"保存问答结果时出错：{e}")
                # 打印出具体是哪个对象无法序列化
                logger.error(f"无法序列化的数据类型：{type(e.__cause__) if hasattr(e, '__cause__') else '未知'}")

    def Reretrieval_handle(self,queries, all_passage_triples, all_query_entities_original,
                all_query_entities_with_relation, triple_embeddings_cache, input_builder,Reretrieval_model, Reretrieval_way):
        # TODO Reretrieval的批处理现在有问题 根据qa_inference_mode决定是否使用批处理
        if self.global_config.qa_inference_mode == "batches":
            all_Reretrieval_results = self.process_Reretrieval_batch_mode(
                queries, all_passage_triples, all_query_entities_original,
                all_query_entities_with_relation, triple_embeddings_cache, input_builder
            )
        else:
            # 使用单个处理模式
            all_Reretrieval_results = self.process_Reretrieval_individual_mode(
                queries, all_passage_triples, all_query_entities_original,
                all_query_entities_with_relation, triple_embeddings_cache, input_builder
            )

        # 步骤5.5: 进行路径-文档反射处理（如果启用）
        if hasattr(self.global_config,
                   'enable_path_reflection') and self.global_config.enable_path_reflection and all_Reretrieval_results:
            try:
                logger.info("开始进行路径-文档反射处理...")

                # 获取反射参数
                top_n = getattr(self.global_config, 'reflection_top_n', 2)
                reflect_way = getattr(self.global_config, 'reflection_way', 'full_triple')

                logger.info(f"反射参数: top_n={top_n}, reflect_way={reflect_way}")

                # 执行路径-文档反射处理
                updated_Reretrieval_results = self.reflect_paths_to_passages(
                    all_Reretrieval_results,
                    top_n=top_n,
                    reflect_way=reflect_way
                )

                # 更新all_Reretrieval_results为反射后的结果，同时后续会将queries（query_solution）的一并替换
                # 确保无论哪种prompt都是使用反射后的passage
                all_Reretrieval_results = updated_Reretrieval_results

                # 同步更新queries列表中的docs字段，确保数据一致性
                logger.info("同步更新queries列表中的docs字段...")
                question_to_reflected_passages = {}
                for result in all_Reretrieval_results:
                    question = result.get("question", "")
                    reflected_passages = result.get("passage", [])
                    question_to_reflected_passages[question] = reflected_passages

                # 更新queries中的docs字段
                updated_queries_count = 0
                skipped_queries_count = 0
                for query_solution in queries:
                    question = query_solution.question
                    if question in question_to_reflected_passages:
                        original_docs_count = len(query_solution.docs)
                        reflected_passages = question_to_reflected_passages[question]

                        # 验证反射后的passages是否有效
                        if reflected_passages and len(reflected_passages) > 0:
                            query_solution.docs = reflected_passages
                            updated_queries_count += 1
                            logger.debug(
                                f"更新查询 '{question}' 的docs: {original_docs_count} -> {len(reflected_passages)}")
                        else:
                            logger.warning(f"查询 '{question}' 的反射passages为空，保持原始docs")
                            skipped_queries_count += 1
                    else:
                        logger.warning(f"查询 '{question}' 在Reretrieval结果中未找到，保持原始docs")
                        skipped_queries_count += 1

                logger.info(
                    f"数据同步完成: 成功更新 {updated_queries_count} 个查询，跳过 {skipped_queries_count} 个查询")

                # 验证数据一致性
                if updated_queries_count == 0:
                    logger.warning("没有查询被更新，可能存在数据不一致问题")
                elif updated_queries_count < len(queries):
                    logger.info(f"部分查询已更新 ({updated_queries_count}/{len(queries)})，这是正常现象")

                # 保存反射后的Reretrieval结果
                reflection_suffix = f"reflected_{reflect_way}_top{top_n}"
                reflection_filename = f"Reretrieval_results_{self.global_config.dataset}_{self.global_config.llm_name.split('/')[-1].replace('/', '_')}_{Reretrieval_way}_{self.global_config.Reretrieval_top_k}_{Reretrieval_model.split('/')[-1].replace('/', '_')}_{reflection_suffix}.json"
                reflection_save_path = os.path.join(self.global_config.save_dir, reflection_filename)

                # 保存反射后的结果
                def convert_to_serializable(obj):
                    if isinstance(obj, set):
                        return list(obj)
                    elif isinstance(obj, dict):
                        return {k: convert_to_serializable(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [convert_to_serializable(item) for item in obj]
                    elif isinstance(obj, (np.ndarray, np.generic)):
                        return obj.tolist()
                    return obj

                save_data = {
                    'Reretrieval_results': convert_to_serializable(all_Reretrieval_results),
                    'dataset': self.global_config.dataset,
                    'model_name': self.global_config.llm_name,
                    'timestamp': datetime.now().isoformat(),
                    'reflection_metadata': {
                        'top_n': top_n,
                        'reflect_way': reflect_way,
                        'openie_results_path': self.global_config.openie_results_path
                    }
                }

                with open(reflection_save_path, 'w', encoding='utf-8') as f:
                    json.dump(save_data, f, ensure_ascii=False, indent=2)

                logger.info(f"路径-文档反射处理完成，结果已保存到: {reflection_save_path}")

            except Exception as e:
                logger.error(f"路径-文档反射处理过程中出现错误: {e}")
                logger.error("继续后续步骤...")
        else:
            if not hasattr(self.global_config,
                           'enable_path_reflection') or not self.global_config.enable_path_reflection:
                logger.info("路径-文档反射处理功能已禁用")
            elif not all_Reretrieval_results:
                logger.info("没有Reretrieval结果，跳过路径-文档反射处理")
        # 步骤5: 保存所有Reretrieval结果到本地文件
        self.save_Reretrieval_results(all_Reretrieval_results, Reretrieval_model, Reretrieval_way)

        # 创建question到Reretrieval_result的映射
        question_to_Reretrieval_result = {result.get("question"): result for result in all_Reretrieval_results}

        return question_to_Reretrieval_result,queries


    def qa(self, queries: List[QuerySolution],generate_method: str = 'default',input_builder=None,Reretrieval_way='beam',Reretrieval_model=None,Reretrieval_embedding=None) -> Tuple[List[QuerySolution], List[str], List[Dict], List[Any]]:
        """
        使用提供的查询解决方案集和语言模型执行问答(QA)推理。

        参数:
            queries: List[QuerySolution]
                包含用户查询、检索文档和其他相关信息的QuerySolution对象列表。

        返回:
            Tuple[List[QuerySolution], List[str], List[Dict], List[Any]]
                一个元组，包含：
                - 更新的QuerySolution对象列表，其中嵌入了预测的答案。
                - 来自语言模型的原始响应消息列表。
                - 与结果关联的元数据字典列表。
                - 用于生成答案的prompt列表。
        """

        reflection_qa_strategy = getattr(self.global_config, 'reflection_qa_strategy', 'default_qa')

        #TODO 步骤1:依据不同的方法去获取对应的完整的prompt
        if generate_method == 'Reretrieval':
            #Reretrieval 使用特定的编码模型
            test_embedding_model_name = Reretrieval_embedding
            if self.embedding_model is None or test_embedding_model_name!=self.embedding_model.embedding_model_name:
                logger.info(f"Initializing embedding model for Reretrieval: {test_embedding_model_name}")
                self.embedding_model = _get_embedding_model_class(
                    embedding_model_name=test_embedding_model_name)(global_config=self.global_config,
                                                                    embedding_model_name=test_embedding_model_name)

            # 批量处理优化：预先收集所有需要处理的passages和queries
            logger.info("开始批量收集和处理数据...")

            # 收集所有唯一的passages和queries
            all_passages = set()
            all_queries = set()
            query_to_passages = {}  # 记录每个query对应的passages

            for query_idx, query_solution in enumerate(queries):
                retrieved_passages = query_solution.docs[:self.global_config.Reretrieval_top_k]
                all_passages.update(retrieved_passages)
                all_queries.add(query_solution.question)
                query_to_passages[query_solution.question] = retrieved_passages

            logger.info(f"收集到 {len(all_passages)} 个唯一passages，{len(all_queries)} 个唯一queries")

            # 批量获取所有passages的三元组
            logger.info("批量处理passages的三元组抽取...")
            all_passage_triples = self.batch_get_passage_triples(list(all_passages))
            
            # 如果启用动态搜索，则处理三元组向量化
            triple_embeddings_cache = None
            if "dynamic_search" in self.global_config.Reretrieval_methods:
                logger.info("启用动态搜索方法，开始处理三元组向量化...")
                triple_embeddings_cache = self.process_triples_embedding(all_passage_triples, self.embedding_model)

            # 批量获取所有queries的实体
            logger.info("批量处理queries的实体抽取...")
            all_query_entities_original, all_query_entities_with_relation = self.batch_get_query_entities(list(all_queries))

            question_to_Reretrieval_result,queries=self.Reretrieval_handle( queries, all_passage_triples, all_query_entities_original,
                               all_query_entities_with_relation, triple_embeddings_cache, input_builder,Reretrieval_model, Reretrieval_way)


            # 步骤5.6: 根据reflection_qa_strategy选择后续处理策略
            if generate_method == 'Reretrieval' and hasattr(self.global_config, 'enable_path_reflection') and self.global_config.enable_path_reflection:
                logger.info(f"路径-文档反射处理完成，选择后续处理策略: {reflection_qa_strategy}")
                
                if reflection_qa_strategy == 'Reretrieval_qa':
                    logger.info("选择重新生成Reretrieval策略，将使用反射后的文档重新进行Reretrieval处理")
                    
                    # 重新进行Reretrieval处理，使用反射后的文档
                    question_to_Reretrieval_result, queries = self.Reretrieval_handle(queries, all_passage_triples,
                                                                                      all_query_entities_original,
                                                                                      all_query_entities_with_relation,
                                                                                      triple_embeddings_cache,
                                                                                      input_builder, Reretrieval_model,
                                                                                      Reretrieval_way)

                    # 步骤6: 构建包含推理路径的prompt,继续使用Reretrieval方法
                    # all_qa_messages = self._build_qa_prompts_with_new_function(queries, question_to_Reretrieval_result)

                # elif reflection_qa_strategy == 'default_qa':
                #     logger.info("选择默认QA策略，将使用反射后的文档直接进行QA处理")
                #     all_qa_messages = self._build_default_qa_prompts(queries)
                # else:
                #     logger.warning(f"未知的reflection_qa_strategy: {reflection_qa_strategy}，使用默认的default_qa策略")
                #     all_qa_messages = self._build_default_qa_prompts(queries)
            # else:
            #     logger.info("没有启用路径-文档反射处理，将使用原始文档进行默认Reretrieval QA处理")
            #     # 步骤6: 构建包含推理路径的prompt,继续使用Reretrieval方法
            #     all_qa_messages = self._build_qa_prompts_with_new_function(queries, question_to_Reretrieval_result)
            all_qa_messages = self._build_qa_prompts_with_new_function(queries, question_to_Reretrieval_result)

        else:
            # 对于非Reretrieval方法，直接构建默认QA prompts
            all_qa_messages = self._build_default_qa_prompts(queries)
            # 为非Reretrieval方法初始化相关变量
            question_to_Reretrieval_result = {}

        #步骤2:将每个query完整的prompt给大模型去提问
        if self.global_config.qa_inference_mode == "batch" and hasattr(self.generate_model, 'batch_infer'):
            # 使用批量推理
            logger.info(f"Using batch inference mode for {len(all_qa_messages)} queries")
            all_qa_results = self.generate_model.batch_infer(all_qa_messages, max_tokens=self.global_config.max_new_tokens )

            # 处理批量推理的返回结果
            if isinstance(all_qa_results, tuple) and len(all_qa_results) == 2:
                all_response_message, all_metadata = all_qa_results
            else:
                # 如果返回格式不同，进行适配
                all_response_message = all_qa_results
                all_metadata = [{"prompt_tokens": 0, "completion_tokens": 0}] * len(all_qa_results)
        else:
            # 使用单个推理（原有逻辑）
            logger.info(f"Using single inference mode for {len(all_qa_messages)} queries")
            all_qa_results = [self.generate_model.infer(qa_messages) for qa_messages in tqdm(all_qa_messages, desc="QA Reading")]

            # 检查第一个元素来确定返回值的数量
            if all_qa_results and len(all_qa_results[0]) == 3:
                # 如果每个元素都有3个值
                all_response_message, all_metadata, all_cache_hit = zip(*all_qa_results)
            else:
                # 如果每个元素只有2个值，为cache_hit设置默认值
                all_response_message, all_metadata = zip(*all_qa_results)
            # all_response_message, all_metadata, all_cache_hit = zip(*all_qa_results)
            all_response_message, all_metadata = list(all_response_message), list(all_metadata)


        #
        queries_solutions = []
        response_idx = 0  # 用于跟踪all_response_message的索引

        # 添加调试信息和验证
        logger.info(f"Total queries: {len(queries)}")
        logger.info(f"Total responses: {len(all_response_message)}")
        logger.info(f"Total prompts: {len(all_qa_messages)}")

        # 验证数量一致性
        if len(all_qa_messages) != len(queries):
            logger.error(f"Prompt count mismatch: {len(all_qa_messages)} prompts vs {len(queries)} queries")
            raise ValueError(f"Prompt count mismatch: expected {len(queries)}, got {len(all_qa_messages)}")

        if len(all_response_message) != len(queries):
            logger.error(f"Response count mismatch: {len(all_response_message)} responses vs {len(queries)} queries")
            raise ValueError(f"Response count mismatch: expected {len(queries)}, got {len(all_response_message)}")

        def parse_answer_with_markers(response_content):
            """尝试从响应中解析带有明确标记的答案"""
            answer_markers = ['Answer:', 'answer:']

            for marker in answer_markers:
                if marker in response_content:
                    pred_ans = response_content.split(marker)[1].strip()
                    pred_ans = pred_ans.strip('.,!?;:')
                    if pred_ans:  # 确保答案不为空
                        return True, pred_ans

            return False, None

        for query_solution_idx, query_solution in tqdm(enumerate(queries), desc="Extraction Answers from LLM Response"):
            if generate_method == 'Reretrieval':
                # 从question_to_Reretrieval_result映射中获取对应的Reretrieval结果
                Reretrieval_result = question_to_Reretrieval_result.get(query_solution.question)
                if Reretrieval_result:
                    query_solution.reasoning_paths = Reretrieval_result.get("prediction", "")
                else:
                    query_solution.reasoning_paths = ""  # 对于使用默认方法的查询

            # 检查索引是否超出范围
            if response_idx >= len(all_response_message):
                logger.error(f"Response index {response_idx} out of range for {len(all_response_message)} responses")
                break

            # 使用response_idx来获取对应的响应，而不是query_solution_idx
            response_content = all_response_message[response_idx]
            original_prompt = all_qa_messages[response_idx]  # 获取原始提示
            response_idx += 1  # 增加响应索引

            # 检查响应是否包含错误信息
            if isinstance(response_content, str) and response_content.startswith("Error:"):
                logger.warning(f"LLM returned error for query: {query_solution.question}")
                pred_ans = response_content
            else:
                try:
                    # 首先尝试解析原始响应
                    is_successful, parsed_answer = parse_answer_with_markers(response_content)

                    if is_successful:
                        pred_ans = parsed_answer
                    elif len(response_content)<=25:
                        pred_ans = response_content
                    else:
                        # 如果解析失败，进行最多3次重试
                        max_retries = 3
                        current_response = response_content

                        for retry_attempt in range(1, max_retries + 1):
                            logger.info(f"Failed to parse answer for query: {query_solution.question}")
                            logger.info(f"Unparseable response (attempt {retry_attempt}): {current_response}")

                            try:
                                # 重新请求模型，使用原始提示
                                retry_result = self.generate_model.infer(original_prompt)

                                # 处理重试结果
                                if isinstance(retry_result, tuple) and len(retry_result) >= 2:
                                    current_response = retry_result[0]
                                else:
                                    current_response = retry_result

                                # 尝试解析重试响应
                                is_successful, parsed_answer = parse_answer_with_markers(current_response)

                                if is_successful:
                                    pred_ans = parsed_answer
                                    break
                            except Exception as retry_e:
                                logger.warning(f"Error during retry {retry_attempt} for query: {query_solution.question}, error: {retry_e}")
                                # 如果重试失败，使用当前响应继续尝试下一次重试
                                continue

                        # 如果所有重试都失败，使用最后一次响应的全部内容作为答案
                        if not is_successful:
                            pred_ans = current_response.strip()

                except Exception as e:
                    logger.warning(f"Error in parsing the answer from the raw LLM QA inference response: {str(e)}!")
                    pred_ans = response_content

            query_solution.answer = pred_ans
            queries_solutions.append(query_solution)

        # 最终验证：确保结果长度一致
        if len(queries_solutions) != len(queries):
            logger.error(f"Final result count mismatch: {len(queries_solutions)} solutions vs {len(queries)} queries")
            raise ValueError(f"Final result count mismatch: expected {len(queries)}, got {len(queries_solutions)}")

        logger.info(f"QA processing completed successfully: {len(queries_solutions)} solutions generated")
        return queries_solutions, all_response_message, all_metadata, all_qa_messages

    def process_Reretrieval_individual_mode(self, queries: List[QuerySolution], all_passage_triples: Dict[str, List[Tuple]],
                                    all_query_entities_original: Dict[str, List[str]],
                                    all_query_entities_with_relation: Dict[str, List[str]],
                                    triple_embeddings_cache: Dict, input_builder) -> List[Dict]:
        """
        处理Reretrieval单个处理模式

        Args:
            queries: 查询解决方案列表
            all_passage_triples: 所有passage的三元组字典
            all_query_entities_original: 原始查询实体字典
            all_query_entities_with_relation: 带关系的查询实体字典
            triple_embeddings_cache: 三元组嵌入缓存
            input_builder: 输入构建器

        Returns:
            List[Dict]: Reretrieval结果列表
        """
        # 使用原有的单个处理模式
        logger.info("使用Reretrieval单个处理模式")
        all_Reretrieval_results = []

        for query_idx, query_solution in tqdm(enumerate(queries), desc="Processing Reretrieval predictions"):
            retrieved_passages = query_solution.docs[:self.global_config.Reretrieval_top_k]
            query_Reretrieval_results = []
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
                "Reretrieval_entity": query_entities_original,  # 原始entities用于最终生成
                "graph": passage_triples,
                "choices": []
            }

            # 调用Reretrieval_prediction
            # 如果启用动态搜索，传递额外的参数
            if "dynamic_search" in self.global_config.Reretrieval_methods:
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

                result = Reretrieval_prediction(data, input_builder, self.Reretrieval_llm_model, self.embedding_model,
                                        fact_embedding_store=self.fact_embedding_store,
                                        enable_dynamic_search=True,
                                        triple_embeddings_cache=current_triple_embeddings_cache,
                                        enable_top_control=self.global_config.dynamic_search_enable_top_control,
                                        top_type=self.global_config.dynamic_search_top_type,
                                        top_value=self.global_config.dynamic_search_top_value,
                                        max_search_paths=self.global_config.max_search_paths,
                                                )
            else:
                result = Reretrieval_prediction(data, input_builder, self.Reretrieval_llm_model, self.embedding_model)

            if result is not None:
                # 检查prediction是否为空字符串
                if result.get("prediction", "") == "" or result.get("prediction", []) == []:
                    logger.warning(
                        f"Reretrieval prediction is empty for query: {query_solution.question}, will use default method")
                else:
                    # 只有当prediction不为空时才添加结果
                    result["passage"] = retrieved_passages

                    # 应用路径过滤模块（如果启用）
                    if self.global_config.enable_path_filter and result.get('prediction'):
                        try:
                            logger.info(f"应用路径更新，原始路径数量: {len(result['prediction'])}")

                            # 保存原始路径（过滤前）
                            result['original_prediction'] = result['prediction'].copy()

                            # 准备路径过滤的输入参数
                            candidate_paths = result['prediction']
                            candidate_indices = list(range(len(candidate_paths)))
                            len_after_rerank = self.global_config.path_filter_top_k

                            # 调用路径过滤器
                            filtered_indices, filtered_paths, filter_metadata = self.path_filter.rerank(
                                query=query_solution.question,
                                candidate_items=candidate_paths,
                                candidate_indices=candidate_indices,
                                len_after_rerank=len_after_rerank
                            )

                            # 更新result中的prediction
                            result['prediction'] = filtered_paths
                            result['path_filter_metadata'] = filter_metadata
                            result['path_filter_applied'] = True

                            logger.info(f"路径更新完成，更新后路径数量: {len(filtered_paths)}")

                        except Exception as e:
                            logger.warning(f"路径更新过程中出现错误: {e}，使用原始路径")
                            # 如果过滤失败，标记并保持原始预测结果
                            result['original_prediction'] = result['prediction'].copy()
                            result['path_filter_applied'] = False
                            result['path_filter_error'] = str(e)
                    else:
                        # 如果未启用路径过滤，也保存原始路径信息
                        if result.get('prediction'):
                            result['original_prediction'] = result['prediction'].copy()
                        result['path_filter_applied'] = False

                        if not self.global_config.enable_path_filter:
                            logger.debug("路径更新功能未启用")
                        else:
                            logger.debug("预测结果为空，跳过路径更新")

                    query_Reretrieval_results.append(result)
            else:
                # 如果result为None，也标记为需要使用默认方法
                logger.warning(
                    f"Reretrieval prediction returned None for query: {query_solution.question}, will use default method")

            # 将当前query的所有结果添加到总结果中
            all_Reretrieval_results.extend(query_Reretrieval_results)

            # TODO 测试pipline 使用
            # break
        return all_Reretrieval_results

    def process_Reretrieval_batch_mode(self, queries: List[QuerySolution], all_passage_triples: Dict[str, List[Tuple]],
                               all_query_entities_original: Dict[str, List[str]],
                               all_query_entities_with_relation: Dict[str, List[str]],
                               triple_embeddings_cache: Dict, input_builder) -> List[Dict]:
        """
        处理Reretrieval批处理模式

        Args:
            queries: 查询解决方案列表
            all_passage_triples: 所有passage的三元组字典
            all_query_entities_original: 原始查询实体字典
            all_query_entities_with_relation: 带关系的查询实体字典
            triple_embeddings_cache: 三元组嵌入缓存
            input_builder: 输入构建器

        Returns:
            List[Dict]: Reretrieval结果列表
        """
        # 使用批处理模式
        logger.info("使用Reretrieval批处理模式")

        # 批量构建所有query的数据
        all_Reretrieval_data = []
        query_to_data_mapping = {}  # 用于映射query到data的索引

        for query_idx, query_solution in tqdm(enumerate(queries), desc="Preparing Reretrieval data for batch processing"):
            # TODO 现在Reretrieval约束编码分析的文本独立出来了，与最后生成分析的文本数可能不同了
            retrieved_passages = query_solution.docs[:self.global_config.Reretrieval_top_k]
            passage_triples = []

            # 从批量结果中获取当前query对应的数据
            for passage in retrieved_passages:
                passage_hash = compute_mdhash_id(passage, prefix="chunk-")
                if passage_hash in all_passage_triples:
                    passage_triples.extend(all_passage_triples[passage_hash])

            # 获取当前query的实体
            query_entities_original = all_query_entities_original.get(query_solution.question, [])
            query_entities_with_relation = all_query_entities_with_relation.get(query_solution.question, [])

            # 构建data
            data = {
                "id": f"{hash(query_solution.question)}",
                "question": query_solution.question,
                "docs": retrieved_passages,
                "q_entity": query_entities_with_relation,  # 带relation的entities用于图搜索
                "Reretrieval_entity": query_entities_original,  # 原始entities用于最终生成
                "graph": passage_triples,
                "choices": []
            }

            all_Reretrieval_data.append(data)
            query_to_data_mapping[query_solution.question] = query_idx

        # 批量进行Reretrieval预测
        logger.info(f"开始批量Reretrieval预测，共{len(all_Reretrieval_data)}个查询")
        from src.neocorrag.constrained_decoding.constrained_generate_api import Reretrieval_prediction_batch
        # TODO 现在的Reretrieval批处理函数有问题
        batch_size = 8  # 可以根据GPU内存调整

        # 为批处理优化三元组嵌入缓存
        batch_triple_embeddings_cache = {}
        if triple_embeddings_cache is not None and "dynamic_search" in self.global_config.Reretrieval_methods:
            # 收集所有批次数据中的三元组
            all_batch_triples = set()
            for data in all_Reretrieval_data:
                for triple in data.get("graph", []):
                    if isinstance(triple, (list, tuple)) and len(triple) >= 3:
                        triple_key = (triple[0], triple[1], triple[2])
                        all_batch_triples.add(triple_key)

            # 从全局缓存中筛选出批次相关的三元组
            for triple_key in all_batch_triples:
                if triple_key in triple_embeddings_cache:
                    batch_triple_embeddings_cache[triple_key] = triple_embeddings_cache[triple_key]

            logger.info(
                f"批处理模式: 从 {len(triple_embeddings_cache)} 个三元组中筛选出 {len(batch_triple_embeddings_cache)} 个相关三元组")

        try:
            if "dynamic_search" in self.global_config.Reretrieval_methods:
                all_Reretrieval_results = Reretrieval_prediction_batch(
                    all_Reretrieval_data,
                    input_builder,
                    self.Reretrieval_llm_model,
                    self.embedding_model,
                    batch_size=batch_size,
                    fact_embedding_store=self.fact_embedding_store,
                    enable_dynamic_search=True,
                    triple_embeddings_cache=batch_triple_embeddings_cache,
                    enable_top_control=self.global_config.dynamic_search_enable_top_control,
                    top_type=self.global_config.dynamic_search_top_type,
                    top_value=self.global_config.dynamic_search_top_value
                )
            else:
                all_Reretrieval_results = Reretrieval_prediction_batch(
                    all_Reretrieval_data,
                    input_builder,
                    self.Reretrieval_llm_model,
                    self.embedding_model,
                    batch_size=batch_size
                )
        except Exception as batch_e:
            logger.error(f"Batch Reretrieval prediction failed: {batch_e}")
            logger.info("Falling back to individual processing mode")
            # 降级到单个处理模式
            all_Reretrieval_results = []
            for data in all_Reretrieval_data:
                question = data.get("question", "")
                query_idx = query_to_data_mapping.get(question)
                if query_idx is not None:
                    logger.warning(f"Adding query to skip list due to batch failure: {question}")

        # 处理结果并记录跳过的查询
        for result in all_Reretrieval_results:
            if result.get("prediction", "") == "":
                question = result.get("question", "")
                if question in query_to_data_mapping:
                    query_idx = query_to_data_mapping[question]
                    logger.warning(f"Reretrieval prediction is empty for query: {question}, will use default method")

            # 添加passage信息到结果中
            question = result.get("question", "")
            if question in query_to_data_mapping:
                query_idx = query_to_data_mapping[question]
                if query_idx < len(queries):
                    retrieved_passages = queries[query_idx].docs[:self.global_config.Reretrieval_top_k]
                    result["passage"] = retrieved_passages

                    # 在批处理模式下也应用路径过滤
                    if self.global_config.enable_path_filter and result.get('prediction'):
                        try:
                            logger.debug(
                                f"批处理模式：应用路径过滤，查询: {question}, 原始路径数量: {len(result['prediction'])}")

                            # 保存原始路径（过滤前）
                            result['original_prediction'] = result['prediction'].copy()

                            # 准备路径过滤的输入参数
                            candidate_paths = result['prediction']
                            candidate_indices = list(range(len(candidate_paths)))
                            len_after_rerank = self.global_config.path_filter_top_k

                            # 调用路径过滤器
                            filtered_indices, filtered_paths, filter_metadata = self.path_filter.rerank(
                                query=question,
                                candidate_items=candidate_paths,
                                candidate_indices=candidate_indices,
                                len_after_rerank=len_after_rerank
                            )

                            # 更新result中的prediction（过滤后）
                            result['prediction'] = filtered_paths
                            result['path_filter_metadata'] = filter_metadata
                            result['path_filter_applied'] = True

                            logger.debug(
                                f"批处理模式：路径过滤完成，查询: {question}, 过滤后路径数量: {len(filtered_paths)}")

                        except Exception as e:
                            logger.warning(
                                f"批处理模式：路径过滤过程中出现错误，查询: {question}, 错误: {e}，使用原始路径")
                            # 如果过滤失败，标记并保持原始预测结果
                            result['original_prediction'] = result['prediction'].copy()
                            result['path_filter_applied'] = False
                            result['path_filter_error'] = str(e)
                    else:
                        # 如果未启用路径过滤，也保存原始路径信息
                        if result.get('prediction'):
                            result['original_prediction'] = result['prediction'].copy()
                        result['path_filter_applied'] = False
        return all_Reretrieval_results

    def get_passage_triples(self, passage: str) -> List[Tuple]:
        """
        获取指定passage对应的三元组

        逻辑：
        1. 先检查OpenIE文件是否存在，不存在则创建
        2. 在文件中查找passage_hash对应的三元组
        3. 如果找不到，则对passage重新进行OpenIE抽取
        4. 将新抽取的结果添加到文件中

        Args:
            passage: 段落文本

        Returns:
            三元组列表
        """
        # 计算passage的哈希ID
        passage_hash = compute_mdhash_id(passage, prefix="chunk-")

        try:
            # 步骤1: 检查OpenIE结果文件是否存在，不存在则创建
            if not os.path.isfile(self.openie_results_path):
                logger.info(f"OpenIE results file not found, creating new file: {self.openie_results_path}")
                # 创建空的OpenIE结果文件
                empty_openie_results = {
                    'docs': [],
                    'avg_ent_chars': 0,
                    'avg_ent_words': 0
                }
                with open(self.openie_results_path, 'w', encoding='utf-8') as f:
                    json.dump(empty_openie_results, f, ensure_ascii=False, indent=2)

            # 步骤2: 加载现有的OpenIE结果
            with open(self.openie_results_path, 'r', encoding='utf-8') as f:
                openie_results = json.load(f)

            all_openie_info = openie_results.get('docs', [])

            # 步骤3: 查找匹配的passage
            for openie_info in all_openie_info:
                # 计算当前openie_info的idx
                current_idx = openie_info.get('idx', None)

                # 如果找到匹配的passage
                if current_idx == passage_hash:
                    triples = openie_info.get('extracted_triples', [])

                    # 转换为元组格式
                    formatted_triples = []
                    for triple in triples:
                        if len(triple) >= 3:
                            formatted_triples.append((triple[0], triple[1], triple[2]))
                    logger.debug(f"Found {len(formatted_triples)} existing triples for passage: {passage}...")
                    return formatted_triples

            # 步骤4: 如果没有找到匹配的passage，进行重新抽取
            logger.info(f"No existing triples found for passage, performing OpenIE extraction: {passage}...")

            # 准备抽取数据
            passage_data = {passage_hash: {"content": passage}}

            # 调用OpenIE进行抽取
            ner_results_dict, triple_results_dict = self.openie.batch_openie(passage_data)

            # 获取抽取结果
            if passage_hash in triple_results_dict:
                triples = triple_results_dict[passage_hash].triples

                # 转换为元组格式
                formatted_triples = []
                for triple in triples:
                    if len(triple) >= 3:
                        formatted_triples.append((triple[0], triple[1], triple[2]))

                # 步骤5: 将新抽取的结果添加到OpenIE文件中
                new_openie_info = {
                    'idx': passage_hash,
                    'passage': passage,
                    'extracted_entities': ner_results_dict[
                        passage_hash].unique_entities if passage_hash in ner_results_dict else [],
                    'extracted_triples': triples
                }

                # 获取当前统计信息（在添加新数据之前）
                current_avg_chars = openie_results.get('avg_ent_chars', 0)
                current_avg_words = openie_results.get('avg_ent_words', 0)
                current_count = len(all_openie_info)  # 当前数量（添加新数据之前）

                # 添加到现有结果中
                all_openie_info.append(new_openie_info)

                # 重要：将更新后的列表重新赋值给openie_results
                openie_results['docs'] = all_openie_info

                # 增量更新统计信息
                # 计算新增数据的统计信息
                new_entities = new_openie_info['extracted_entities']
                if new_entities:
                    new_chars = sum(len(e) for e in new_entities)
                    new_words = sum(len(e.split()) for e in new_entities)
                    new_count = len(new_entities)

                    # 增量更新平均值
                    if current_count > 0:
                        # 新平均值 = (原平均值 * 原数量 + 新数据总和) / (原数量 + 新数量)
                        total_chars = current_avg_chars * current_count + new_chars
                        total_words = current_avg_words * current_count + new_words
                        total_entities = current_count + new_count

                        openie_results['avg_ent_chars'] = round(total_chars / total_entities, 4)
                        openie_results['avg_ent_words'] = round(total_words / total_entities, 4)
                    else:
                        # 如果是第一个数据
                        openie_results['avg_ent_chars'] = round(new_chars / new_count, 4)
                        openie_results['avg_ent_words'] = round(new_words / new_count, 4)

                # 保存更新后的结果
                with open(self.openie_results_path, 'w', encoding='utf-8') as f:
                    json.dump(openie_results, f, ensure_ascii=False, indent=2)

                logger.info(
                    f"Extracted and saved {len(formatted_triples)} new triples for passage: {passage}...")
                return formatted_triples
            else:
                logger.warning(f"Failed to extract triples for passage: {passage}...")
                return []
        except Exception as e:
            logger.warning(f"Error getting triples for passage: {e}")
            return []

    def get_query_entities(self, query: str) -> List[str]:
        """
        获取查询的命名实体

        逻辑：
        1. 先检查是否已经有缓存的实体结果
        2. 如果没有，则进行OpenIE抽取
        3. 缓存结果以避免重复抽取

        Args:
            query: 查询文本

        Returns:
            命名实体列表
        """
        # 计算query的哈希ID用于缓存
        query_hash = compute_mdhash_id(query, prefix="query-")

        try:
            # 步骤1: 检查OpenIE结果文件是否存在，不存在则创建
            if not os.path.isfile(self.openie_query_path):
                logger.info(f"OpenIE querys file not found, creating new file: {self.openie_query_path}")
                # 创建空的OpenIE结果文件
                empty_openie_querys = {
                    'querys': [],
                    'avg_ent_chars': 0,
                    'avg_ent_words': 0
                }
                with open(self.openie_query_path, 'w', encoding='utf-8') as f:
                    json.dump(empty_openie_querys, f, ensure_ascii=False, indent=2)

            with open(self.openie_query_path, 'r', encoding='utf-8') as f:
                openie_results = json.load(f)

            all_openie_info = openie_results.get('querys', [])

            # 查找是否已经有缓存的查询实体
            for openie_info in all_openie_info:
                if openie_info.get('idx') == query_hash:
                    entities = openie_info.get('extracted_entities', [])
                    if entities:  # 只有当实体列表不为空时才认为是有效的缓存
                        logger.debug(f"Found {len(entities)} cached entities for query: {query}...")
                        return entities
                    else:
                        logger.debug(f"Found empty entities for query: {query}, will reprocess...")
                        break  # 跳出循环，继续进行重新抽取

            # 如果没有缓存，进行OpenIE抽取
            logger.info(
                f"No cached entities found for query, performing OpenIE extraction: {query}...")

            # 准备抽取数据
            query_data = {query_hash: {"content": query}}

            # 调用OpenIE进行实体抽取
            ner_results_dict, triple_results_dict = self.openie.batch_openie(query_data,type="query")

            # 获取抽取结果
            if query_hash in ner_results_dict:
                entities = ner_results_dict[query_hash].unique_entities

                # 缓存结果到OpenIE文件中
                # 添加新的查询实体结果
                new_openie_info = {
                    'idx': query_hash,
                    'passage': query,  # 这里用passage字段存储query
                    'extracted_entities': entities,
                    'extracted_triples': triple_results_dict[
                        query_hash].triples if query_hash in triple_results_dict else []
                }

                # 获取当前统计信息（在添加新数据之前）
                current_avg_chars = openie_results.get('avg_ent_chars', 0)
                current_avg_words = openie_results.get('avg_ent_words', 0)
                current_count = len(all_openie_info)  # 当前数量（添加新数据之前）

                all_openie_info.append(new_openie_info)

                # 重要：将更新后的列表重新赋值给openie_results
                openie_results['querys'] = all_openie_info

                # 增量更新统计信息
                # 计算新增数据的统计信息
                new_entities = new_openie_info['extracted_entities']
                if new_entities:
                    new_chars = sum(len(e) for e in new_entities)
                    new_words = sum(len(e.split()) for e in new_entities)
                    new_count = len(new_entities)

                    # 增量更新平均值
                    if current_count > 0:
                        # 新平均值 = (原平均值 * 原数量 + 新数据总和) / (原数量 + 新数量)
                        total_chars = current_avg_chars * current_count + new_chars
                        total_words = current_avg_words * current_count + new_words
                        total_entities = current_count + new_count

                        openie_results['avg_ent_chars'] = round(total_chars / total_entities, 4)
                        openie_results['avg_ent_words'] = round(total_words / total_entities, 4)
                    else:
                        # 如果是第一个数据
                        openie_results['avg_ent_chars'] = round(new_chars / new_count, 4)
                        openie_results['avg_ent_words'] = round(new_words / new_count, 4)

                # 保存更新后的结果
                with open(self.openie_query_path, 'w', encoding='utf-8') as f:
                    json.dump(openie_results, f, ensure_ascii=False, indent=2)

                logger.info(f"Extracted and cached {len(entities)} entities for query: {query}...")
                return entities
            else:
                logger.warning(f"Failed to extract entities for query: {query}...")
                return []

        except Exception as e:
            logger.warning(f"Error getting entities for query: {e}")
            return []

    def save_Reretrieval_results(self, Reretrieval_results: List[Dict],Reretrieval_model,way="beam"):
        """
        保存Reretrieval结果到本地文件

        Args:
            Reretrieval_results: Reretrieval结果列表
        """
        try:
            # 构建Reretrieval方法相关的文件名后缀
            methods_suffix = self._build_Reretrieval_methods_suffix()
            
            # 构建保存路径
            base_filename = f"Reretrieval_results_{self.global_config.dataset}_{self.global_config.llm_name.split('/')[-1].replace('/', '_')}_{way}_{self.global_config.Reretrieval_top_k}_{Reretrieval_model.split('/')[-1].replace('/', '_')}"
            
            if methods_suffix:
                filename = f"{base_filename}_{methods_suffix}.json"
            else:
                filename = f"{base_filename}.json"
                
            save_path = os.path.join(self.global_config.save_dir, filename)

            # 处理需要序列化的数据
            def convert_to_serializable(obj):
                if isinstance(obj, set):
                    return list(obj)
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, (np.ndarray, np.generic)):
                    return obj.tolist()
                return obj

            # 保存结果
            save_data = {
                'Reretrieval_results': convert_to_serializable(Reretrieval_results),
                'dataset': self.global_config.dataset,
                'model_name': self.global_config.llm_name,
                'timestamp': datetime.now().isoformat()
            }

            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)

            logger.info(f"Reretrieval结果已保存到：{save_path}")

        except Exception as e:
            logger.error(f"保存Reretrieval结果时出错：{e}")
            logger.error(f"无法序列化的数据类型：{type(e.__cause__) if hasattr(e, '__cause__') else '未知'}")

    def load_retrieval_results(self, queries: List[str],result_file_name: str = None) -> Tuple[List[QuerySolution], Dict, Dict]:
        """
        从已保存的JSON文件中加载检索结果。

        参数:
            queries: List[str], 查询列表

        返回:
            Tuple[List[QuerySolution], Dict, Dict]:
                - 包含检索结果的QuerySolution对象列表
                - 整体检索结果
                - 重排序日志
        """
        #TODO 构建检索结果文件路径 self.global_config.save_dir文件夹下的
        # path = os.path.join(
        #     self.global_config.save_dir,
        #     f"retrieval_results_{self.global_config.embedding_model_name.split('/')[-1]}_{self.global_config.llm_name.replace('/', '_')}_{self.global_config.linking_top_k}_{self.global_config.retrieval_top_k}.json"
        # )
        path = os.path.join(
            self.global_config.save_dir,
            result_file_name
                    )

        try:
            with open(path, 'r', encoding='utf-8') as f:
                retrieval_data = json.load(f)

            # 将检索结果转换为QuerySolution对象
            queries_solutions = []
            for query, result in zip(queries, retrieval_data['retrieval_results']):
                query_solution = QuerySolution(
                    question=query,
                    docs=result['docs'],
                    doc_scores=np.array(result['doc_scores'])
                )
                queries_solutions.append(query_solution)

            return queries_solutions, retrieval_data['overall_retrieval_result'], retrieval_data['rerank_logs']

        except Exception as e:
            logger.error(f"加载检索结果时出错：{e}")
            raise
    def add_fact_edges(self, chunk_ids: List[str], chunk_triples: List[Tuple]):
        """
        将给定三元组的事实边添加到图中。

        该方法处理三元组块，计算实体和关系的唯一标识符，
        并更新各种内部统计信息以构建和维护图结构。
        实体基于它们的关系被唯一标识和链接。

        参数:
            chunk_ids: List[str]
                正在处理的块的唯一标识符列表。
            chunk_triples: List[Tuple]
                要处理的三元组列表。每个三元组由主语、谓语和宾语组成。

        异常:
            在提供的函数逻辑中不会显式抛出异常。
        """

        if "name" in self.graph.vs:
            #获取的是图组成的name类型集合？这个获取是不是有一点不对？
            #TODO 得debug好好看看到底是什么东西？怎么感觉更像是node的v_hash_id这种东西
            current_graph_nodes = set(self.graph.vs["name"])
        else:
            current_graph_nodes = set()

        logger.info(f"Adding OpenIE triples to graph.")

        for chunk_key, triples in tqdm(zip(chunk_ids, chunk_triples)):
            entities_in_chunk = set()

            if chunk_key not in current_graph_nodes:
                for triple in triples:
                    triple = tuple(triple)
                    fact_key = compute_mdhash_id(content=str(triple), prefix=("fact-"))# triple ="('苹果', '是', '水果')"结果类似：fact-7a8b9c0d1e2f3g4h5i6j7k8l9m0n1o2p
                    node_key = compute_mdhash_id(content=triple[0], prefix=("entity-"))
                    node_2_key = compute_mdhash_id(content=triple[2], prefix=("entity-"))

                    self.node_to_node_stats[(node_key, node_2_key)] = self.node_to_node_stats.get(
                        (node_key, node_2_key), 0.0) + 1
                    self.node_to_node_stats[(node_2_key, node_key)] = self.node_to_node_stats.get(
                        (node_2_key, node_key), 0.0) + 1

                    entities_in_chunk.add(node_key)
                    entities_in_chunk.add(node_2_key)

                for node in entities_in_chunk:
                    self.ent_node_to_num_chunk[node] = self.ent_node_to_num_chunk.get(node, 0) + 1

    def add_passage_edges(self, chunk_ids: List[str], chunk_triple_entities: List[List[str]]):
        """
        添加连接段落节点和短语节点的边到图中。

        该方法负责遍历块标识符列表及其对应的三元组实体。
        它计算并添加段落节点（由块标识符定义）和短语节点
        （由三元组实体的计算唯一哈希ID定义）之间的新边。
        该方法还更新节点到节点统计映射并记录新添加的段落节点数量。

        参数:
            chunk_ids : List[str]
                表示图中段落节点的标识符列表。
            chunk_triple_entities : List[List[str]]
                列表的列表，其中每个子列表包含与chunk_ids列表中相应块关联的实体（字符串）。

        返回:
            int
                添加到图中的新段落节点数量。
        """

        if "name" in self.graph.vs.attribute_names():
            current_graph_nodes = set(self.graph.vs["name"])
        else:
            current_graph_nodes = set()

        num_new_chunks = 0

        logger.info(f"Connecting passage nodes to phrase nodes.")

        for idx, chunk_key in tqdm(enumerate(chunk_ids)):

            if chunk_key not in current_graph_nodes:
                #遍历每个未添加过的chunk中的实体列表
                for chunk_ent in chunk_triple_entities[idx]:
                    node_key = compute_mdhash_id(chunk_ent, prefix="entity-")
                    #构建实体与chunk的边，权重即为该实体于chunk中存在的数量
                    self.node_to_node_stats[(chunk_key, node_key)] = 1.0

                num_new_chunks += 1

        return num_new_chunks

    def add_synonymy_edges(self):
        """
        在图中添加同义边，以增强节点之间的连通性。

        功能：
            - 获取所有节点的嵌入，并进行KNN搜索以找到相似节点。
            - 根据相似度阈值识别同义节点，并添加边表示同义关系。
            - 更新node_to_node_stats以存储节点间的关系分数。

        属性：
            entity_id_to_row: dict，每个实体ID到其对应行数据的映射。
            entity_embedding_store: 管理实体相关文本和嵌入的检索。
            global_config: 配置对象，定义同义边相关参数。
            node_to_node_stats: dict，存储节点间关系分数。
        """
        logger.info(f"Expanding graph with synonymy edges")

        # 获取所有实体节点的文本和嵌入
        self.entity_id_to_row = self.entity_embedding_store.get_text_for_all_rows()
        entity_node_keys = list(self.entity_id_to_row.keys())

        logger.info(f"Performing KNN retrieval for each phrase nodes ({len(entity_node_keys)}).")

        entity_embs = self.entity_embedding_store.get_embeddings(entity_node_keys)

        # 仅在新插入的短语节点和存储中的所有短语节点之间构建同义边，以减少增量图更新的成本
        query_node_key2knn_node_keys = retrieve_knn(
            query_ids=entity_node_keys,  # 查询实体ID列表
            key_ids=entity_node_keys,  # 目标实体ID列表
            query_vecs=entity_embs,  # 查询实体嵌入向量
            key_vecs=entity_embs,  # 目标实体嵌入向量
            k=self.global_config.synonymy_edge_topk,  # 每个实体返回的最相似实体数量
            query_batch_size=self.global_config.synonymy_edge_query_batch_size,  # 查询批处理大小
            key_batch_size=self.global_config.synonymy_edge_key_batch_size  # 目标批处理大小
        )

        num_synonym_triple = 0
        synonym_candidates = []  # [(node key, [(synonym node key, corresponding score), ...]), ...]

        #对每个实体节点，遍历其其Top100的相似实体，并添加边表示同义关系。
        for node_key in tqdm(query_node_key2knn_node_keys.keys(), total=len(query_node_key2knn_node_keys)):
            synonyms = []

            entity = self.entity_id_to_row[node_key]["content"]

            if len(re.sub('[^A-Za-z0-9]', '', entity)) > 2:
                nns = query_node_key2knn_node_keys[node_key]

                num_nns = 0
                for nn, score in zip(nns[0], nns[1]):
                    if score < self.global_config.synonymy_edge_sim_threshold or num_nns > 100:
                        break
                    nn_phrase = self.entity_id_to_row[nn]["content"]

                    if nn != node_key and nn_phrase != '':
                        sim_edge = (node_key, nn)
                        synonyms.append((nn, score))
                        num_synonym_triple += 1
                        #TODO 直接以相似度分数进行替换？
                        self.node_to_node_stats[sim_edge] = score  # 需要认真讨论这一点
                        num_nns += 1

            synonym_candidates.append((node_key, synonyms))

    def load_existing_openie(self, chunk_keys: List[str]) -> Tuple[List[dict], Set[str]]:
        """
        加载已有的OpenIE结果，并与新内容合并，同时标准化索引。

        功能：
            - 如果文件存在且未配置为从头初始化，则加载已有结果。
            - 标准化OpenIE文件的索引。
            - 返回已加载的OpenIE信息和需要保存或处理的块键。

        参数：
            chunk_keys: List[str]，表示待处理内容的块键列表。
        返回：
            Tuple[List[dict], Set[str]]，包含已加载的OpenIE信息和待处理的块键集合。
        """

        # 如果文件存在，则合并已有的OpenIE结果
        chunk_keys_to_save = set()

        if not self.global_config.force_openie_from_scratch and os.path.isfile(self.openie_results_path):
            openie_results = json.load(open(self.openie_results_path))
            all_openie_info = openie_results.get('docs', [])

            # 标准化OpenIE文件的索引，强制性重新标准化索引？？？
            renamed_openie_info = []
            for openie_info in all_openie_info:
                openie_info['idx'] = compute_mdhash_id(openie_info['passage'], 'chunk-')
                renamed_openie_info.append(openie_info)

            all_openie_info = renamed_openie_info

            existing_openie_keys = set([info['idx'] for info in all_openie_info])

            for chunk_key in chunk_keys:
                if chunk_key not in existing_openie_keys:
                    chunk_keys_to_save.add(chunk_key)
        else:
            all_openie_info = []
            chunk_keys_to_save = chunk_keys

        return all_openie_info, chunk_keys_to_save

    def merge_openie_results(self,
                             all_openie_info: List[dict],
                             chunks_to_save: Dict[str, dict],
                             ner_results_dict: Dict[str, NerRawOutput],
                             triple_results_dict: Dict[str, TripleRawOutput]) -> List[dict]:
        """
        合并OpenIE抽取结果与原文内容和元数据。

        功能：
            - 将NER和三元组抽取结果与原文块内容合并。
            - 组织为统一结构，便于后续存储或处理。
        参数：
            all_openie_info: List[dict]，用于存放所有块的合并结果。
            chunks_to_save: Dict[str, dict]，待处理的块内容。
            ner_results_dict: Dict[str, NerRawOutput]，NER抽取结果。
            triple_results_dict: Dict[str, TripleRawOutput]，三元组抽取结果。
        返回：
            List[dict]，合并后的OpenIE信息列表。
        """

        for chunk_key, row in chunks_to_save.items():
            passage = row['content']
            #TODO 以区块为字典key,对应文本和抽取的命名实体和三元组
            chunk_openie_info = {'idx': chunk_key, 'passage': passage,
                                 'extracted_entities': ner_results_dict[chunk_key].unique_entities,
                                 'extracted_triples': triple_results_dict[chunk_key].triples}
            all_openie_info.append(chunk_openie_info)

        return all_openie_info

    def save_openie_results(self, all_openie_info: List[dict]):
        """
        统计并保存OpenIE抽取的实体信息到JSON文件。

        功能：
            - 计算抽取实体的平均字符数和平均词数。
            - 将统计信息和OpenIE结果写入指定文件。
        参数：
            all_openie_info: List[dict]，每个字典包含OpenIE抽取信息。
        """

        sum_phrase_chars = sum([len(e) for chunk in all_openie_info for e in chunk['extracted_entities']])
        sum_phrase_words = sum([len(e.split()) for chunk in all_openie_info for e in chunk['extracted_entities']])
        num_phrases = sum([len(chunk['extracted_entities']) for chunk in all_openie_info])

        if len(all_openie_info) > 0:
            openie_dict = {'docs': all_openie_info, 'avg_ent_chars': round(sum_phrase_chars / num_phrases, 4),
                           'avg_ent_words': round(sum_phrase_words / num_phrases, 4)}
            with open(self.openie_results_path, 'w') as f:
                json.dump(openie_dict, f)
            logger.info(f"OpenIE results saved to {self.openie_results_path}")

    def augment_graph(self):
        """
        增强图结构：添加新节点和新边。
        目标：完成知识图谱的构建，包括节点和边的添加，并保存图结构信息。
        """
        # 添加新节点到图中
        self.add_new_nodes()
        # 添加新边到图中
        self.add_new_edges()

        # 记录图构建完成信息
        logger.info(f"Graph construction completed!")
        # 打印图的统计信息
        print(self.get_graph_info())

    def add_new_nodes(self):
        """
        从实体和段落嵌入存储中添加新节点到图。
        目标：将新的实体和段落节点添加到图中，避免重复添加。
        """
        # 获取图中已存在的节点，以name为键
        existing_nodes = {v["name"]: v for v in self.graph.vs if "name" in v.attributes()}

        # 获取所有实体节点和段落节点的信息
        entity_nodes = self.entity_embedding_store.get_text_for_all_rows()
        passage_nodes = self.chunk_embedding_store.get_text_for_all_rows()

        # 合并实体和段落节点
        nodes = entity_nodes
        nodes.update(passage_nodes)

        # 准备新节点的属性
        new_nodes = {}
        for node_id, node in nodes.items():
            # 为每个节点添加name属性
            node['name'] = node_id
            # 只处理不存在的节点
            if node_id not in existing_nodes:
                # 收集节点的所有属性
                for k, v in node.items():
                    if k not in new_nodes:
                        new_nodes[k] = []
                    new_nodes[k].append(v)

        # 如果有新节点，批量添加到图中
        if len(new_nodes) > 0:
            self.graph.add_vertices(n=len(next(iter(new_nodes.values()))), attributes=new_nodes)

    def add_new_edges(self):
        """
        从node_to_node_stats中处理并添加边到图对象。
        目标：构建图的边结构，确保边的有效性，并添加带权重的边。
        """
        # 初始化邻接表和逆邻接表，这两个表很奇怪，没有被使用过
        graph_adj_list = defaultdict(dict)
        graph_inverse_adj_list = defaultdict(dict)

        # 准备边的源节点、目标节点和元数据
        edge_source_node_keys = []
        edge_target_node_keys = []
        edge_metadata = []

        # 处理所有节点对之间的统计信息
        for edge, weight in self.node_to_node_stats.items():
            # 跳过自环边
            if edge[0] == edge[1]: continue

            # 更新邻接表
            graph_adj_list[edge[0]][edge[1]] = weight
            graph_inverse_adj_list[edge[1]][edge[0]] = weight

            # 收集边信息
            edge_source_node_keys.append(edge[0])
            edge_target_node_keys.append(edge[1])
            edge_metadata.append({
                "weight": weight
            })

        # 准备有效的边和权重
        valid_edges, valid_weights = [], {"weight": []}
        # 获取当前图中所有节点的ID
        current_node_ids = set(self.graph.vs["name"])

        # 验证并添加有效边，但没有做重复边的验证吧（不需要做，因为边的权重本来就是叠加算来的）
        for source_node_id, target_node_id, edge_d in zip(edge_source_node_keys, edge_target_node_keys, edge_metadata):
            # 确保源节点和目标节点都在图中
            if source_node_id in current_node_ids and target_node_id in current_node_ids:
                valid_edges.append((source_node_id, target_node_id))
                weight = edge_d.get("weight", 1.0)
                valid_weights["weight"].append(weight)
            else:
                logger.warning(f"Edge {source_node_id} -> {target_node_id} is not valid.")

        # 批量添加有效边到图中
        self.graph.add_edges(
            valid_edges,
            attributes=valid_weights
        )

    def save_igraph(self):
        """
        保存图结构到GraphML文件。
        目标：将构建好的知识图谱持久化存储，便于后续使用。
        """
        # 记录图的节点和边数量
        logger.info(
            f"Writing graph with {len(self.graph.vs())} nodes, {len(self.graph.es())} edges"
        )
        # 将图保存为GraphML格式
        self.graph.write_graphml(self._graphml_xml_file)
        logger.info(f"Saving graph completed!")

    def get_graph_info(self) -> Dict:
        """
        获取图的详细信息，包括节点数、三元组数及其分类。

        功能：
            - 统计短语节点、段落节点、总节点数。
            - 统计抽取三元组、包含段落节点的三元组、同义三元组和总三元组数。
        返回：
            Dict，包含各类统计信息。
        """
        graph_info = {}

        # get # of phrase nodes
        phrase_nodes_keys = self.entity_embedding_store.get_all_ids()
        graph_info["num_phrase_nodes"] = len(set(phrase_nodes_keys))

        # get # of passage nodes
        passage_nodes_keys = self.chunk_embedding_store.get_all_ids()
        graph_info["num_passage_nodes"] = len(set(passage_nodes_keys))

        # get # of total nodes
        graph_info["num_total_nodes"] = graph_info["num_phrase_nodes"] + graph_info["num_passage_nodes"]

        # get # of extracted triples
        graph_info["num_extracted_triples"] = len(self.fact_embedding_store.get_all_ids())

        num_triples_with_passage_node = 0
        passage_nodes_set = set(passage_nodes_keys)
        num_triples_with_passage_node = sum(
            1 for node_pair in self.node_to_node_stats
            if node_pair[0] in passage_nodes_set or node_pair[1] in passage_nodes_set
        )
        graph_info['num_triples_with_passage_node'] = num_triples_with_passage_node

        graph_info['num_synonymy_triples'] = len(self.node_to_node_stats) - graph_info[
            "num_extracted_triples"] - num_triples_with_passage_node

        # get # of total triples
        graph_info["num_total_triples"] = len(self.node_to_node_stats)

        return graph_info

    def prepare_retrieval_objects(self):
        """
        为快速检索准备内存对象和属性，如嵌入数据和图关系，确保与底层图结构一致。
        """

        logger.info("Preparing for fast retrieval.")

        logger.info("Loading keys.")
        self.query_to_embedding: Dict = {'triple': {}, 'passage': {}}

        self.entity_node_keys: List = list(self.entity_embedding_store.get_all_ids()) # a list of phrase node keys
        self.passage_node_keys: List = list(self.chunk_embedding_store.get_all_ids()) # a list of passage node keys
        self.fact_node_keys: List = list(self.fact_embedding_store.get_all_ids())

        assert len(self.entity_node_keys) + len(self.passage_node_keys) == self.graph.vcount()

        igraph_name_to_idx = {node["name"]: idx for idx, node in enumerate(self.graph.vs)} # from node key to the index in the backbone graph
        self.node_name_to_vertex_idx = igraph_name_to_idx
        self.entity_node_idxs = [igraph_name_to_idx[node_key] for node_key in self.entity_node_keys] # a list of backbone graph node index
        self.passage_node_idxs = [igraph_name_to_idx[node_key] for node_key in self.passage_node_keys] # a list of backbone passage node index

        logger.info("Loading embeddings.")
        self.entity_embeddings = np.array(self.entity_embedding_store.get_embeddings(self.entity_node_keys))
        self.passage_embeddings = np.array(self.chunk_embedding_store.get_embeddings(self.passage_node_keys))

        self.fact_embeddings = np.array(self.fact_embedding_store.get_embeddings(self.fact_node_keys))

        self.ready_to_retrieve = True

    def get_query_embeddings(self, queries: List[str] | List[QuerySolution]):
        """
        获取查询的嵌入并更新内部映射。
        目标：为查询生成两种不同的嵌入表示：
            1. 用于与事实（三元组）匹配的嵌入
            2. 用于与段落匹配的嵌入
        功能：
            - 检查每个查询是否已存在于嵌入映射中。
            - 若不存在则编码并存储。
        参数：
            queries: List[str] 或 List[QuerySolution]，查询字符串或QuerySolution对象列表。
        """

        all_query_strings = []
        for query in queries:
            # 处理QuerySolution对象
            if isinstance(query, QuerySolution) and (
                    query.question not in self.query_to_embedding['triple'] or query.question not in
                    self.query_to_embedding['passage']):
                all_query_strings.append(query.question)
            # 处理普通字符串查询，但如果是内部有的语句为何就直接跳过
            # 后续get_fact_scores，会有直接从已缓存的嵌入中去取，因此已有的无需再处理
            elif query not in self.query_to_embedding['triple'] or query not in self.query_to_embedding['passage']:
                all_query_strings.append(query)

        if len(all_query_strings) > 0:
            # get all query embeddings
            # 为事实匹配生成嵌入
            logger.info(f"Encoding {len(all_query_strings)} queries for query_to_fact.")
            query_embeddings_for_triple = self.embedding_model.batch_encode(all_query_strings,
                                                                            instruction=get_query_instruction('query_to_fact'),
                                                                            norm=True) # 进行向量归一化
            # 存储嵌入结果
            for query, embedding in zip(all_query_strings, query_embeddings_for_triple):
                self.query_to_embedding['triple'][query] = embedding

            # 为段落匹配生成嵌入-就是传统的向量匹配？
            logger.info(f"Encoding {len(all_query_strings)} queries for query_to_passage.")
            query_embeddings_for_passage = self.embedding_model.batch_encode(all_query_strings,
                                                                             instruction=get_query_instruction('query_to_passage'),
                                                                             norm=True)# 进行向量归一化
            # 存储嵌入结果
            for query, embedding in zip(all_query_strings, query_embeddings_for_passage):
                self.query_to_embedding['passage'][query] = embedding

    def get_fact_scores(self, query: str) -> np.ndarray:
        """
        计算给定查询与已存储事实嵌入的归一化相似度分数。

        参数：
            query: str，输入查询文本。
        返回：
            np.ndarray，归一化的相似度分数数组。
        """
        query_embedding = self.query_to_embedding['triple'].get(query, None)
        if query_embedding is None:
            query_embedding = self.embedding_model.batch_encode(query,
                                                                instruction=get_query_instruction('query_to_fact'),
                                                                norm=True)
        #TODO 使用点积计算的相似度之后是否需要修改
        query_fact_scores = np.dot(self.fact_embeddings, query_embedding.T) # shape: (#facts, )
        query_fact_scores = np.squeeze(query_fact_scores) if query_fact_scores.ndim == 2 else query_fact_scores
        query_fact_scores = min_max_normalize(query_fact_scores)

        return query_fact_scores

    def dense_passage_retrieval(self, query: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        基于密集嵌入的段落检索，返回相关文档的排序结果。

        参数：
            query: str，输入查询。
        返回：
            Tuple[np.ndarray, np.ndarray]，排序后的文档ID和归一化分数。
        """
        query_embedding = self.query_to_embedding['passage'].get(query, None)
        if query_embedding is None:
            query_embedding = self.embedding_model.batch_encode(query,
                                                                instruction=get_query_instruction('query_to_passage'),
                                                                norm=True)
        query_doc_scores = np.dot(self.passage_embeddings, query_embedding.T)
        query_doc_scores = np.squeeze(query_doc_scores) if query_doc_scores.ndim == 2 else query_doc_scores
        query_doc_scores = min_max_normalize(query_doc_scores)

        sorted_doc_ids = np.argsort(query_doc_scores)[::-1]
        sorted_doc_scores = query_doc_scores[sorted_doc_ids.tolist()]
        return sorted_doc_ids, sorted_doc_scores


    def get_top_k_weights(self,
                          link_top_k: int,
                          all_phrase_weights: np.ndarray,
                          linking_score_map: Dict[str, float]) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        仅保留linking_score_map中排名前link_top_k的短语权重，其余权重置为0。

        参数：
            link_top_k: int，保留的短语数量。
            all_phrase_weights: np.ndarray，所有短语的权重。
            linking_score_map: Dict[str, float]，短语及其分数映射。
        返回：
            Tuple[np.ndarray, Dict[str, float]]，过滤后的权重数组和分数映射。
        """
        # choose top ranked nodes in linking_score_map
        #只取前link_top_k个节点的相似度分数
        linking_score_map = dict(sorted(linking_score_map.items(), key=lambda x: x[1], reverse=True)[:link_top_k])

        #节点于区块的权重也只取前面link_top_k个
        # only keep the top_k phrases in all_phrase_weights
        top_k_phrases = set(linking_score_map.keys())
        top_k_phrases_keys = set(
            [compute_mdhash_id(content=top_k_phrase, prefix="entity-") for top_k_phrase in top_k_phrases])

        for phrase_key in self.node_name_to_vertex_idx:
            if phrase_key not in top_k_phrases_keys:
                phrase_id = self.node_name_to_vertex_idx.get(phrase_key, None)
                if phrase_id is not None:
                    all_phrase_weights[phrase_id] = 0.0

        assert np.count_nonzero(all_phrase_weights) == len(linking_score_map.keys())
        return all_phrase_weights, linking_score_map

    def graph_search_with_fact_entities(self, query: str,
                                        link_top_k: int,
                                        query_fact_scores: np.ndarray,
                                        top_k_facts: List[Tuple],
                                        top_k_fact_indices: List[str],
                                        passage_node_weight: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        基于事实相关性和个性化PageRank的文档检索与排序。

        参数：
            query: str，输入查询。
            link_top_k: int，参与下游处理的短语数量。
            query_fact_scores: np.ndarray，事实与查询的相似度分数。
            top_k_facts: List[Tuple]，排名靠前的事实三元组。
            top_k_fact_indices: List[str]，对应的事实索引。存储的是三元组的唯一标识
            passage_node_weight: float，段落节点分数权重。 这个权重？
        返回：
            Tuple[np.ndarray, np.ndarray]，排序后的文档ID和分数。
        """
        #Assigning phrase weights based on selected facts from previous steps.
        # 1. 初始化数据结构
        linking_score_map = {}  # 存储短语到事实平均分数的映射
        phrase_scores = {}      # 存储每个短语的所有事实分数
        phrase_weights = np.zeros(len(self.graph.vs['name']))  # 初始化短语权重数组
        passage_weights = np.zeros(len(self.graph.vs['name'])) # 初始化段落权重数组

        # 2. 处理事实三元组，计算短语权重
        for rank, f in enumerate(top_k_facts):
            # 获取三元组的主语、谓语、宾语
            subject_phrase = f[0].lower()
            predicate_phrase = f[1].lower()
            object_phrase = f[2].lower()
            # 获取事实分数
            #top_k_fact_indices[rank]：获取当前处理的三元组的唯一标识
            #query_fact_scores[...]：使用这个标识作为索引，获取对应的相似度分数
            #
            fact_score = query_fact_scores[
                top_k_fact_indices[rank]] if query_fact_scores.ndim > 0 else query_fact_scores

            # 处理主语和宾语短语
            for phrase in [subject_phrase, object_phrase]:
                # 计算短语的哈希ID
                phrase_key = compute_mdhash_id(
                    content=phrase,
                    prefix="entity-"
                )
                # 2.2 获取短语在图中的节点ID
                phrase_id = self.node_name_to_vertex_idx.get(phrase_key, None)

                if phrase_id is not None:
                    # 2.3 设置基础权重（使用事实的相似度分数）
                    # 设置短语权重，并考虑出现频率
                    phrase_weights[phrase_id] = fact_score
                    # 2.4 考虑短语出现频率进行归一化
                    if self.ent_node_to_num_chunk[phrase_key] != 0:
                        phrase_weights[phrase_id] /= self.ent_node_to_num_chunk[phrase_key]
                # 记录短语分数
                if phrase not in phrase_scores:
                    phrase_scores[phrase] = []
                phrase_scores[phrase].append(fact_score)#这里是对实体在不同三元组中的分数都一一记录？

        # 3. 计算每个短语的平均分数
        for phrase, scores in phrase_scores.items():
            linking_score_map[phrase] = float(np.mean(scores))

        if link_top_k:
            phrase_weights, linking_score_map = self.get_top_k_weights(link_top_k,
                                                                           phrase_weights,
                                                                           linking_score_map)  # at this stage, the length of linking_scope_map is determined by link_top_k
        #TODO 前面是通过三元组获取事实相关分数  现在获取段落文本块的向量分数
        #Get passage scores according to chosen dense retrieval model
        # 4. 获取段落分数
        #TODO 目前是直接计算张量点积
        dpr_sorted_doc_ids, dpr_sorted_doc_scores = self.dense_passage_retrieval(query)
        # 2. 归一化分数
        normalized_dpr_sorted_scores = min_max_normalize(dpr_sorted_doc_scores)
        # 5. 处理每个段落的权重
        for i, dpr_sorted_doc_id in enumerate(dpr_sorted_doc_ids.tolist()):
            # 3.1 获取段落节点信息
            passage_node_key = self.passage_node_keys[dpr_sorted_doc_id]
            passage_dpr_score = normalized_dpr_sorted_scores[i]
            passage_node_id = self.node_name_to_vertex_idx[passage_node_key]
            # 3.2设置段落权重，考虑权重系数
            passage_weights[passage_node_id] = passage_dpr_score * passage_node_weight
            passage_node_text = self.chunk_embedding_store.get_row(passage_node_key)["content"]
            linking_score_map[passage_node_text] = passage_dpr_score * passage_node_weight

        # 6. 合并短语和段落权重
        # 最终节点权重 = 短语节点权重 + 段落节点权重，这里是不同节点的权重统计其实，不是同节点的权重相加，
        #Combining phrase and passage scores into one array for PPR
        node_weights = phrase_weights + passage_weights

        #Recording top 30 facts in linking_score_map，为何最多也只取这么多
        if len(linking_score_map) > 30:
            linking_score_map = dict(sorted(linking_score_map.items(), key=lambda x: x[1], reverse=True)[:30])

        assert sum(node_weights) > 0, f'No phrases found in the graph for the given facts: {top_k_facts}'

        # 7. 运行个性化PageRank算法
        #Running PPR algorithm based on the passage and phrase weights previously assigned
        ppr_sorted_doc_ids, ppr_sorted_doc_scores = self.run_ppr(node_weights, damping=self.global_config.damping)

        assert len(ppr_sorted_doc_ids) == len(
            self.passage_node_idxs), f"Doc prob length {len(ppr_sorted_doc_ids)} != corpus length {len(self.passage_node_idxs)}"

        return ppr_sorted_doc_ids, ppr_sorted_doc_scores


    def rerank_facts(self, query: str, query_fact_scores: np.ndarray):
        """
        对候选事实进行重排序，返回重排序后的索引、三元组和日志。

        参数：
            query: str，输入查询。
            query_fact_scores: np.ndarray，事实与查询的分数。
        返回：
            Tuple[List[int], List[Tuple], dict]，重排序后的索引、三元组和日志。
        """

        # 1. 获取配置参数
        link_top_k: int = self.global_config.linking_top_k

        # 2. 获取候选事实索引
        # 对相似度分数排序，取前link_top_k个，并反转顺序（从高到低）
        candidate_fact_indices = np.argsort(query_fact_scores)[-link_top_k:][::-1].tolist()

        # 3. 获取事实ID和内容
        # 将索引转换为实际的事实ID
        real_candidate_fact_ids = [self.fact_node_keys[idx] for idx in candidate_fact_indices]
        # 从存储中获取事实内容
        fact_row_dict = self.fact_embedding_store.get_rows(real_candidate_fact_ids)
        # 将内容转换为三元组格式
        candidate_facts = [eval(fact_row_dict[id]['content']) for id in real_candidate_fact_ids]

        # 4. 使用DSPyFilter进行重排序
        top_k_fact_indices, top_k_facts, reranker_dict = self.rerank_filter(
            query,
            candidate_facts,
            candidate_fact_indices,
            len_after_rerank=link_top_k
        )

        # 5. 记录重排序日志
        rerank_log = {
            'facts_before_rerank': candidate_facts,  # 重排序前的事实
            'facts_after_rerank': top_k_facts        # 重排序后的事实
        }

        return top_k_fact_indices, top_k_facts, rerank_log

    def run_ppr(self,
                reset_prob: np.ndarray,
                damping: float =0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        在图上运行个性化PageRank算法，计算文档节点的相关性分数。

        参数：
            reset_prob: np.ndarray，节点的重置概率分布。
            damping: float，PageRank阻尼系数。
        返回：
            Tuple[np.ndarray, np.ndarray]，排序后的文档节点ID和分数。
        """

        if damping is None: damping = 0.5 # for potential compatibility
        reset_prob = np.where(np.isnan(reset_prob) | (reset_prob < 0), 0, reset_prob)
        pagerank_scores = self.graph.personalized_pagerank(
            vertices=range(len(self.node_name_to_vertex_idx)),
            damping=damping,
            directed=False,
            weights='weight',
            reset=reset_prob,
            implementation='prpack'
        )

        doc_scores = np.array([pagerank_scores[idx] for idx in self.passage_node_idxs])
        sorted_doc_ids = np.argsort(doc_scores)[::-1]
        sorted_doc_scores = doc_scores[sorted_doc_ids.tolist()]

        return sorted_doc_ids, sorted_doc_scores

    def generate_chain_only(self,
                            test_LLM_name="None",
                            generation_mode: str = 'greedy',
                            k: int = 1,
                            generate_method: str = 'gcd',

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


        #解析所有参数
        args, unknown_args = argparser.parse_known_args()

        self.gcd_llm_model = LLM(args)

        print("Prepare pipline for inference...")
        self.gcd_llm_model.prepare_for_inference()  # 这里加载模型
        # 步骤4: 初始化输入构建器
        input_builder = PathGenerationWithAnswerPromptBuilder(
            self.gcd_llm_model.tokenizer,
            args.prompt_mode,
            index_path_length=args.index_path_length,
            undirected=args.undirected,
            add_rule=args.add_rule,
            gcd_methods=self.global_config.gcd_methods,
            use_path_tags=self.global_config.use_path_tags
        )

    def rag_qa_Reretrieval(self,
                           queries: List[str],
                           gold_docs: List[List[str]] = None,
                           docs_type: str = None,
                           gold_answers: List[List[str]] = None,
                           Reretrieval_embedding: str = None,
                           Reretrieval_LLM_name: str = None,
                           generate_method: str = 'Reretrieval',
                           generation_mode: str = 'beam',
                           k: int = 5
                           ):
        """
        Perform complete RAG process with retrieval and question answering
        
        Args:
            queries: List of query strings
            gold_docs: List of gold document lists for each query
            docs_type: Type of documents
            gold_answers: List of gold answer lists for each query
            Reretrieval_embedding: Embedding model for retrieval
            Reretrieval_LLM_name: LLM model name for retrieval
            generate_method: Generation method
            generation_mode: Generation mode (beam, greedy, etc.)
            k: Number of paths to generate
            Reretrieval_results_file: File path for retrieval results
            
        Returns:
            Evaluation results and saved file path
        """
        if gold_answers is not None:
            qa_em_evaluator = QAExactMatch(global_config=self.global_config)
            qa_f1_evaluator = QAF1Score(global_config=self.global_config)

        if not isinstance(queries[0], QuerySolution):
            if gold_docs is not None:
                queries, overall_retrieval_result, rerank_log = self.retrieve(queries=queries, gold_docs=gold_docs)
            else:
                queries, rerank_log = self.retrieve(queries=queries)



        if generate_method == 'Reretrieval':
            # Use configuration dictionary instead of command line arguments
            from src.neocorrag.constrained_decoding.llms import create_model_with_config
            
            # Get model class to access default configuration
            from src.neocorrag.constrained_decoding.llms import get_registed_model
            model_class = get_registed_model(Reretrieval_LLM_name, generate_method)
            
            # Start with default configuration and override with specific parameters
            config_dict = model_class.get_default_config()
            config_dict.update({
                # Override with specific parameters
                "prompt_mode": "zero-shot",
                "index_path_length": 10,
                "undirected": True,
                "add_rule": False,  # Add add_rule parameter
                "predict_path": 'outputs/GenPaths',  # Add predict_path parameter
                "model_name": os.path.basename(Reretrieval_LLM_name),
                "n": 1,
                "debug": False,
                "model_path": Reretrieval_LLM_name,
                "generation_mode": generation_mode,
                "k": k
            })
            
            # Create model instance with configuration
            self.Reretrieval_llm_model = create_model_with_config(
                Reretrieval_LLM_name, 
                generate_method, 
                config_dict
            )

            print("Prepare pipline for inference...")
            self.Reretrieval_llm_model.prepare_for_inference()  # Load model here
            # Step 4: Initialize input builder
            input_builder = PathGenerationWithAnswerPromptBuilder(
                self.Reretrieval_llm_model.tokenizer,
                config_dict["prompt_mode"],
                index_path_length=config_dict["index_path_length"],
                undirected=config_dict["undirected"],
                add_rule=getattr(self.Reretrieval_llm_model.args, 'add_rule', False),
                Reretrieval_methods=self.global_config.Reretrieval_methods,
                use_path_tags=self.global_config.use_path_tags
            )

            # Execute QA
            queries_solutions, all_response_message, all_metadata, all_qa_messages = self.qa(
                queries, generate_method=generate_method,input_builder=input_builder,Reretrieval_way=config_dict["generation_mode"]+str(config_dict["k"]),Reretrieval_model=Reretrieval_LLM_name,Reretrieval_embedding=Reretrieval_embedding)

        else:
            queries_solutions, all_response_message, all_metadata, all_qa_messages = self.qa(
                queries, generate_method=generate_method)


        # Prepare detailed evaluation results
        detailed_results = []
        for idx, (query_solution, response_msg,  qa_message) in enumerate(
                zip(queries_solutions, all_response_message,  all_qa_messages)):
            result_entry = {
                'query': query_solution.question,
                'retrieved_docs': query_solution.docs[:self.global_config.qa_top_k],
                'doc_scores': query_solution.doc_scores[:self.global_config.qa_top_k].tolist() if hasattr(
                    query_solution.doc_scores, 'tolist') else query_solution.doc_scores[
                                                              :self.global_config.qa_top_k],
                'Reasoning path':"",
                'answer': query_solution.answer,
                'response_message': response_msg,
                'final_prompt': qa_message
            }
            if generate_method == 'Reretrieval':
                result_entry['Reasoning path'] = query_solution.reasoning_paths if query_solution.reasoning_paths is not None else ""

            if gold_answers is not None and idx < len(gold_answers):
                result_entry['gold_answers'] = gold_answers[idx]
            if gold_docs is not None and idx < len(gold_docs):
                result_entry['gold_docs'] = gold_docs[idx]

            detailed_results.append(result_entry)


        # 评估问答结果
        overall_qa_results = None
        if gold_answers is not None:
            overall_qa_em_result, example_qa_em_results = qa_em_evaluator.calculate_metric_scores(
                gold_answers=gold_answers,
                predicted_answers=[qa_result.answer for qa_result in queries_solutions],
                aggregation_fn=np.max)
            overall_qa_f1_result, example_qa_f1_results = qa_f1_evaluator.calculate_metric_scores(
                gold_answers=gold_answers,
                predicted_answers=[qa_result.answer for qa_result in queries_solutions],
                aggregation_fn=np.max)

            # 合并结果并四舍五入
            overall_qa_em_result.update(overall_qa_f1_result)
            overall_qa_results = overall_qa_em_result
            overall_qa_results = {k: round(float(v), 4) for k, v in overall_qa_results.items()}
            logger.info(f"QA Test Only - Evaluation results: {overall_qa_results}")

            # 将评估结果添加到详细结果中
            for idx, result_entry in enumerate(detailed_results):
                if idx < len(example_qa_em_results):
                    result_entry['evaluation_scores'] = {
                        'exact_match': example_qa_em_results[idx],
                        'f1_score': example_qa_f1_results[idx]
                    }

            # 保存黄金答案到QuerySolution对象
            for idx, q in enumerate(queries_solutions):
                if idx < len(gold_answers):
                    q.gold_answers = list(gold_answers[idx])
                if gold_docs is not None and idx < len(gold_docs):
                    q.gold_docs = gold_docs[idx]

        # 保存结果到文件
        model_name_clean = Reretrieval_LLM_name.split('/')[-1].replace('/', '_').replace('\\', '_')
        try:
            if docs_type=="golden":
                save_path_prefix="qa_results_golden_"
            else:
                save_path_prefix =f"qa_results_recall_{self.global_config.graph_llm_name.split('/')[-1]}_"

            if generate_method=='Reretrieval':
                # 构建Reretrieval方法相关的文件名后缀
                methods_suffix = self._build_Reretrieval_methods_suffix()

                base_filename = f"{save_path_prefix}{self.global_config.llm_name.split('/')[-1]}_{self.global_config.dataset}_{generate_method}_{model_name_clean}_{generation_mode}_{k}_{self.global_config.Reretrieval_top_k}"

                if methods_suffix:
                    filename = f"{base_filename}_{methods_suffix}.json"
                else:
                    filename = f"{base_filename}.json"

                save_path = os.path.join(self.global_config.save_dir, filename)
            else:
                save_path = os.path.join(
                    self.global_config.save_dir,
                    f"{self.global_config.llm_name.split('/')[-1]}_{self.global_config.dataset}_{generate_method}.json"
                )
        except Exception as e:
            logger.error(f"Error saving results: {e}")
            save_path =  os.path.join(
                self.global_config.save_dir,
                f"qa_test_only_results_temp.json"
            )

        # 处理需要序列化的数据
        def convert_to_serializable(obj):
            if isinstance(obj, set):
                return list(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, (np.ndarray, np.generic)):
                return obj.tolist()
            return obj

        save_data = {
            'overall_qa_results': convert_to_serializable(overall_qa_results),
            'detailed_results': convert_to_serializable(detailed_results),
            'model_name': Reretrieval_LLM_name,
            'generate_method': generate_method,
            'all_metadata':all_metadata
        }

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
            logger.info(f"QA测试结果已保存到：{save_path}")
        except Exception as e:
            logger.error(f"保存QA测试结果时出错：{e}")
            logger.error(f"无法序列化的数据类型：{type(e.__cause__) if hasattr(e, '__cause__') else '未知'}")

        return queries_solutions, all_response_message, all_metadata, overall_qa_results, save_path

    def qa_test_only(self,
                     queries: List[str],
                     gold_docs: List[List[str]] = None,
                     docs_type:str=None,
                     gold_answers: List[List[str]] = None,
                     test_LLM_name: str = None,
                     generate_method: str = 'default',
                     generation_mode:str ='greedy',
                     k:int =1,
                     Reretrieval_results_file: str = None,
                     reflection_qa_strategy: str = None):
        """
        仅进行问答测试，直接使用黄金文档进行问答，不进行检索

        参数:
            queries (List[str]): 查询列表
            gold_docs (List[List[str]]): 每个查询对应的黄金文档列表
            gold_answers (List[List[str]]): 每个查询对应的黄金答案列表
            test_LLM_name (str): 测试使用的模型名称，如果为None则使用默认模型
            generate_method (str): 生成方法，默认为'default'
            Reretrieval_results_file (str): Reretrieval结果文件路径，如果提供则使用该文件中的文档

        返回:
            评估结果和保存的文件路径
        """
        # 如果提供了Reretrieval结果文件，则使用其中的文档
        if Reretrieval_results_file and os.path.exists(Reretrieval_results_file):
            logger.info(f"使用Reretrieval结果文件中的文档: {Reretrieval_results_file}")
            try:
                with open(Reretrieval_results_file, 'r', encoding='utf-8') as f:
                    Reretrieval_data = json.load(f)
                
                Reretrieval_results = Reretrieval_data.get('Reretrieval_results', [])
                if Reretrieval_results:
                    # 创建查询到文档的映射
                    query_to_docs = {}
                    for result in Reretrieval_results:
                        query = result.get('question', '')
                        passages = result.get('passage', [])
                        if query and passages:
                            query_to_docs[query] = passages
                    
                    # 更新gold_docs
                    updated_gold_docs = []
                    for query in queries:
                        if query in query_to_docs:
                            updated_gold_docs.append(query_to_docs[query])
                        else:
                            # 如果找不到对应的文档，使用原始的gold_docs
                            idx = queries.index(query)
                            if gold_docs and idx < len(gold_docs):
                                updated_gold_docs.append(gold_docs[idx])
                            else:
                                updated_gold_docs.append([])
                    
                    gold_docs = updated_gold_docs
                    logger.info(f"成功更新文档，使用Reretrieval结果文件中的反射文档")
                else:
                    logger.warning(f"Reretrieval结果文件中没有找到有效的结果")
            except Exception as e:
                logger.error(f"读取Reretrieval结果文件失败: {e}")
        
        if gold_answers is not None:
            qa_em_evaluator = QAExactMatch(global_config=self.global_config)
            qa_f1_evaluator = QAF1Score(global_config=self.global_config)

        # 设置模型名称
        if test_LLM_name is None:
            test_LLM_name = "/home/pengshiyao/RAG_X/RAG_platfrom/RAG_platfrom/rag/Model/LLM-Research:Llama-3.3-70B-Instruct"#"/home/pengshiyao/RAG_X/RAG_platfrom/paper/model/Llama-3.2-3B-Instruct"

        # 在函数内部加载模型
        # config = BaseConfig()
        # config.llm_name = test_LLM_name
        # generate_model = VLLMOffline(config)

        # 将查询转换为QuerySolution对象，使用黄金文档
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

        # TODO 替换LLM模型,后续采用更规范的写法，且现在的是使用的同一个模型
        # self.generate_model = generate_model

        if generate_method == 'Reretrieval':
            # 命令行参数解析
            argparser = argparse.ArgumentParser()
            argparser.add_argument("--prompt_mode", type=str, default="zero-shot",
                                   choices=["zero-shot", "mcq-zero-shot", "few-shot"], help="提示词模式")
            argparser.add_argument('--index_path_length', type=int, default=10, help='图索引路径最大长度')
            argparser.add_argument("--undirected", type=lambda x: (str(x).lower() == 'true'), default=True,
                                   help="是否使用无向图")
            argparser.add_argument("--add_rule", action="store_true",default=False, help="是否添加规则推理")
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


            # 解析已知参数以获取模型类
            # args, _ = argparser.parse_known_args()
            # 解析已知参数以获取模型类 - 使用 parse_known_args() 忽略未知参数
            # args, unknown_args = argparser.parse_known_args()

            LLM  = get_registed_model(test_LLM_name, generate_method)
            LLM.add_args(argparser)

            # # 解析所有参数
            # args = argparser.parse_args()
            # 再次解析所有参数，仍然使用 parse_known_args() 来避免与 main.py 参数冲突
            args, unknown_args = argparser.parse_known_args()

            # 如果有未知参数，记录但不中断程序
            if unknown_args:
                logger.info(f"Reretrieval参数解析时忽略的未知参数: {unknown_args}")

            self.Reretrieval_llm_model=LLM(args)

            print("Prepare pipline for inference...")
            self.Reretrieval_llm_model.prepare_for_inference()  # Load model here
            # Step 4: Initialize input builder
            input_builder = PathGenerationWithAnswerPromptBuilder(
                self.Reretrieval_llm_model.tokenizer,
                args.prompt_mode,
                index_path_length=args.index_path_length,
                undirected=args.undirected,
                add_rule=args.add_rule,
                Reretrieval_methods=self.global_config.Reretrieval_methods,
                use_path_tags=self.global_config.use_path_tags
            )

            # 执行问答
            queries_solutions, all_response_message, all_metadata, all_qa_messages = self.qa(
                queries_solutions, generate_method=generate_method,input_builder=input_builder,Reretrieval_way=args.generation_mode+str(args.k),Reretrieval_model=test_LLM_name,reflection_qa_strategy=reflection_qa_strategy)

        else:#采用直接的默认方法
            queries_solutions, all_response_message, all_metadata, all_qa_messages = self.qa(
                queries_solutions, generate_method=generate_method)

        # 准备详细的评估结果
        detailed_results = []
        for idx, (query_solution, response_msg,  qa_message) in enumerate(
                zip(queries_solutions, all_response_message,  all_qa_messages)):
            result_entry = {
                'query': query_solution.question,
                'retrieved_docs': query_solution.docs[:self.global_config.qa_top_k],
                'doc_scores': query_solution.doc_scores[:self.global_config.qa_top_k].tolist() if hasattr(
                    query_solution.doc_scores, 'tolist') else query_solution.doc_scores[
                                                              :self.global_config.qa_top_k],
                'Reasoning path':"",
                'answer': query_solution.answer,
                'response_message': response_msg,
                'final_prompt': qa_message
            }
            if generate_method == 'Reretrieval':
                result_entry['Reasoning path'] = query_solution.reasoning_paths if query_solution.reasoning_paths is not None else ""

            if gold_answers is not None and idx < len(gold_answers):
                result_entry['gold_answers'] = gold_answers[idx]
            if gold_docs is not None and idx < len(gold_docs):
                result_entry['gold_docs'] = gold_docs[idx]

            detailed_results.append(result_entry)


        # 评估问答结果
        overall_qa_results = None
        if gold_answers is not None:
            overall_qa_em_result, example_qa_em_results = qa_em_evaluator.calculate_metric_scores(
                gold_answers=gold_answers,
                predicted_answers=[qa_result.answer for qa_result in queries_solutions],
                aggregation_fn=np.max)
            overall_qa_f1_result, example_qa_f1_results = qa_f1_evaluator.calculate_metric_scores(
                gold_answers=gold_answers,
                predicted_answers=[qa_result.answer for qa_result in queries_solutions],
                aggregation_fn=np.max)

            # 合并结果并四舍五入
            overall_qa_em_result.update(overall_qa_f1_result)
            overall_qa_results = overall_qa_em_result
            overall_qa_results = {k: round(float(v), 4) for k, v in overall_qa_results.items()}
            logger.info(f"QA Test Only - Evaluation results: {overall_qa_results}")

            # 将评估结果添加到详细结果中
            for idx, result_entry in enumerate(detailed_results):
                if idx < len(example_qa_em_results):
                    result_entry['evaluation_scores'] = {
                        'exact_match': example_qa_em_results[idx],
                        'f1_score': example_qa_f1_results[idx]
                    }

            # 保存黄金答案到QuerySolution对象
            for idx, q in enumerate(queries_solutions):
                if idx < len(gold_answers):
                    q.gold_answers = list(gold_answers[idx])
                if gold_docs is not None and idx < len(gold_docs):
                    q.gold_docs = gold_docs[idx]

        # 保存结果到文件
        model_name_clean = test_LLM_name.split('/')[-1].replace('/', '_').replace('\\', '_')
        try:
            if docs_type=="golden":
                save_path_prefix="qa_test_only_results_golden_"
            else:
                save_path_prefix =f"qa_test_only_results_recall_{self.global_config.graph_llm_name.split('/')[-1]}_"
            
            if generate_method=='Reretrieval':
                # 构建Reretrieval方法相关的文件名后缀
                methods_suffix = self._build_Reretrieval_methods_suffix()
                
                base_filename = f"{save_path_prefix}{self.global_config.llm_name.split('/')[-1]}_{self.global_config.dataset}_{generate_method}_{model_name_clean}_{generation_mode}_{k}_{self.global_config.Reretrieval_top_k}"
                
                if methods_suffix:
                    filename = f"{base_filename}_{methods_suffix}.json"
                else:
                    filename = f"{base_filename}.json"
                    
                save_path = os.path.join(self.global_config.save_dir, filename)
            else:
                save_path = os.path.join(
                    self.global_config.save_dir,
                    f"{self.global_config.llm_name.split('/')[-1]}_{self.global_config.dataset}_{generate_method}.json"
                )
        except Exception as e:
            logger.error(f"Error saving results: {e}")
            save_path =  os.path.join(
                self.global_config.save_dir,
                f"qa_test_only_results_temp.json"
            )

        # 处理需要序列化的数据
        def convert_to_serializable(obj):
            if isinstance(obj, set):
                return list(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, (np.ndarray, np.generic)):
                return obj.tolist()
            return obj

        save_data = {
            'overall_qa_results': convert_to_serializable(overall_qa_results),
            'detailed_results': convert_to_serializable(detailed_results),
            'model_name': test_LLM_name,
            'generate_method': generate_method,
            'all_metadata':all_metadata
        }

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
            logger.info(f"QA测试结果已保存到：{save_path}")
        except Exception as e:
            logger.error(f"保存QA测试结果时出错：{e}")
            logger.error(f"无法序列化的数据类型：{type(e.__cause__) if hasattr(e, '__cause__') else '未知'}")

        return queries_solutions, all_response_message, all_metadata, overall_qa_results, save_path


    #TODO 新的函数用于生成golden_path:
    def golden_path_generation(self,
                     queries: List[str],
                     gold_docs: List[List[str]] = None,
                     gold_answers: List[List[str]] = None,
                     test_mode:bool = False,
                     ):
        """
                仅进行标准path的生成，直接使用黄金文档的三元组、问题、标准答案进行生成黄金path列表

                参数:
                    queries (List[str]): 查询列表
                    gold_docs (List[List[str]]): 每个查询对应的黄金文档列表
                    gold_answers (List[List[str]]): 每个查询对应的黄金答案列表
                    test_LLM_name (str): 测试使用的模型名称，如果为None则使用默认模型
                    generate_method (str): 生成方法，默认为'default'

                返回:
                    评估结果和保存的文件路径
                """
        if test_mode:
            print("测试模式 只处理前3个问题")
            queries = queries[:3]
            gold_docs = gold_docs[:3] if gold_docs else None
            gold_answers = gold_answers[:3] if gold_answers else None

        # 将查询转换为QuerySolution对象，使用黄金文档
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

        # 采用直接的默认方法
        queries_solutions, all_response_message, all_metadata, all_qa_messages = self.golden_path_qa(
                queries_solutions, gold_answers)
        #TODO 基于结果做本地存储json:hotpoqa_deepseek_golden_path.json 70B生成
        save_path = os.path.join(
            self.global_config.save_dir,
            f"hotpotqa_golden_path_{self.global_config.llm_name.split('/')[-1]}.json"
        )
        # 准备保存的结果
        detailed_results = []
        for idx, (query_solution, response_msg, qa_message) in enumerate(
                zip(queries_solutions, all_response_message, all_qa_messages)):
            result_entry = {
                'query': query_solution.question,
                'docs': query_solution.docs,
                'gold_answer': gold_answers[idx] if gold_answers and idx < len(gold_answers) else None,
                'generated_paths': query_solution.reasoning_paths,
                'response_message': response_msg,
                'prompt': qa_message
            }
            detailed_results.append(result_entry)

        save_data = {
            'detailed_results': detailed_results,
            'model_name': self.global_config.llm_name,
            'metadata': all_metadata
        }
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

        return queries_solutions, save_path


    #TODO
    def golden_path_qa(self, queries:  List[QuerySolution], gold_answers):
        """
                使用提供的查询解决方案集 和查询答案和语言模型执行问答(QA)推理，生成用于解决答案的标准path 列表。

                参数:
                    queries: List[QuerySolution]
                        包含用户查询、检索文档和其他相关信息的QuerySolution对象列表。


                返回:
                    Tuple[List[QuerySolution], List[str], List[Dict], List[Any]]
                        一个元组，包含：
                        - 更新的QuerySolution对象列表，其中嵌入了预测的答案。
                        - 来自语言模型的原始响应消息列表。
                        - 与结果关联的元数据字典列表。
                        - 用于生成答案的prompt列表。
                """
        all_qa_messages = []
        # 收集所有唯一的passages和queries
            # 收集所有文档
        for idx,query_solution in enumerate(queries):
            # 构建提示词
            prompt_user = ''
            for doc in query_solution.docs:
                prompt_user += f'{doc}\n\n'
            
            gold_answer = gold_answers[idx][0] if gold_answers and idx < len(gold_answers) else ""
            prompt_user += (
                f'Question: {query_solution.question}\n'
                f'Answer: {gold_answer}\n'
                "# Generate reasoning paths that connect entities from the supporting documents to answer the question. "
                "Each path should show how information is connected through relationships:\n"
            )

            # 使用golden_path_generate模板
            if self.prompt_template_manager.is_template_name_valid(name='golden_path_generate'):
                message = self.prompt_template_manager.render(
                    name='golden_path_generate', 
                    prompt_user=prompt_user
                )
                all_qa_messages.append(message)
            else:
                print("Error: golden_path_generate template not found!")
                return [], [], [], []
        # 批量生成
        print(f"Processing {len(all_qa_messages)} queries...")
        all_qa_results = self.generate_model.batch_infer(all_qa_messages,
                                                        max_tokens=self.global_config.max_new_tokens)

        # 处理返回结果
        if isinstance(all_qa_results, tuple) and len(all_qa_results) == 2:
            all_response_message, all_metadata = all_qa_results
        else:
            all_response_message = all_qa_results
            all_metadata = [{"prompt_tokens": 0, "completion_tokens": 0}] * len(all_qa_results)

        # 解析生成的路径
        for idx, (query_solution, response) in enumerate(zip(queries, all_response_message)):
            paths = []
            for line in response.split('\n'):
                if line.strip().startswith('<PATH>') and line.strip().endswith('</PATH>'):
                    paths.append(line.strip())
            query_solution.reasoning_paths = paths

        return queries, all_response_message, all_metadata, all_qa_messages

    def batch_get_passage_triples(self, passages: List[str], n_iterations: int = 2, re_extract_existing: bool = False,
                                  type: str = "ner", name: str = 'triple_extraction_passage') -> Dict[str, List[Tuple]]:
        """
        批量获取多个passages对应的三元组

        逻辑：
        1. 先检查OpenIE文件是否存在，不存在则创建
        2. 在文件中查找所有passage_hash对应的三元组
        3. 对于找不到的passages，批量进行OpenIE抽取
        4. 重复调用n_iterations次，将结果去重合并
        5. 将新抽取的结果添加到文件中

        Args:
            passages: 段落文本列表
            n_iterations: 重复调用次数，默认为2
            re_extract_existing: 是否对已有三元组也进行重新抽取，默认为False
            type: OpenIE抽取类型，默认为"ner"
            name: 三元组抽取模板名称，默认为'triple_extraction_passage'

        Returns:
            Dict[str, List[Tuple]]: passage_hash到三元组列表的映射
        """
        # 计算所有passages的哈希ID
        passage_hashes = [compute_mdhash_id(passage, prefix="chunk-") for passage in passages]
        passage_to_hash = dict(zip(passages, passage_hashes))

        # 初始化结果字典
        all_passage_triples = {}

        try:
            # 步骤1: 检查OpenIE结果文件是否存在，不存在则创建
            if not os.path.isfile(self.openie_results_path):
                logger.info(f"OpenIE results file not found, creating new file: {self.openie_results_path}")
                # 创建空的OpenIE结果文件
                empty_openie_results = {
                    'docs': [],
                    'avg_ent_chars': 0,
                    'avg_ent_words': 0
                }
                with open(self.openie_results_path, 'w', encoding='utf-8') as f:
                    json.dump(empty_openie_results, f, ensure_ascii=False, indent=2)

            # 步骤2: 加载现有的OpenIE结果
            with open(self.openie_results_path, 'r', encoding='utf-8') as f:
                openie_results = json.load(f)

            all_openie_info = openie_results.get('docs', [])

            # 创建现有结果的索引
            existing_results = {info.get('idx'): info for info in all_openie_info}

            # 步骤3: 查找匹配的passages并收集需要处理的passages
            passages_to_process = {}
            passages_with_existing_results = {}

            for passage, passage_hash in passage_to_hash.items():
                if passage_hash in existing_results:
                    # 找到现有结果
                    openie_info = existing_results[passage_hash]
                    triples = openie_info.get('extracted_triples', [])

                    if triples and not re_extract_existing:  # 只有当三元组列表不为空且不重新抽取时才使用缓存
                        # 转换为元组格式
                        formatted_triples = []
                        for triple in triples:
                            if len(triple) >= 3:
                                formatted_triples.append((triple[0], triple[1], triple[2]))

                        all_passage_triples[passage_hash] = formatted_triples
                        logger.debug(f"Found {len(formatted_triples)} existing triples for passage: {passage}...")
                    else:
                        # 如果三元组列表为空或需要重新抽取，也需要重新处理
                        if re_extract_existing and triples:
                            # 保存现有结果作为基础
                            passages_with_existing_results[passage_hash] = {
                                "content": passage,
                                "existing_triples": triples
                            }
                            logger.debug(f"Will re-extract triples for passage with existing results: {passage}...")
                        else:
                            logger.debug(f"Found empty triples for passage: {passage}, will reprocess...")
                        passages_to_process[passage_hash] = {"content": passage}
                else:
                    # 需要处理的passage
                    passages_to_process[passage_hash] = {"content": passage}

            # 步骤4: 批量处理需要抽取的passages（支持多次迭代和去重合并）
            if passages_to_process:
                logger.info(
                    f"Batch processing {len(passages_to_process)} passages for OpenIE extraction with {n_iterations} iterations...")

                # 初始化累积结果字典
                all_ner_results_dict = {}
                all_triple_results_dict = {}

                # 进行n_iterations次抽取
                for iteration in range(n_iterations):
                    logger.info(f"Starting iteration {iteration + 1}/{n_iterations} for passage triple extraction...")

                    # 调用OpenIE进行批量抽取
                    iteration_ner_results, iteration_triple_results = self.openie.batch_openie(passages_to_process,
                                                                                               type=type, name=name)

                    # 合并结果到累积字典中
                    for passage_hash in passages_to_process.keys():
                        if passage_hash in iteration_triple_results:
                            if passage_hash not in all_triple_results_dict:
                                # 第一次迭代，直接添加
                                all_ner_results_dict[passage_hash] = iteration_ner_results[passage_hash]
                                all_triple_results_dict[passage_hash] = iteration_triple_results[passage_hash]
                            else:
                                # 后续迭代，合并三元组（去重）
                                existing_triples = all_triple_results_dict[passage_hash].triples
                                new_triples = iteration_triple_results[passage_hash].triples

                                merged_triples = []
                                seen_triples = set()
                                for triple in existing_triples + new_triples:
                                    triple_tuple = tuple(triple) if isinstance(triple, list) else triple
                                    if triple_tuple not in seen_triples:
                                        merged_triples.append(triple)
                                        seen_triples.add(triple_tuple)

                                # 更新三元组结果
                                all_triple_results_dict[passage_hash].triples = merged_triples

                                logger.debug(
                                    f"Iteration {iteration + 1}: Merged {len(existing_triples)} + {len(new_triples)} = {len(merged_triples)} triples for passage {passage_hash}")

                # 使用合并后的结果
                ner_results_dict = all_ner_results_dict
                triple_results_dict = all_triple_results_dict

                # 处理抽取结果
                new_openie_infos = []
                for passage_hash, passage_data in passages_to_process.items():
                    passage = passage_data["content"]

                    if passage_hash in triple_results_dict:
                        triples = triple_results_dict[passage_hash].triples

                        # 如果该passage有现有结果且需要重新抽取，则合并现有结果
                        if passage_hash in passages_with_existing_results:
                            existing_triples = passages_with_existing_results[passage_hash]["existing_triples"]

                            # 合并现有三元组和新抽取的三元组
                            merged_triples = []
                            seen_triples = set()
                            for triple in existing_triples + triples:
                                triple_tuple = tuple(triple) if isinstance(triple, list) else triple
                                if triple_tuple not in seen_triples:
                                    merged_triples.append(triple)
                                    seen_triples.add(triple_tuple)

                            triples = merged_triples
                            logger.info(
                                f"Merged existing and new triples: {len(existing_triples)} + {len(triple_results_dict[passage_hash].triples)} = {len(triples)} for passage: {passage}...")

                        # 转换为元组格式
                        formatted_triples = []
                        for triple in triples:
                            if len(triple) >= 3:
                                formatted_triples.append((triple[0], triple[1], triple[2]))

                        all_passage_triples[passage_hash] = formatted_triples

                        # 准备新的OpenIE信息
                        new_openie_info = {
                            'idx': passage_hash,
                            'passage': passage,
                            'extracted_entities': ner_results_dict[
                                passage_hash].unique_entities if passage_hash in ner_results_dict else [],
                            'extracted_triples': triples
                        }
                        new_openie_infos.append(new_openie_info)

                        logger.info(f"Extracted {len(formatted_triples)} triples for passage: {passage}...")
                    else:
                        logger.warning(f"Failed to extract triples for passage: {passage}...")
                        all_passage_triples[passage_hash] = []

                # 步骤5: 批量更新OpenIE文件
                if new_openie_infos:
                    # 更新现有结果而不是追加新记录
                    for new_info in new_openie_infos:
                        idx = new_info['idx']
                        # 查找是否已存在该idx的记录
                        existing_index = None
                        for i, existing_info in enumerate(all_openie_info):
                            if existing_info.get('idx') == idx:
                                existing_index = i
                                break

                        if existing_index is not None:
                            # 更新现有记录
                            all_openie_info[existing_index] = new_info
                            logger.debug(f"Updated existing record for idx: {idx}")
                        else:
                            # 添加新记录
                            all_openie_info.append(new_info)
                            logger.debug(f"Added new record for idx: {idx}")

                    openie_results['docs'] = all_openie_info

                    # 批量更新统计信息
                    self._update_openie_statistics(openie_results, new_openie_infos)

                    # 保存更新后的结果
                    with open(self.openie_results_path, 'w', encoding='utf-8') as f:
                        json.dump(openie_results, f, ensure_ascii=False, indent=2)

                    logger.info(f"Batch saved {len(new_openie_infos)} new OpenIE results")

            return all_passage_triples

        except Exception as e:
            logger.warning(f"Error in batch getting triples for passages: {e}")
            # 返回空结果，确保程序可以继续运行
            return {passage_hash: [] for passage_hash in passage_hashes}

    def batch_get_query_entities(self, queries: List[str], n_iterations: int = 2, re_extract_existing: bool = False,
                                 ner_type="ner_query_relation",
                                 triple_extraction_name="triple_extraction_query") -> Tuple[
        Dict[str, List[str]], Dict[str, List[str]]]:
        """
        批量获取多个queries的命名实体

        逻辑：
        1. 先检查是否已经有缓存的实体结果
        2. 对于没有缓存的queries，批量进行OpenIE抽取
        3. 重复调用n_iterations次，将结果去重合并
        4. 缓存结果以避免重复抽取

        Args:
            queries: 查询文本列表
            n_iterations: 重复调用次数，默认为2
            re_extract_existing: 是否对已有实体也进行重新抽取，默认为False

        Returns:
            Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
                - 第一个dict: query到原始命名实体列表的映射（不包含relation）
                - 第二个dict: query到命名实体列表的映射（包含relation，如果启用add-relation）
        """
        # 计算所有queries的哈希ID用于缓存
        query_hashes = [compute_mdhash_id(query, prefix="query-") for query in queries]
        query_to_hash = dict(zip(queries, query_hashes))

        # 初始化结果字典
        all_query_entities_original = {}  # 原始entities（不包含relation）
        all_query_entities_with_relation = {}  # 包含relation的entities

        try:
            # 步骤1: 检查OpenIE结果文件是否存在，不存在则创建
            if not os.path.isfile(self.openie_query_path):
                logger.info(f"OpenIE querys file not found, creating new file: {self.openie_query_path}")
                # 创建空的OpenIE结果文件
                empty_openie_querys = {
                    'querys': [],
                    'avg_ent_chars': 0,
                    'avg_ent_words': 0
                }
                with open(self.openie_query_path, 'w', encoding='utf-8') as f:
                    json.dump(empty_openie_querys, f, ensure_ascii=False, indent=2)
            else:
                logger.info(f"OpenIE querys file found: {self.openie_query_path}")

            with open(self.openie_query_path, 'r', encoding='utf-8') as f:
                openie_results = json.load(f)

            all_openie_info = openie_results.get('querys', [])

            # 创建现有结果的索引
            existing_results = {info.get('idx'): info for info in all_openie_info}

            # 步骤2: 查找匹配的queries并收集需要处理的queries
            queries_to_process = {}
            queries_with_existing_results = {}

            for query, query_hash in query_to_hash.items():
                if query_hash in existing_results:
                    # 找到现有结果
                    openie_info = existing_results[query_hash]
                    original_entities = openie_info.get('extracted_entities', [])

                    if original_entities and not re_extract_existing:  # 只有当实体列表不为空且不重新抽取时才使用缓存
                        # 保存原始entities
                        all_query_entities_original[query] = original_entities.copy()

                        # 创建包含relation的entities副本
                        entities_with_relation = original_entities.copy()

                        # 从三元组中追加头尾实体和关系（仅在启用add-relation方法时）
                        if "add-relation" in self.global_config.gcd_methods:
                            query_triples = openie_info.get('extracted_triples', [])
                            for triple in query_triples:
                                if len(triple) >= 3:
                                    # 添加头实体、关系、尾实体（过滤掉unknown）
                                    if triple[0].lower() != "unknown" and triple[0] not in entities_with_relation:
                                        entities_with_relation.append(triple[0])
                                    if triple[1].lower() != "unknown" and triple[1] not in entities_with_relation:
                                        entities_with_relation.append(triple[1])
                                    if triple[2].lower() != "unknown" and triple[2] not in entities_with_relation:
                                        entities_with_relation.append(triple[2])

                        all_query_entities_with_relation[query] = entities_with_relation
                        logger.debug(
                            f"Found {len(original_entities)} original entities and {len(entities_with_relation)} entities with relation for query: {query}...")
                    else:
                        # 如果实体列表为空或需要重新抽取，也需要重新处理
                        if re_extract_existing and original_entities:
                            # 保存现有结果作为基础
                            queries_with_existing_results[query_hash] = {
                                "content": query,
                                "existing_entities": original_entities,
                                "existing_triples": openie_info.get('extracted_triples', [])
                            }
                            logger.debug(f"Will re-extract entities for query with existing results: {query}...")
                        else:
                            logger.debug(f"Found empty entities for query: {query}, will reprocess...")
                        queries_to_process[query_hash] = {"content": query}
                else:
                    # 需要处理的query
                    queries_to_process[query_hash] = {"content": query}

            # 步骤3: 批量处理需要抽取的queries（支持多次迭代和去重合并）
            if queries_to_process:
                logger.info(
                    f"Batch processing {len(queries_to_process)} queries for entity extraction with {n_iterations} iterations...")

                # 记录GCD方法配置
                if "add-relation" in self.global_config.gcd_methods:
                    logger.info("GCD method 'add-relation' is enabled: will append entities and relations from triples")
                else:
                    logger.info("GCD method 'add-relation' is disabled: will only use extracted named entities")

                # 初始化累积结果字典
                all_ner_results_dict = {}
                all_triple_results_dict = {}

                # 进行n_iterations次抽取
                for iteration in range(n_iterations):
                    logger.info(f"Starting iteration {iteration + 1}/{n_iterations} for entity extraction...")

                    # 调用OpenIE进行批量实体抽取
                    if len(queries_to_process) < 10:
                        iteration_ner_results = {}
                        iteration_triple_results = {}
                        for chunk_key, chunk in queries_to_process.items():
                            NER = self.openie.openie(chunk_key=chunk_key, passage=chunk["content"], type=ner_type,
                                                     name=triple_extraction_name)
                            iteration_ner_results[chunk_key] = NER["ner"]
                            iteration_triple_results[chunk_key] = NER["triplets"]
                    else:
                        iteration_ner_results, iteration_triple_results = self.openie.batch_openie(queries_to_process,
                                                                                                   type=ner_type,
                                                                                                   name=triple_extraction_name)

                    # 合并结果到累积字典中
                    for query_hash in queries_to_process.keys():
                        if query_hash in iteration_ner_results:
                            if query_hash not in all_ner_results_dict:
                                all_ner_results_dict[query_hash] = iteration_ner_results[query_hash]
                                all_triple_results_dict[query_hash] = iteration_triple_results[query_hash]
                            else:
                                # 合并实体和三元组（去重）
                                existing_entities = all_ner_results_dict[query_hash].unique_entities
                                new_entities = iteration_ner_results[query_hash].unique_entities
                                existing_triples = all_triple_results_dict[query_hash].triples
                                new_triples = iteration_triple_results[query_hash].triples

                                merged_entities, merged_triples = self._merge_entities_and_triples(
                                    existing_entities, new_entities, existing_triples, new_triples
                                )

                                # 更新结果
                                all_ner_results_dict[query_hash].unique_entities = merged_entities
                                all_triple_results_dict[query_hash].triples = merged_triples

                                logger.debug(
                                    f"Iteration {iteration + 1}: Merged {len(existing_entities)} + {len(new_entities)} = {len(merged_entities)} entities for query {query_hash}")

                # 使用合并后的结果
                ner_results_dict = all_ner_results_dict
                triple_results_dict = all_triple_results_dict

                # 处理抽取结果
                new_openie_infos = []
                for query_hash, query_data in queries_to_process.items():
                    query = query_data["content"]

                    if query_hash in ner_results_dict:
                        original_entities = ner_results_dict[query_hash].unique_entities

                        # 如果该query有现有结果且需要重新抽取，则合并现有结果
                        if query_hash in queries_with_existing_results:
                            existing_entities = queries_with_existing_results[query_hash]["existing_entities"]
                            existing_triples = queries_with_existing_results[query_hash]["existing_triples"]

                            # 合并现有实体和新抽取的实体
                            new_entities = ner_results_dict[query_hash].unique_entities
                            merged_entities, merged_triples = self._merge_entities_and_triples(
                                existing_entities, new_entities, existing_triples,
                                triple_results_dict[query_hash].triples if query_hash in triple_results_dict else []
                            )

                            original_entities = merged_entities
                            if query_hash in triple_results_dict:
                                triple_results_dict[query_hash].triples = merged_triples

                            logger.info(
                                f"Merged existing and new entities: {len(existing_entities)} + {len(new_entities)} = {len(original_entities)} for query: {query}...")

                        # 保存原始entities
                        all_query_entities_original[query] = original_entities.copy()

                        # 创建包含relation的entities副本
                        entities_with_relation = original_entities.copy()

                        # 从三元组中追加头尾实体和关系（仅在启用add-relation方法时）
                        if "add-relation" in self.global_config.gcd_methods and query_hash in triple_results_dict:
                            query_triples = triple_results_dict[query_hash].triples
                            for triple in query_triples:
                                if len(triple) >= 3:
                                    # 添加头实体、关系、尾实体（过滤掉unknown）
                                    if triple[0].lower() != "unknown" and triple[0] not in entities_with_relation:
                                        entities_with_relation.append(triple[0])
                                    if triple[1].lower() != "unknown" and triple[1] not in entities_with_relation:
                                        entities_with_relation.append(triple[1])
                                    if triple[2].lower() != "unknown" and triple[2] not in entities_with_relation:
                                        entities_with_relation.append(triple[2])

                        all_query_entities_with_relation[query] = entities_with_relation

                        # 准备新的OpenIE信息
                        new_openie_info = {
                            'idx': query_hash,
                            'passage': query,  # 这里用passage字段存储query
                            'extracted_entities': original_entities,  # 存储原始entities
                            'extracted_triples': triple_results_dict[
                                query_hash].triples if query_hash in triple_results_dict else []
                        }
                        new_openie_infos.append(new_openie_info)

                        logger.info(
                            f"Extracted {len(original_entities)} original entities and {len(entities_with_relation)} entities with relation for query: {query}...")
                    else:
                        logger.warning(f"Failed to extract entities for query: {query}...")
                        all_query_entities_original[query] = []
                        all_query_entities_with_relation[query] = []

                # 步骤4: 批量更新OpenIE文件
                if new_openie_infos:
                    # 更新现有结果而不是追加新记录
                    for new_info in new_openie_infos:
                        idx = new_info['idx']
                        # 查找是否已存在该idx的记录
                        existing_index = None
                        for i, existing_info in enumerate(all_openie_info):
                            if existing_info.get('idx') == idx:
                                existing_index = i
                                break

                        if existing_index is not None:
                            # 更新现有记录
                            all_openie_info[existing_index] = new_info
                            logger.debug(f"Updated existing record for idx: {idx}")
                        else:
                            # 添加新记录
                            all_openie_info.append(new_info)
                            logger.debug(f"Added new record for idx: {idx}")

                    openie_results['querys'] = all_openie_info

                    # 批量更新统计信息
                    self._update_openie_statistics(openie_results, new_openie_infos)

                    # 保存更新后的结果
                    with open(self.openie_query_path, 'w', encoding='utf-8') as f:
                        json.dump(openie_results, f, ensure_ascii=False, indent=2)

                    logger.info(f"Batch updated {len(new_openie_infos)} query entity results")

            return all_query_entities_original, all_query_entities_with_relation

        except Exception as e:
            logger.warning(f"Error in batch getting entities for queries: {e}")
            # 返回空结果，确保程序可以继续运行
            return ({query: [] for query in queries}, {query: [] for query in queries})

    def _merge_entities_and_triples(self, existing_entities: List[str], new_entities: List[str],
                                    existing_triples: List, new_triples: List) -> Tuple[List[str], List]:
        """
        合并实体和三元组，去除重复项

        Args:
            existing_entities: 现有实体列表
            new_entities: 新实体列表
            existing_triples: 现有三元组列表
            new_triples: 新三元组列表

        Returns:
            Tuple[List[str], List]: 合并后的实体列表和三元组列表
        """
        # 合并实体（去重并保持顺序）
        merged_entities = list(dict.fromkeys(existing_entities + new_entities))

        # 合并三元组（去重）
        merged_triples = []
        seen_triples = set()
        for triple in existing_triples + new_triples:
            triple_tuple = tuple(triple) if isinstance(triple, list) else triple
            if triple_tuple not in seen_triples:
                merged_triples.append(triple)
                seen_triples.add(triple_tuple)

        return merged_entities, merged_triples

    def _update_openie_statistics(self, openie_results: Dict, new_infos: List[Dict]) -> None:
        """
        批量更新OpenIE统计信息

        Args:
            openie_results: OpenIE结果字典
            new_infos: 新的OpenIE信息列表
        """
        # 获取当前统计信息
        current_avg_chars = openie_results.get('avg_ent_chars', 0)
        current_avg_words = openie_results.get('avg_ent_words', 0)
        current_count = len(openie_results.get('docs', [])) - len(new_infos)  # 当前数量（添加新数据之前）

        # 计算新增数据的统计信息
        new_entities = []
        for info in new_infos:
            new_entities.extend(info.get('extracted_entities', []))

        if new_entities:
            new_chars = sum(len(e) for e in new_entities)
            new_words = sum(len(e.split()) for e in new_entities)
            new_count = len(new_entities)

            # 增量更新平均值
            if current_count > 0:
                # 新平均值 = (原平均值 * 原数量 + 新数据总和) / (原数量 + 新数量)
                total_chars = current_avg_chars * current_count + new_chars
                total_words = current_avg_words * current_count + new_words
                total_entities = current_count + new_count

                openie_results['avg_ent_chars'] = round(total_chars / total_entities, 4)
                openie_results['avg_ent_words'] = round(total_words / total_entities, 4)
            else:
                # 如果是第一个数据
                openie_results['avg_ent_chars'] = round(new_chars / new_count, 4)
                openie_results['avg_ent_words'] = round(new_words / new_count, 4)

    def process_triples_embedding(self, all_passage_triples: Dict[str, List[Tuple]],
                                  embedding_model: BaseEmbeddingModel = None) -> Dict[Tuple, Any]:
        """
        处理三元组的向量化，确保所有三元组都有对应的向量存储

        Args:
            all_passage_triples: passage_hash到三元组列表的映射
            embedding_model: 指定的嵌入模型，如果为None则使用默认的fact_embedding_store

        Returns:
            Dict[Tuple, Any]: 三元组到嵌入向量的映射字典
        """
        logger.info("开始处理三元组向量化...")

        # 步骤1: 确定使用的embedding store和model TODO 目前是构建一个fact_embedding_store后续传递
        # 检查当前fact_embedding_store的embedding_model是否匹配
        if (hasattr(self.fact_embedding_store, 'embedding_model') and
                hasattr(self.fact_embedding_store.embedding_model, 'embedding_model_name') and
                self.fact_embedding_store.embedding_model.embedding_model_name == embedding_model.embedding_model_name):
            # 模型匹配，使用现有的
            fact_embedding_store = self.fact_embedding_store
            logger.info(f"使用现有的fact_embedding_store，模型匹配: {embedding_model.embedding_model_name}")
        else:
            # 模型不匹配，创建新的
            logger.info(f"创建新的fact_embedding_store，使用模型: {embedding_model.embedding_model_name}")
            try:
                fact_embedding_store = EmbeddingStore(
                    embedding_model,
                    os.path.join(self.working_dir, "fact_embeddings"),
                    self.global_config.embedding_batch_size,
                    'fact'
                )
                # 更新类的fact_embedding_store引用
                self.fact_embedding_store = fact_embedding_store
            except Exception as e:
                logger.error(f"创建指定embedding model失败: {e}")
                logger.info("回退到使用默认的fact_embedding_store")
                fact_embedding_store = self.fact_embedding_store

        # 步骤2: 收集所有唯一的三元组
        unique_triples = set()
        for passage_hash, triples in all_passage_triples.items():
            for triple in triples:
                unique_triples.add(triple)

        logger.info(f"总共发现 {len(unique_triples)} 个唯一三元组")

        # 步骤3: 初始化嵌入缓存字典
        triple_embeddings_cache = {}

        # 步骤4: 检查fact_embedding_store中不存在的三元组
        logger.info("检查已存在的三元组...")

        # 获取所有已存在的hash_id
        existing_hash_ids = set(fact_embedding_store.get_all_ids())

        existing_triples = []
        existing_triple_hashes = []
        triples_to_encode = []
        triples_to_encode_strings = []

        for triple in unique_triples:
            triple_str = str(triple)
            triple_hash = compute_mdhash_id(content=triple_str, prefix="fact-")

            if triple_hash in existing_hash_ids:
                # 已存在
                existing_triples.append(triple)
                existing_triple_hashes.append(triple_hash)
            else:
                # 不存在，需要编码
                triples_to_encode.append(triple)
                triples_to_encode_strings.append(triple_str)

        logger.info(f"已存在的三元组数量: {len(existing_triples)}")
        logger.info(f"需要新编码的三元组数量: {len(triples_to_encode)}")

        # 批量获取已存在的三元组嵌入
        existing_success_count = 0
        existing_failed_count = 0

        if existing_triple_hashes:
            logger.info(f"批量获取 {len(existing_triple_hashes)} 个已存在三元组的嵌入...")
            try:
                existing_embeddings = fact_embedding_store.get_embeddings(existing_triple_hashes)
                if len(existing_embeddings) == len(existing_triples):
                    for triple, embedding in zip(existing_triples, existing_embeddings):
                        triple_embeddings_cache[triple] = embedding
                        existing_success_count += 1
                else:
                    logger.warning(
                        f"批量获取的嵌入数量不匹配: 期望{len(existing_triples)}, 实际{len(existing_embeddings)}")
                    # 逐个处理
                    for triple, triple_hash in zip(existing_triples, existing_triple_hashes):
                        try:
                            embedding = fact_embedding_store.get_embedding(triple_hash)
                            if embedding is not None:
                                triple_embeddings_cache[triple] = embedding
                                existing_success_count += 1
                            else:
                                existing_failed_count += 1
                        except Exception as e2:
                            existing_failed_count += 1
                            logger.debug(f"获取三元组 {triple} 的嵌入失败: {e2}")
            except Exception as e:
                logger.error(f"批量获取已存在嵌入失败: {e}")
                # 如果批量获取失败，逐个获取
                for triple, triple_hash in zip(existing_triples, existing_triple_hashes):
                    try:
                        embedding = fact_embedding_store.get_embedding(triple_hash)
                        if embedding is not None:
                            triple_embeddings_cache[triple] = embedding
                            existing_success_count += 1
                        else:
                            existing_failed_count += 1
                    except Exception as e2:
                        existing_failed_count += 1
                        logger.debug(f"获取三元组 {triple} 的嵌入失败: {e2}")

        logger.info(f"已存在三元组处理完成: 成功{existing_success_count}个, 失败{existing_failed_count}个")

        # 步骤5: 批量编码和存储新的三元组
        new_encoding_success_count = 0
        new_encoding_failed_count = 0

        if triples_to_encode_strings:
            logger.info(f"开始批量编码 {len(triples_to_encode_strings)} 个新三元组...")

            try:
                # 使用fact_embedding_store进行批量插入
                fact_embedding_store.insert_strings(triples_to_encode_strings)
                logger.info("批量插入完成")

                # 获取新编码的三元组嵌入
                new_triple_hashes = [compute_mdhash_id(content=str(triple), prefix="fact-") for triple in
                                     triples_to_encode]
                try:
                    new_embeddings = fact_embedding_store.get_embeddings(new_triple_hashes)
                    if len(new_embeddings) == len(triples_to_encode):
                        for triple, embedding in zip(triples_to_encode, new_embeddings):
                            triple_embeddings_cache[triple] = embedding
                            new_encoding_success_count += 1
                    else:
                        logger.warning(
                            f"批量获取新编码嵌入数量不匹配: 期望{len(triples_to_encode)}, 实际{len(new_embeddings)}")
                        # 逐个处理
                        for triple, triple_hash in zip(triples_to_encode, new_triple_hashes):
                            try:
                                embedding = fact_embedding_store.get_embedding(triple_hash)
                                if embedding is not None:
                                    triple_embeddings_cache[triple] = embedding
                                    new_encoding_success_count += 1
                                else:
                                    new_encoding_failed_count += 1
                            except Exception as e2:
                                new_encoding_failed_count += 1
                                logger.debug(f"获取新编码三元组 {triple} 的嵌入失败: {e2}")
                except Exception as e:
                    logger.error(f"批量获取新编码嵌入失败: {e}")
                    # 如果批量获取失败，逐个获取
                    for triple, triple_hash in zip(triples_to_encode, new_triple_hashes):
                        try:
                            embedding = fact_embedding_store.get_embedding(triple_hash)
                            if embedding is not None:
                                triple_embeddings_cache[triple] = embedding
                                new_encoding_success_count += 1
                            else:
                                new_encoding_failed_count += 1
                        except Exception as e2:
                            new_encoding_failed_count += 1
                            logger.debug(f"获取新编码三元组 {triple} 的嵌入失败: {e2}")
            except Exception as e:
                logger.error(f"批量插入三元组失败: {e}")
                new_encoding_failed_count = len(triples_to_encode)

        logger.info(f"新编码三元组处理完成: 成功{new_encoding_success_count}个, 失败{new_encoding_failed_count}个")

        # 步骤6: 对失败的三元组进行直接编码
        final_failed_triples = []
        direct_encoding_success_count = 0
        direct_encoding_failed_count = 0

        # 收集所有失败的三元组
        for triple in unique_triples:
            if triple not in triple_embeddings_cache:
                final_failed_triples.append(triple)

        if final_failed_triples:
            logger.info(f"对 {len(final_failed_triples)} 个失败的三元组进行直接编码...")
            try:
                failed_triple_strings = [str(triple) for triple in final_failed_triples]
                direct_embeddings = fact_embedding_store.embedding_model.batch_encode(failed_triple_strings)

                if len(direct_embeddings) == len(final_failed_triples):
                    for triple, embedding in zip(final_failed_triples, direct_embeddings):
                        triple_embeddings_cache[triple] = embedding
                        direct_encoding_success_count += 1
                else:
                    logger.warning(f"直接编码数量不匹配: 期望{len(final_failed_triples)}, 实际{len(direct_embeddings)}")
                    # 逐个处理
                    for i, triple in enumerate(final_failed_triples):
                        if i < len(direct_embeddings):
                            triple_embeddings_cache[triple] = direct_embeddings[i]
                            direct_encoding_success_count += 1
                        else:
                            direct_encoding_failed_count += 1
                            logger.debug(f"直接编码三元组 {triple} 失败: 索引越界")
            except Exception as e:
                logger.error(f"直接编码失败的三元组出错: {e}")
                direct_encoding_failed_count = len(final_failed_triples)

        if direct_encoding_success_count > 0 or direct_encoding_failed_count > 0:
            logger.info(
                f"直接编码处理完成: 成功{direct_encoding_success_count}个, 失败{direct_encoding_failed_count}个")

        # 最终统计
        total_success = existing_success_count + new_encoding_success_count + direct_encoding_success_count
        total_failed = existing_failed_count + new_encoding_failed_count + direct_encoding_failed_count

        logger.info(f"三元组嵌入缓存构建完成:")
        logger.info(f"  - 总三元组数量: {len(unique_triples)}")
        logger.info(f"  - 成功缓存数量: {total_success}")
        logger.info(f"  - 失败数量: {total_failed}")
        logger.info(f"  - 实际缓存大小: {len(triple_embeddings_cache)}")

        if total_failed > 0:
            logger.warning(f"有 {total_failed} 个三元组嵌入获取失败，可能影响动态搜索效果")

        return triple_embeddings_cache

    def load_Reretrieval_and_qa(self,
                        queries: List[str|QuerySolution],
                        Reretrieval_results_file: str,
                        gold_docs: List[List[str]] = None,
                        gold_answers: List[List[str]] = None,
                        generate_method: str = 'Reretrieval') -> Tuple[List[QuerySolution], List[str], List[Dict]] | Tuple[List[QuerySolution], List[str], List[Dict], Dict]:
        """
        从本地读取Reretrieval结果文件并进行问答处理，跳过Reretrieval预测步骤

        参数:
            queries (List[Union[str, QuerySolution]]): 查询列表，可以是字符串或QuerySolution实例
            Reretrieval_results_file (str): Reretrieval结果文件路径或文件名
            gold_docs (Optional[List[List[str]]]): 包含每个查询的标准文档的列表列表
            gold_answers (Optional[List[List[str]]]): 包含每个查询的标准答案的列表列表
            test_LLM_name (str): 测试使用的模型名称，如果为None则使用默认模型
            generate_method (str): 生成方法，默认为'Reretrieval'

        返回:
            与qa函数相同的返回值
        """
        if gold_answers is not None:
            qa_em_evaluator = QAExactMatch(global_config=self.global_config)
            qa_f1_evaluator = QAF1Score(global_config=self.global_config)

        # 处理查询输入
        if not isinstance(queries[0], QuerySolution):
            # 如果是字符串查询，需要先转换为QuerySolution对象
            # 这里假设没有检索结果，使用空的文档列表
            queries_solutions = []
            for query in queries:
                if gold_docs and len(gold_docs) > len(queries_solutions):
                    # 如果有黄金文档，使用黄金文档
                    docs = gold_docs[len(queries_solutions)]
                    doc_scores = np.ones(len(docs))
                else:
                    # 否则使用空文档
                    docs = []
                    doc_scores = np.array([])

                query_solution = QuerySolution(
                    question=query,
                    docs=docs,
                    doc_scores=doc_scores
                )
                queries_solutions.append(query_solution)
        else:
            queries_solutions = queries


        # 步骤1: 从本地读取Reretrieval结果文件
        try:
            # 如果是相对路径，则在save_dir中查找
            if not os.path.isabs(Reretrieval_results_file):
                Reretrieval_file_path = os.path.join(self.global_config.save_dir, Reretrieval_results_file)
            else:
                Reretrieval_file_path = Reretrieval_results_file

            logger.info(f"Loading Reretrieval results from: {Reretrieval_file_path}")

            with open(Reretrieval_file_path, 'r', encoding='utf-8') as f:
                Reretrieval_data = json.load(f)

            all_Reretrieval_results = Reretrieval_data.get('Reretrieval_results', [])
            logger.info(f"Loaded {len(all_Reretrieval_results)} Reretrieval results")

        except Exception as e:
            logger.error(f"Error loading Reretrieval results file: {e}")
            raise ValueError(f"Cannot load Reretrieval results from {Reretrieval_results_file}: {e}")

        # 步骤2: 构建question到Reretrieval_result的映射
        question_to_Reretrieval_result = {result.get("question"): result for result in all_Reretrieval_results}

        # 步骤3: 构建包含推理路径的prompt
        all_qa_messages = []

        for query_idx, query_solution in tqdm(enumerate(queries_solutions), desc="Building prompts from loaded Reretrieval results"):
            # 获取对应的Reretrieval结果
            Reretrieval_result = question_to_Reretrieval_result.get(query_solution.question)

            # 如果Reretrieval预测为空或没有找到结果，使用默认方法
            if (Reretrieval_result is None or
                Reretrieval_result.get("prediction", "") == ""):

                logger.info(f"Using default method for query: {query_solution.question}")

                # 使用默认的RAG方法构建prompt
                retrieved_passages = query_solution.docs[:self.global_config.qa_top_k] if query_solution.docs else []

                prompt_user = ''
                for passage in retrieved_passages:
                    prompt_user += f'Wikipedia Title: {passage}\n\n'
                prompt_user += 'Question: ' + query_solution.question + '\nThought: '

                if self.prompt_template_manager.is_template_name_valid(name=f'rag_qa_{self.global_config.dataset}'):
                    prompt_dataset_name = self.global_config.dataset
                else:
                    logger.debug(
                        f"rag_qa_{self.global_config.dataset} does not have a customized prompt template. Using MUSIQUE's prompt template instead.")
                    prompt_dataset_name = 'musique'

                all_qa_messages.append(
                    self.prompt_template_manager.render(name=f'rag_qa_{prompt_dataset_name}', prompt_user=prompt_user))
            else:
                # 使用Reretrieval结果构建prompt
                prompt_user = ''
                for passage in Reretrieval_result.get("passage", []):
                    prompt_user += f'Wikipedia Title: {passage}\n'
                prompt_user += '# Question: ' + Reretrieval_result.get("question") + '\n\n'
                prompt_user += f'# Information association paths: {Reretrieval_result.get("prediction")}\n\n'
                # prompt_user += f'# Reference text: \n'
                # for passage in Reretrieval_result.get("passage", []):
                #     prompt_user += f'Wikipedia Title: {passage}\n'
                prompt_user += '\nThought: '

                if self.prompt_template_manager.is_template_name_valid(name=f'rag_qa_{self.global_config.dataset}'):
                    prompt_dataset_name = self.global_config.dataset
                else:
                    logger.debug(
                        f"rag_qa_{self.global_config.dataset} does not have a customized prompt template. Using Reretrieval's prompt template instead.")
                    prompt_dataset_name = 'Reretrieval'

                all_qa_messages.append(
                    self.prompt_template_manager.render(name=f'rag_qa_{prompt_dataset_name}', prompt_user=prompt_user))

        # 步骤4: 进行推理
        if self.global_config.qa_inference_mode == "batch" and hasattr(self.generate_model, 'batch_infer'):
            # 使用批量推理
            logger.info(f"Using batch inference mode for {len(all_qa_messages)} queries")
            all_qa_results = self.generate_model.batch_infer(all_qa_messages, max_tokens=self.global_config.max_new_tokens)

            # 处理批量推理的返回结果
            if isinstance(all_qa_results, tuple) and len(all_qa_results) == 2:
                all_response_message, all_metadata = all_qa_results
            else:
                # 如果返回格式不同，进行适配
                all_response_message = all_qa_results
                all_metadata = [{"prompt_tokens": 0, "completion_tokens": 0}] * len(all_qa_results)
        else:
            # 使用单个推理
            logger.info(f"Using single inference mode for {len(all_qa_messages)} queries")
            all_qa_results = [self.generate_model.infer(qa_messages) for qa_messages in tqdm(all_qa_messages, desc="QA Reading")]

            # 检查返回值格式
            if all_qa_results and len(all_qa_results[0]) == 3:
                all_response_message, all_metadata, all_cache_hit = zip(*all_qa_results)
            else:
                all_response_message, all_metadata = zip(*all_qa_results)
            all_response_message, all_metadata = list(all_response_message), list(all_metadata)

        # 步骤5: 处理答案解析
        final_queries_solutions = []

        # 验证数量一致性
        if len(all_qa_messages) != len(queries_solutions):
            logger.error(f"Prompt count mismatch: {len(all_qa_messages)} prompts vs {len(queries_solutions)} queries")
            raise ValueError(f"Prompt count mismatch: expected {len(queries_solutions)}, got {len(all_qa_messages)}")

        if len(all_response_message) != len(queries_solutions):
            logger.error(f"Response count mismatch: {len(all_response_message)} responses vs {len(queries_solutions)} queries")
            raise ValueError(f"Response count mismatch: expected {len(queries_solutions)}, got {len(all_response_message)}")

        def parse_answer_with_markers(response_content):
            """尝试从响应中解析带有明确标记的答案"""
            answer_markers = ['Answer:', 'answer:', 'A:', 'a:', '答案:', '答:', 'Final Answer:', 'final answer:']

            for marker in answer_markers:
                if marker in response_content:
                    pred_ans = response_content.split(marker)[1].strip()
                    pred_ans = pred_ans.strip('.,!?;:')
                    if pred_ans and len(pred_ans) > 0:  # 确保答案不为空
                        return True, pred_ans
            return False, None

        for query_solution_idx, query_solution in tqdm(enumerate(queries_solutions), desc="Extraction Answers from LLM Response"):
            if generate_method == 'Reretrieval':
                # 从question_to_Reretrieval_result映射中获取对应的Reretrieval结果
                Reretrieval_result = question_to_Reretrieval_result.get(query_solution.question)
                if Reretrieval_result:
                    query_solution.reasoning_paths = Reretrieval_result.get("prediction", "")
                else:
                    query_solution.reasoning_paths = ""  # 对于使用默认方法的查询

            # 获取对应的响应
            response_content = all_response_message[query_solution_idx]
            original_prompt = all_qa_messages[query_solution_idx]

            try:
                # 首先尝试解析原始响应
                is_successful, parsed_answer = parse_answer_with_markers(response_content)

                if is_successful:
                    pred_ans = parsed_answer
                else:
                    # 如果解析失败，进行最多3次重试
                    max_retries = 3
                    current_response = response_content

                    for retry_attempt in range(1, max_retries + 1):
                        logger.info(f"Failed to parse answer for query: {query_solution.question}")
                        logger.info(f"Unparseable response (attempt {retry_attempt}): {current_response}")

                        try:
                            # 重新请求模型，使用原始提示
                            retry_result = self.generate_model.infer(original_prompt)

                            # 处理重试结果
                            if isinstance(retry_result, tuple) and len(retry_result) >= 2:
                                current_response = retry_result[0]
                            else:
                                current_response = retry_result

                            # 尝试解析重试响应
                            is_successful, parsed_answer = parse_answer_with_markers(current_response)

                            if is_successful:
                                pred_ans = parsed_answer
                                break
                        except Exception as retry_e:
                            logger.warning(f"Error during retry {retry_attempt} for query: {query_solution.question}, error: {retry_e}")
                            continue

                    # 如果所有重试都失败，使用最后一次响应的全部内容作为答案
                    if not is_successful:
                        pred_ans = current_response.strip()

            except Exception as e:
                logger.warning(f"Error in parsing the answer from the raw LLM QA inference response: {str(e)}!")
                pred_ans = response_content

            query_solution.answer = pred_ans
            final_queries_solutions.append(query_solution)

        # 步骤6: 准备详细的评估结果TODO 这一步遍历出问题
        detailed_results = []
        for idx, (query_solution, response_msg,  qa_message) in enumerate(
                zip(final_queries_solutions, all_response_message, all_qa_messages)):
            result_entry = {
                'query': query_solution.question,
                'retrieved_docs': query_solution.docs[:self.global_config.qa_top_k] if query_solution.docs else [],
                'doc_scores': query_solution.doc_scores[:self.global_config.qa_top_k].tolist() if hasattr(query_solution.doc_scores, 'tolist') else query_solution.doc_scores[:self.global_config.qa_top_k] if len(query_solution.doc_scores) > 0 else [],
                'reasoning_path': query_solution.reasoning_paths if hasattr(query_solution, 'reasoning_paths') else "",
                'answer': query_solution.answer,
                'response_message': response_msg,
                'final_prompt': qa_message
            }

            if gold_answers is not None and idx < len(gold_answers):
                result_entry['gold_answers'] = gold_answers[idx]#怎么对应的元素是字典格式？
            if gold_docs is not None and idx < len(gold_docs):
                result_entry['gold_docs'] = gold_docs[idx]

            detailed_results.append(result_entry)

        # 步骤7: 评估问答结果（如果有标准答案）
        overall_qa_results = None
        if gold_answers is not None:
            overall_qa_em_result, example_qa_em_results = qa_em_evaluator.calculate_metric_scores(
                gold_answers=gold_answers,
                predicted_answers=[qa_result.answer for qa_result in final_queries_solutions],
                aggregation_fn=np.max)
            overall_qa_f1_result, example_qa_f1_results = qa_f1_evaluator.calculate_metric_scores(
                gold_answers=gold_answers,
                predicted_answers=[qa_result.answer for qa_result in final_queries_solutions],
                aggregation_fn=np.max)

            # 合并结果并四舍五入
            overall_qa_em_result.update(overall_qa_f1_result)
            overall_qa_results = overall_qa_em_result
            overall_qa_results = {k: round(float(v), 4) for k, v in overall_qa_results.items()}
            logger.info(f"Load Reretrieval and QA - Evaluation results: {overall_qa_results}")

            # 将评估结果添加到详细结果中
            for idx, result_entry in enumerate(detailed_results):
                if idx < len(example_qa_em_results):
                    result_entry['evaluation_scores'] = {
                        'exact_match': example_qa_em_results[idx],
                        'f1_score': example_qa_f1_results[idx]
                    }

            # 保存黄金答案到QuerySolution对象
            for idx, q in enumerate(final_queries_solutions):
                if idx < len(gold_answers):
                    q.gold_answers = list(gold_answers[idx])
                if gold_docs is not None and idx < len(gold_docs):
                    q.gold_docs = gold_docs[idx]

        # 步骤8: 保存结果到文件
        model_name_clean =  self.global_config.llm_name.replace('/', '_').replace('\\', '_')

        try:
            save_path = os.path.join(
                self.global_config.save_dir,
                f"load_Reretrieval_qa_results_{model_name_clean.split('/')[-1]}_{self.global_config.dataset}_{generate_method}_from_{Reretrieval_results_file.split('/')[-1].replace('.json','')}.json"
            )
        except Exception as e:
            logger.error(f"Error creating save path: {e}")
            save_path = os.path.join(
                self.global_config.save_dir,
                f"load_Reretrieval_qa_results_temp.json"
            )

        # 处理需要序列化的数据
        def convert_to_serializable(obj):
            if isinstance(obj, set):
                return list(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, (np.ndarray, np.generic)):
                return obj.tolist()
            return obj

        save_data = {
            'overall_qa_results': convert_to_serializable(overall_qa_results),
            'detailed_results': convert_to_serializable(detailed_results),
            'model_name': self.global_config.llm_name,
            'generate_method': generate_method,
            'Reretrieval_results_file': Reretrieval_results_file,
            'loaded_Reretrieval_count': len(all_Reretrieval_results),
            "meta_Data": all_metadata
        }

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
            logger.info(f"Load Reretrieval and QA results saved to: {save_path}")
        except Exception as e:
            logger.error(f"Error saving Load Reretrieval and QA results: {e}")
            logger.error(f"Unserialized data type: {type(e.__cause__) if hasattr(e, '__cause__') else 'Unknown'}")

        # 返回结果
        if gold_answers is not None:
            return final_queries_solutions, all_response_message, all_metadata, overall_qa_results
        else:
            return final_queries_solutions, all_response_message, all_metadata

    def _build_Reretrieval_methods_suffix(self) -> str:
        """
        构建Reretrieval方法相关的文件名后缀
        
        Returns:
            str: 构建的文件名后缀
        """
        suffix_parts = []
        
        # 添加Reretrieval方法列表
        if self.global_config.Reretrieval_methods:
            methods_str = "_".join(self.global_config.Reretrieval_methods)
            suffix_parts.append(f"methods_{methods_str}")
        
        # 如果包含dynamic_search，添加相关参数
        if "dynamic_search" in self.global_config.Reretrieval_methods:
            # 添加enable_top_control状态
            if self.global_config.dynamic_search_enable_top_control:
                suffix_parts.append("topctrl_on")
                # 只有当enable_top_control为True时才添加type和value
                suffix_parts.append(f"type_{self.global_config.dynamic_search_top_type}")
                # 处理top_value，如果是浮点数则转换为百分比形式
                if self.global_config.dynamic_search_top_type == "ratio":
                    value_str = f"{int(self.global_config.dynamic_search_top_value * 100)}pct"
                else:
                    value_str = f"{int(self.global_config.dynamic_search_top_value)}"
                suffix_parts.append(f"val_{value_str}")
            else:
                suffix_parts.append("topctrl_off")
        
        # 添加路径过滤相关参数
        if self.global_config.enable_path_filter:
            suffix_parts.append("pathfilter_on")
            if self.global_config.path_filter_top_k is not None:
                suffix_parts.append(f"topk_{self.global_config.path_filter_top_k}")
            else:
                suffix_parts.append("topk_all")
        else:
            suffix_parts.append("pathfilter_off")
        
        # 添加路径反射分析相关参数
        if self.global_config.enable_path_reflection_analysis:
            suffix_parts.append("reflection_on")
        else:
            suffix_parts.append("reflection_off")
        
        # 添加路径标签相关参数
        if self.global_config.use_path_tags:
            suffix_parts.append("pathtags_on")
        else:
            suffix_parts.append("pathtags_off")
        
        # 用下划线连接所有部分
        return "_".join(suffix_parts) if suffix_parts else ""

    def reflect_paths_to_passages(self, all_Reretrieval_results: List[Dict],  
                                  top_n: int = 3, reflect_way: str = "full_triple") -> List[Dict]:
        """
        进行Reretrieval结果中的路径与passages的反射关系处理，将反射文档作为新的"passage"添加到结果中
        
        Args:
            all_Reretrieval_results: Reretrieval结果列表
            top_n: 前n个文档直接保留，默认为3
            reflect_way: 反射方式
                - "full_triple": 完整三元组匹配 (默认)
                - "partial_triple": 部分三元组匹配 (头实体-关系 或 尾实体-关系)
        
        Returns:
            更新后的Reretrieval结果列表，每个query的"passage"字段被替换为反射后的有效文档
        """
        logger.info(f"开始进行路径-文档反射处理... (top_n={top_n}, reflect_way={reflect_way})")
        
        def parse_path_to_triples(path_str: str) -> List[Tuple[str, str, str]]:
            """解析PATH格式字符串为三元组列表"""
            try:
                # 移除PATH标签
                path_content = path_str.replace("<PATH>", "").replace("</PATH>", "").strip()
                
                # 统一分隔符：将 " -> " 替换为 " - "，然后按 " - " 分割
                normalized_content = path_content.replace(" -> ", " - ")
                parts = [p.strip() for p in normalized_content.split(" - ")]
                
                triples = []
                # 路径格式: entity1 - relation1 - entity2 - relation2 - entity3 - ...
                for i in range(0, len(parts) - 2, 2):
                    if i + 2 < len(parts):
                        subject = parts[i].strip()
                        relation = parts[i + 1].strip()
                        object_ = parts[i + 2].strip()
                        if subject and relation and object_:
                            triple = (subject, relation, object_)
                            triples.append(triple)
                return triples
            except Exception as e:
                logger.warning(f"解析路径失败: {path_str}, 错误: {e}")
                return []
        
        def analyze_paths_with_passages(paths_list, passages, 
                                       top_n: int = 3, reflect_way: str = "full_triple") -> List[str]:
            """
            分析路径与passages的反射关系，返回有效的文档内容列表
            """
            path_triples = set()
            path_partial_triples = set()  # 存储部分三元组
            
            for path in paths_list:
                if isinstance(path, str):
                    triples = parse_path_to_triples(path)
                    for triple in triples:
                        path_triples.add(triple)
                        # 添加部分三元组：(头实体, 关系) 和 (尾实体, 关系)
                        if len(triple) >= 3:
                            path_partial_triples.add((triple[0], triple[1]))  # (头实体, 关系)
                            path_partial_triples.add((triple[2], triple[1]))  # (尾实体, 关系)
            
            valid_passages = []
            
            for passage_idx, passage in enumerate(passages):
                try:
                    # 获取passage对应的三元组
                    passage_triples = self.get_passage_triples(passage)
                    passage_triples_set = set(passage_triples)
                    
                    # 构建passage的部分三元组
                    passage_partial_triples = set()
                    for triple in passage_triples:
                        if len(triple) >= 3:
                            passage_partial_triples.add((triple[0], triple[1]))  # (头实体, 关系)
                            passage_partial_triples.add((triple[2], triple[1]))  # (尾实体, 关系)
                    
                    # 根据反射方式选择匹配策略
                    if reflect_way == "partial_triple":
                        # 部分三元组匹配：检查(头实体-关系)或(尾实体-关系)是否有交集
                        intersection = path_partial_triples.intersection(passage_partial_triples)
                    else:
                        # 完整三元组匹配（默认）
                        intersection = path_triples.intersection(passage_triples_set)
                    
                    # 前top_n个文档直接保留，或者有匹配的三元组
                    if passage_idx < top_n or len(intersection) > 0:
                        valid_passages.append(passage)
                        
                except Exception as e:
                    logger.warning(f"处理passage时出错: {e}")
            
            return valid_passages

        
        # 处理每个query
        updated_Reretrieval_results = []
        for Reretrieval_result in all_Reretrieval_results:
            query = Reretrieval_result.get("question", "")
            filtered_predictions = Reretrieval_result.get("prediction", [])
            passages = Reretrieval_result.get("passage", [])
            
            if not filtered_predictions or not passages or filtered_predictions is [] or passages is []:
                logger.debug(f"跳过查询 '{query}': 缺少预测路径或文档")
                updated_Reretrieval_results.append(Reretrieval_result)
                continue
            
            # 进行反射分析，获取有效的文档
            filtered_valid_passages = analyze_paths_with_passages(
                filtered_predictions, passages, top_n, reflect_way
            )
            
            # 创建更新后的结果
            updated_result = Reretrieval_result.copy()
            updated_result["passage"] = filtered_valid_passages  # 替换为反射后的文档
            updated_result["reflection_metadata"] = {
                "top_n": top_n,
                "reflect_way": reflect_way,
                "original_passage_count": len(passages),
                "reflected_passage_count": len(filtered_valid_passages)
            }
            
            updated_Reretrieval_results.append(updated_result)
        
        logger.info(f"路径-文档反射处理完成，处理了 {len(updated_Reretrieval_results)} 个查询")
        return updated_Reretrieval_results

    def analyze_path_passage_reflection(self, all_Reretrieval_results: List[Dict], Reretrieval_method_suffix: str) -> Dict:
        """
        分析Reretrieval结果中的路径与passages的反射关系
        
        Args:
            all_Reretrieval_results: Reretrieval预测结果列表
            Reretrieval_method_suffix: Reretrieval方法后缀，用于文件命名
            
        Returns:
            包含反射分析结果的字典
        """
        logger.info("开始进行路径-文档反射分析...")
        
        def parse_path_to_triples(path_str: str) -> List[Tuple[str, str, str]]:
            """解析PATH格式字符串为三元组列表"""
            try:
                # 移除PATH标签
                path_content = path_str.replace("<PATH>", "").replace("</PATH>", "").strip()
                
                # 统一分隔符：将 " -> " 替换为 " - "，然后按 " - " 分割
                normalized_content = path_content.replace(" -> ", " - ")
                parts = [p.strip() for p in normalized_content.split(" - ")]
                
                logger.debug(f"解析路径 '{path_content}' 标准化后: '{normalized_content}'")
                logger.debug(f"分割得到部分: {parts}")
                
                triples = []
                # 路径格式: entity1 - relation1 - entity2 - relation2 - entity3 - ...
                # 每3个部分可以构成一个三元组，但要考虑路径的连续性
                for i in range(0, len(parts) - 2, 2):  # 步长为2，因为路径中实体和关系交替出现
                    if i + 2 < len(parts):
                        subject = parts[i].strip()
                        relation = parts[i + 1].strip() 
                        object_ = parts[i + 2].strip()
                        if subject and relation and object_:  # 确保没有空字符串
                            triple = (subject, relation, object_)
                            triples.append(triple)
                            logger.debug(f"构建三元组: {triple}")
                
                logger.debug(f"从路径 '{path_str}' 解析出 {len(triples)} 个三元组")
                return triples
            except Exception as e:
                logger.warning(f"解析路径失败: {path_str}, 错误: {e}")
                return []
        
        def analyze_paths_with_passages(paths_list, passages, analysis_type="filtered"):
            """分析路径与passages的反射关系的公共函数"""
            # 从所有路径中提取三元组
            path_triples = set()
            for path in paths_list:
                if isinstance(path, str):
                    triples = parse_path_to_triples(path)
                    for triple in triples:
                        path_triples.add(triple)
            
            # 分析每个passage
            valid_passages = []
            passage_analysis = []
            
            for passage_idx, passage in enumerate(passages):
                try:
                    # 获取passage对应的三元组
                    passage_triples = self.get_passage_triples(passage)
                    passage_triples_set = set(passage_triples)
                    
                    # 检查是否有交集
                    intersection = path_triples.intersection(passage_triples_set)
                    
                    passage_info = {
                        "passage_index": passage_idx,
                        "passage_content": passage[:200] + "..." if len(passage) > 200 else passage,  # 截断显示
                        "passage_triples_count": len(passage_triples),
                        "matched_triples_count": len(intersection),
                        "matched_triples": list(intersection),
                        "is_valid": len(intersection) > 0
                    }
                    
                    passage_analysis.append(passage_info)
                    
                    # 如果有匹配的三元组，则认为是有效passage
                    if len(intersection) > 0:
                        valid_passages.append({
                            "passage_index": passage_idx,
                            "passage_content": passage,
                            "matched_triples": list(intersection)
                        })
                        
                except Exception as e:
                    logger.warning(f"处理passage时出错: {e}")
                    passage_analysis.append({
                        "passage_index": passage_idx,
                        "passage_content": passage[:200] + "..." if len(passage) > 200 else passage,
                        "error": str(e),
                        "is_valid": False
                    })
            
            return {
                "path_triples_count": len(path_triples),
                "path_triples": list(path_triples),
                "valid_passages_count": len(valid_passages),
                "valid_passages": valid_passages,
                "passage_analysis": passage_analysis,
                "reflection_rate": len(valid_passages) / len(passages) if passages else 0
            }
        
        reflection_results = []
        total_queries = len(all_Reretrieval_results)
        
        # 统计变量 - 分别为原始路径和过滤后路径
        original_matched_passages_count = 0
        filtered_matched_passages_count = 0
        total_passages_count = 0
        
        # 为每个Reretrieval结果进行反射分析
        for Reretrieval_result in tqdm(all_Reretrieval_results, desc="Processing path-passage reflection"):
            query = Reretrieval_result.get("question", "")
            filtered_predictions = Reretrieval_result.get("prediction", [])
            original_predictions = Reretrieval_result.get("original_prediction", [])
            passages = Reretrieval_result.get("passage", [])
            path_filter_applied = Reretrieval_result.get("path_filter_applied", False)
            
            if not filtered_predictions or not passages:
                logger.debug(f"跳过查询 '{query}': 缺少预测路径或文档")
                continue
            
            total_passages_count += len(passages)
            
            # 分析过滤后的路径
            filtered_analysis = analyze_paths_with_passages(filtered_predictions, passages, "filtered")
            filtered_matched_passages_count += filtered_analysis["valid_passages_count"]
            
            # 构建查询结果，默认包含过滤后的分析
            query_result = {
                "query": query,
                "filtered_paths": filtered_predictions,
                "filtered_analysis": filtered_analysis,
                "total_passages": len(passages),
                "path_filter_applied": path_filter_applied
            }
            
            # 如果有原始路径，也进行分析
            if original_predictions and path_filter_applied:
                original_analysis = analyze_paths_with_passages(original_predictions, passages, "original")
                original_matched_passages_count += original_analysis["valid_passages_count"]
                
                query_result.update({
                    "original_paths": original_predictions,
                    "original_analysis": original_analysis,
                    "filter_effectiveness": {
                        "original_reflection_rate": original_analysis["reflection_rate"],
                        "filtered_reflection_rate": filtered_analysis["reflection_rate"],
                        "improvement": filtered_analysis["reflection_rate"] - original_analysis["reflection_rate"],
                        "original_path_count": len(original_predictions),
                        "filtered_path_count": len(filtered_predictions),
                        "path_reduction": len(original_predictions) - len(filtered_predictions)
                    }
                })
                
                logger.debug(f"查询 '{query}' - 原始路径: {len(original_predictions)}, 过滤后: {len(filtered_predictions)}, "
                           f"原始反射率: {original_analysis['reflection_rate']:.3f}, 过滤后反射率: {filtered_analysis['reflection_rate']:.3f}")
            else:
                # 如果没有原始路径信息，使用过滤后的路径作为原始路径计数
                original_matched_passages_count += filtered_analysis["valid_passages_count"]
                
                query_result.update({
                    "original_paths": filtered_predictions,
                    "original_analysis": filtered_analysis,
                    "filter_effectiveness": {
                        "note": "No original paths available - path filtering was not applied or original paths were not saved"
                    }
                })
                
                logger.debug(f"查询 '{query}' - 只有过滤后路径: {len(filtered_predictions)}, 反射率: {filtered_analysis['reflection_rate']:.3f}")
            
            reflection_results.append(query_result)
        
        # 构建总体统计
        queries_with_path_filter = sum(1 for r in reflection_results if r.get("path_filter_applied", False))
        queries_with_original_paths = sum(1 for r in reflection_results 
                                        if r.get("original_paths") and r.get("path_filter_applied", False))
        
        # 计算平均反射率
        avg_original_reflection_rate = sum(r.get("original_analysis", {}).get("reflection_rate", 0) 
                                         for r in reflection_results) / len(reflection_results) if reflection_results else 0
        avg_filtered_reflection_rate = sum(r.get("filtered_analysis", {}).get("reflection_rate", 0) 
                                         for r in reflection_results) / len(reflection_results) if reflection_results else 0
        
        # 计算过滤效果统计
        filter_improvements = []
        path_reductions = []
        for r in reflection_results:
            if r.get("filter_effectiveness") and "improvement" in r["filter_effectiveness"]:
                filter_improvements.append(r["filter_effectiveness"]["improvement"])
                path_reductions.append(r["filter_effectiveness"]["path_reduction"])
        
        overall_stats = {
            "total_queries": total_queries,
            "total_passages": total_passages_count,
            
            # 原始路径统计
            "original_matched_passages": original_matched_passages_count,
            "original_overall_reflection_rate": original_matched_passages_count / total_passages_count if total_passages_count > 0 else 0,
            "original_queries_with_valid_passages": sum(1 for r in reflection_results if r.get("original_analysis", {}).get("valid_passages_count", 0) > 0),
            "original_average_reflection_rate_per_query": avg_original_reflection_rate,
            
            # 过滤后路径统计
            "filtered_matched_passages": filtered_matched_passages_count,
            "filtered_overall_reflection_rate": filtered_matched_passages_count / total_passages_count if total_passages_count > 0 else 0,
            "filtered_queries_with_valid_passages": sum(1 for r in reflection_results if r.get("filtered_analysis", {}).get("valid_passages_count", 0) > 0),
            "filtered_average_reflection_rate_per_query": avg_filtered_reflection_rate,
            
            # 过滤效果统计
            "path_filter_statistics": {
                "queries_with_path_filter_applied": queries_with_path_filter,
                "queries_with_original_paths_saved": queries_with_original_paths,
                "average_reflection_rate_improvement": sum(filter_improvements) / len(filter_improvements) if filter_improvements else 0,
                "average_path_reduction": sum(path_reductions) / len(path_reductions) if path_reductions else 0,
                "queries_with_positive_improvement": sum(1 for imp in filter_improvements if imp > 0),
                "queries_with_negative_improvement": sum(1 for imp in filter_improvements if imp < 0),
                "queries_with_no_change": sum(1 for imp in filter_improvements if imp == 0)
            }
        }
        
        # 构建完整结果
        complete_result = {
            "analysis_metadata": {
                "timestamp": datetime.now().isoformat(),
                "Reretrieval_method_suffix": Reretrieval_method_suffix,
                "dataset": self.global_config.dataset,
                "model_name": self.global_config.llm_name
            },
            "overall_statistics": overall_stats,
            "query_results": reflection_results
        }
        
        logger.info(f"路径-文档反射分析完成:")
        logger.info(f"  - 总查询数: {overall_stats['total_queries']}")
        logger.info(f"  - 总文档数: {overall_stats['total_passages']}")
        logger.info(f"  - 原始路径匹配文档数: {overall_stats['original_matched_passages']}")
        logger.info(f"  - 过滤后路径匹配文档数: {overall_stats['filtered_matched_passages']}")
        logger.info(f"  - 原始路径整体反射率: {overall_stats['original_overall_reflection_rate']:.4f}")
        logger.info(f"  - 过滤后路径整体反射率: {overall_stats['filtered_overall_reflection_rate']:.4f}")
        logger.info(f"  - 启用路径过滤的查询数: {overall_stats['path_filter_statistics']['queries_with_path_filter_applied']}")
        logger.info(f"  - 保存原始路径的查询数: {overall_stats['path_filter_statistics']['queries_with_original_paths_saved']}")
        if overall_stats['path_filter_statistics']['queries_with_original_paths_saved'] > 0:
            logger.info(f"  - 平均反射率提升: {overall_stats['path_filter_statistics']['average_reflection_rate_improvement']:.4f}")
            logger.info(f"  - 平均路径减少数量: {overall_stats['path_filter_statistics']['average_path_reduction']:.1f}")
            logger.info(f"  - 反射率提升的查询数: {overall_stats['path_filter_statistics']['queries_with_positive_improvement']}")
            logger.info(f"  - 反射率下降的查询数: {overall_stats['path_filter_statistics']['queries_with_negative_improvement']}")
        
        return complete_result

    def save_path_reflection_results(self, reflection_results: Dict, Reretrieval_method_suffix: str, Reretrieval_way: str = None, Reretrieval_model: str = None) -> str:
        """
        保存路径反射分析结果到JSON文件
        
        Args:
            reflection_results: 反射分析结果
            Reretrieval_method_suffix: Reretrieval方法后缀
            Reretrieval_way: 生成方式（如 "beam2", "greedy1" 等）
            Reretrieval_model: Reretrieval模型名称
            
        Returns:
            保存的文件路径
        """
        try:
            # 构建完整的文件名，包含数据集、模型、生成方式等详细参数信息
            base_filename = f"path_reflect_{self.global_config.dataset}_{self.global_config.llm_name.split('/')[-1].replace('/', '_')}"
            
            # 添加生成方式（包含k值）
            if Reretrieval_way:
                base_filename += f"_{Reretrieval_way}"
            
            # 添加Reretrieval_top_k参数
            base_filename += f"_{self.global_config.Reretrieval_top_k}"
            
            # 添加Reretrieval模型名称
            if Reretrieval_model:
                model_clean = Reretrieval_model.split('/')[-1].replace('/', '_')
                base_filename += f"_{model_clean}"
            
            if Reretrieval_method_suffix:
                filename = f"{base_filename}_{Reretrieval_method_suffix}.json"
            else:
                filename = f"{base_filename}.json"
                
            save_path = os.path.join(self.global_config.save_dir, filename)
            
            # 处理需要序列化的数据
            def convert_to_serializable(obj):
                if isinstance(obj, set):
                    return list(obj)
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, (np.ndarray, np.generic)):
                    return obj.tolist()
                return obj
            
            # 保存结果
            serializable_results = convert_to_serializable(reflection_results)
            
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(serializable_results, f, ensure_ascii=False, indent=2)
            
            logger.info(f"路径反射分析结果已保存到: {save_path}")
            return save_path
            
        except Exception as e:
            logger.error(f"保存路径反射分析结果时出错: {e}")
            # 尝试保存到临时文件
            temp_filename = f"path_reflect_temp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            temp_path = os.path.join(self.global_config.save_dir, temp_filename)
            try:
                with open(temp_path, 'w', encoding='utf-8') as f:
                    json.dump(serializable_results, f, ensure_ascii=False, indent=2)
                logger.info(f"路径反射分析结果已保存到临时文件: {temp_path}")
                return temp_path
            except Exception as e2:
                logger.error(f"保存到临时文件也失败: {e2}")
                return ""

    def _build_qa_prompts(self, queries: List[QuerySolution],  question_to_Reretrieval_result) -> List[str]:
        """
        构建包含推理路径的QA prompts
        
        Args:
            queries: 查询解决方案列表
            all_Reretrieval_results: Reretrieval结果列表
            question_to_Reretrieval_result: 问题到Reretrieval结果的映射
            
        Returns:
            List[str]: QA prompts列表
        """
        all_qa_messages = []

        for query_solution in tqdm(queries, desc="Building Reretrieval prompts"):
            # 获取对应的Reretrieval结果
            Reretrieval_result = question_to_Reretrieval_result.get(query_solution.question)

            # 如果Reretrieval预测为空或没有找到结果，使用默认方法
            if (Reretrieval_result is None or
                Reretrieval_result.get("prediction", "") == "" or Reretrieval_result.get("prediction", "") == []):

                logger.info(f"Using default method for query: {query_solution.question}")
                # 使用默认的RAG方法构建prompt
                # 安全地获取文档，避免索引越界
                max_docs = min(len(query_solution.docs), self.global_config.qa_top_k)
                retrieved_passages = query_solution.docs[:max_docs]

                prompt_user = ''
                for passage in retrieved_passages:
                    prompt_user += f'Wikipedia Title: {passage}\n\n'
                prompt_user += 'Question: ' + query_solution.question + '\nThought: '

                if self.prompt_template_manager.is_template_name_valid(name=f'rag_qa_{self.global_config.dataset}'):
                    prompt_dataset_name = self.global_config.dataset
                else:
                    logger.debug(
                        f"rag_qa_{self.global_config.dataset} does not have a customized prompt template. Using MUSIQUE's prompt template instead.")
                    prompt_dataset_name = 'musique'

                all_qa_messages.append(
                    self.prompt_template_manager.render(name=f'rag_qa_{prompt_dataset_name}', prompt_user=prompt_user))
            else:
                # 使用Reretrieval结果构建prompt
                prompt_user = ''
                # 安全地获取passage，避免索引越界
                Reretrieval_passages = Reretrieval_result.get("passage", [])
                # 限制passage数量，避免超过qa_top_k
                max_passages = min(len(Reretrieval_passages), self.global_config.qa_top_k)
                Reretrieval_passages = Reretrieval_passages[:max_passages]
                
                for passage in Reretrieval_passages:
                    prompt_user += f'Wikipedia Title: {passage}\n'
                prompt_user += '# Question: ' + Reretrieval_result.get("question") + '\n\n'
                prompt_user += f'# Information association paths: {Reretrieval_result.get("prediction")}\n\n'
                prompt_user += '\nThought: '

                if self.prompt_template_manager.is_template_name_valid(name=f'rag_qa_{self.global_config.dataset}'):
                    prompt_dataset_name = self.global_config.dataset
                else:
                    logger.debug(
                        f"rag_qa_{self.global_config.dataset} does not have a customized prompt template. Using Reretrieval's prompt template instead.")
                    prompt_dataset_name = 'Reretrieval'

                all_qa_messages.append(
                    self.prompt_template_manager.render(name=f'rag_qa_{prompt_dataset_name}', prompt_user=prompt_user))
        
        return all_qa_messages

    def _build_qa_prompts_with_new_function(self, queries: List[QuerySolution], question_to_Reretrieval_result) -> List[str]:
        """
        使用新的build_qa_prompt函数构建QA prompts
        
        Args:
            queries: 查询解决方案列表
            question_to_Reretrieval_result: 问题到Reretrieval结果的映射
            
        Returns:
            List[str]: QA prompts列表
        """
        all_qa_messages = []
        
        for query_solution in tqdm(queries, desc="Building QA prompts with new function"):
            # 获取对应的Reretrieval结果
            Reretrieval_result = question_to_Reretrieval_result.get(query_solution.question)
            
            # 确定prompt_template_type
            if (Reretrieval_result is None or 
                Reretrieval_result.get("prediction", []) == [] or 
                Reretrieval_result.get("prediction", "") == ""):
                # 如果Reretrieval预测为空或没有这个字段，使用default
                prompt_template_type = "default"
            else:
                # 根据模型名称确定prompt_template_type
                llm_name = self.global_config.llm_name.lower()
                if "3b" in llm_name or "3B" in llm_name:
                    prompt_template_type = "simple"
                elif "70b" in llm_name or "70B" in llm_name:
                    prompt_template_type = "gcd"
                else:
                    prompt_template_type = "gcd"
            
            # 准备参数
            question = query_solution.question
            prediction_paths = Reretrieval_result.get("prediction", []) if Reretrieval_result else []
            docs = Reretrieval_result.get("passage", []) if Reretrieval_result else query_solution.docs
            
            # 确保prediction_paths是列表格式
            if isinstance(prediction_paths, str):
                prediction_paths = [prediction_paths] if prediction_paths else []
            
            # 调用build_qa_prompt函数
            prompt = self.build_qa_prompt(question, prediction_paths, docs, prompt_template_type)
            all_qa_messages.append(prompt)
        
        return all_qa_messages

    def build_qa_prompt(self, question: str, prediction_paths: List[str], docs: List[str],
                        prompt_template_type: str = "gcd") -> str:
        """
        构建QA prompt

        Args:
            question: 问题文本
            prediction_paths: 预测路径列表
            docs: 文档列表
            prompt_template_type: 提示模板类型，可选 'gcd', 'default', 'simple'

        Returns:
            str: 构建的prompt
        """
        if prompt_template_type == "simple":
            # 使用简单QA模板（直接输出答案）
            prompt_user = 'context:\n'

            # 添加文档作为context
            for i, passage in enumerate(docs, 1):
                prompt_user += f'{i}. title: {passage}\n'

            prompt_user += f'question: {question}\n'
            prompt_user += 'the correct answer is:'

            # 使用简单QA模板
            prompt_user = self.prompt_template_manager.render(name='rag_qa_simple', prompt_user=prompt_user)


        elif prompt_template_type == "gcd" and prediction_paths and prediction_paths != []:
            # 使用GCD模板（包含文档和路径）
            prompt_user = ''

            # 添加文档
            for passage in docs:
                prompt_user += f'Wikipedia Title: {passage}\n'
            prompt_user += f'# Question: {question}\n\n'
            prompt_user += f'# Information association paths: {prediction_paths}\n\n'
            prompt_user += 'Thought: '

            # 使用RAG模板
            prompt_user = self.prompt_template_manager.render(name='rag_qa_gcd', prompt_user=prompt_user)

        elif prompt_template_type == "default":
            # 使用默认RAG模板（仅使用文档）
            prompt_user = ''

            # 添加文档
            for passage in docs:
                prompt_user += f'Wikipedia Title: {passage}\n\n'
            prompt_user += f'Question: {question}\nThought: '

            # 使用RAG模板
            prompt_user = self.prompt_template_manager.render(name='rag_qa_musique', prompt_user=prompt_user)

        else:
            # 使用默认RAG模板（仅使用文档）
            prompt_user = ''

            # 添加文档
            for passage in docs:
                prompt_user += f'Wikipedia Title: {passage}\n\n'
            prompt_user += f'Question: {question}\nThought: '

            # 使用RAG模板
            prompt_user = self.prompt_template_manager.render(name='rag_qa_musique', prompt_user=prompt_user)

        return prompt_user

    def _build_default_qa_prompts(self, queries: List[QuerySolution]) -> List[str]:
        """
        构建默认的QA prompts（不使用Reretrieval）
        
        Args:
            queries: 查询解决方案列表
            
        Returns:
            List[str]: QA prompts列表
        """
        all_qa_messages = []
        
        for query_solution in tqdm(queries, desc="Collecting QA prompts"):
            # 安全地获取文档，避免索引越界
            max_docs = min(len(query_solution.docs), self.global_config.qa_top_k)
            retrieved_passages = query_solution.docs[:max_docs]

            prompt_user = ''
            for passage in retrieved_passages:
                prompt_user += f'Wikipedia Title: {passage}\n\n'
            prompt_user += 'Question: ' + query_solution.question + '\nThought: '

            if self.prompt_template_manager.is_template_name_valid(name=f'rag_qa_{self.global_config.dataset}'):
                prompt_dataset_name = self.global_config.dataset
            else:
                logger.debug(
                    f"rag_qa_{self.global_config.dataset} does not have a customized prompt template. Using MUSIQUE's prompt template instead.")
                prompt_dataset_name = 'musique'

            all_qa_messages.append(
                self.prompt_template_manager.render(name=f'rag_qa_{prompt_dataset_name}', prompt_user=prompt_user))
        
        return all_qa_messages