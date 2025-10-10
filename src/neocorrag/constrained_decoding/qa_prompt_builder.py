import src.neocorrag.constrained_decoding.utils as utils
import random
from typing import Callable
from .trie import MarisaTrie
import logging

logger = logging.getLogger(__name__)
# Prompt template definitions
ROG_ROMPT_TEMPLATE = """{instruction}

{input}"""

PROMPT_TEMPLATE = """{input}

{instruction}"""


class GraphConstrainedPromptBuilder(object):
    """
    Graph-constrained prompt builder base class

    Responsible for building knowledge graph-based prompts and creating prefix trees for constrained decoding
    """

    def __init__(self, tokenizer, prompt="zero-shot", undirected=False, index_path_length=2, add_rule=False,
                 Reretrieval_methods=None, use_path_tags=True) -> None:
        """
        Initialize graph-constrained prompt builder

        Args:
            tokenizer: Tokenizer
            prompt: Prompt mode ("zero-shot", "few-shot", etc.)
            undirected: Whether to use undirected graph
            index_path_length: Maximum graph index path length
            add_rule: Whether to add rule reasoning
            Reretrieval_methods: Reretrieval methods list for controlling various features
            use_path_tags: Whether to use <PATH></PATH> tags
        """
        self.tokenizer = tokenizer
        self.prompt = prompt
        self.undirected = undirected
        self.index_path_length = index_path_length
        self.add_rule = add_rule
        self.Reretrieval_methods = Reretrieval_methods if Reretrieval_methods is not None else []
        self.use_path_tags = use_path_tags
        self.prompt_template = self.get_prompt_template(self.prompt)

    def get_prompt_template(self, template_name):
        """
        Get corresponding prompt template by template name

        Args:
            template_name: Template name

        Returns:
            Corresponding prompt template string
        """
        try:
            template_name = template_name.upper().replace("-", "_") + "_PROMPT"
            return self.__getattribute__(template_name)
        except:
            raise ValueError(f"The template name: {template_name} is not valid.")

    def format_input_with_template(self, question, start_entities, docs, choices=[]):
        """
        Format input using template

        Args:
            question: Question text
            start_entities: Starting entities list
            choices: Choices list (multiple choice)

        Returns:
            Formatted input text
        """
        if len(choices) > 0:
            return self.prompt_template.format(
                question=question, entities=",".join(start_entities), docs=docs, choices="\n".join(choices)
            )
        else:
            return self.prompt_template.format(
                question=question, entities=",".join(start_entities), docs=docs
            )

    def apply_rules(self, graph, rules, source_entities):
        """
        Apply reasoning rules to knowledge graph

        Args:
            graph: Knowledge graph
            rules: Reasoning rules list
            source_entities: Source entities list

        Returns:
            Path list after applying rules
        """
        results = []
        for entity in source_entities:
            for rule in rules:
                res = utils.bfs_with_rule(graph, entity, rule)
                results.extend(res)
        return results

    def get_graph_index(self, question_dict):
        """
        构建图索引（前缀树），用于约束解码

        Args:
            question_dict: 问题数据字典

        Returns:
            MarisaTrie对象，包含所有有效路径的前缀树
        """
        # TODO 需要修改为基于所有的问题中的实体进行搜索，搜索出所有的路径，之后是否需要对于高于某个阈值的结果查看所有的路径
        # 尝试加载预构建的索引
        if "paths" in question_dict:
            paths_list = question_dict["paths"]
        else:
            # 构建知识图谱
            g = utils.build_graph(question_dict["graph"], self.undirected)
            if self.add_rule:
                # 如果启用规则推理，使用规则生成路径
                #
                rules = question_dict['predicted_paths']
                if len(rules) > 0:
                    paths_list = self.apply_rules(g, rules, question_dict["q_entity"])
                else:
                    paths_list = utils.dfs(g, question_dict["q_entity"], self.index_path_length)
            else:
                # 使用深度优先搜索生成路径
                paths_list = utils.dfs(g, question_dict["q_entity"], self.index_path_length)

        # 将路径转换为字符串格式
        paths_list_str = [utils.path_to_string(p, use_path_tags=self.use_path_tags) for p in paths_list]
        if len(paths_list_str) == 0:
            return None

        # 对路径字符串进行tokenize
        tokenized_paths = self.tokenizer(
            paths_list_str, padding=False, add_special_tokens=False
        ).input_ids

        # 为每个路径添加结束token
        tokenized_path_list = [
            ids + [self.tokenizer.eos_token_id] for ids in tokenized_paths
        ]

        # 构建MarisaTrie前缀树
        return MarisaTrie(tokenized_path_list, max_token_id=len(self.tokenizer) + 1)

    def process_input(self, question_dict, return_trie=True, embedding_model=None):
        """
        处理输入数据，构建提示词和前缀树

        Args:
            question_dict: 问题数据字典
            return_trie: 是否返回前缀树

        Returns:
            (input_text, ground_paths, trie)
        """
        question = question_dict["question"]
        start_node = question_dict["Reretrieval_entity"]
        docs = question_dict.get("docs", [])
        # answer_node = question_dict["a_entity"]
        choices = question_dict.get("choices", [])

        trie = None
        if return_trie:
            # trie = self.get_graph_index(question_dict)
            trie = self.get_graph_index_with_all_paths(question_dict, embedding_model=embedding_model)

        # 构建知识图谱并获取真实路径
        # g = utils.build_graph(question_dict["graph"], self.undirected)
        # truth_paths = utils.get_truth_paths(start_node, answer_node, g)
        # ground_paths = [utils.path_to_string(path) for path in truth_paths]

        # 确保问题以问号结尾
        if not question.endswith("?"):
            question += "?"

        # 格式化输入TODO 这里得追加参考文档,同时对于70B以下和以上的使用不同的prompt
        input_text = self.format_input_with_template(question, start_node, docs=docs, choices=choices)
        return input_text, trie  # input_text, ground_paths, trie

    def get_graph_index_with_all_paths(self, question_dict, all_entities=None, embedding_model=None, top_k=1,
                                       max_length=5):
        """
        使用新的dfs_all_paths函数，找到所有与实体相关的路径

        Args:
            question_dict: 问题数据字典
            all_entities: 所有问题中的实体列表
            embedding_model: 嵌入模型，用于计算相似度
            top_k: 为每个实体找到相似度最高的前k个图节点
            max_length: 最大路径长度，如果为None则不限制长度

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
            # 构建知识图谱 TODO 现在无向图 但是后续可能修改有向图的消融
            g = utils.build_graph(question_dict["graph"], self.undirected)

            # 步骤1：实体到图节点的关联
            expanded_entities, expanded_relations = utils.find_similar_nodes_for_entities(
                g, all_entities, embedding_model, top_k
            )

            print(f"Original entities and relations: {all_entities}")
            print(f"Expanded entities: {expanded_entities}")
            print(f"Expanded relations: {expanded_relations}")

            # 步骤2：使用新的dfs_all_paths函数找到所有相关路径
            # 检查是否启用关系过滤
            enable_relation_filter = "relation_filter" in self.Reretrieval_methods
            # 检查是否启用动态搜索
            enable_dynamic_search = "dynamic_search" in self.Reretrieval_methods

            if enable_dynamic_search:
                # 使用动态搜索方法
                logger.info("启用动态搜索路径方法")
                # 需要传递查询、嵌入模型和fact_embedding_store
                # 这些参数需要从外部传入，暂时使用默认的dfs_all_paths
                # 在实际调用时会在NeocorRAG中处理
                paths_list = utils.dfs_all_paths(g, expanded_entities, relation_list=expanded_relations,
                                                 max_length=max_length, enable_relation_filter=enable_relation_filter)
            elif self.add_rule:
                # 如果启用规则推理，先应用规则，然后使用dfs_all_paths
                rules = question_dict.get('predicted_paths', [])
                if len(rules) > 0:
                    paths_list = self.apply_rules(g, rules, expanded_entities)
                else:
                    # 如果没有规则，直接使用dfs_all_paths
                    paths_list = utils.dfs_all_paths(g, expanded_entities, relation_list=expanded_relations,
                                                     max_length=max_length,
                                                     enable_relation_filter=enable_relation_filter)
            else:
                # 直接使用dfs_all_paths找到所有相关路径
                paths_list = utils.dfs_all_paths(g, expanded_entities, relation_list=expanded_relations,
                                                 max_length=max_length, enable_relation_filter=enable_relation_filter)

        # TODO 去重路径,是否有意义
        unique_paths = []
        seen_paths = set()
        for path in paths_list:
            path_str = utils.path_to_string(path, use_path_tags=self.use_path_tags)
            if path_str not in seen_paths:
                unique_paths.append(path)
                seen_paths.add(path_str)

        print(f"Total paths found: {len(paths_list)}")
        print(f"Unique paths after deduplication: {len(unique_paths)}")

        # 将路径转换为字符串格式
        paths_list_str = [utils.path_to_string(p, use_path_tags=self.use_path_tags) for p in unique_paths]
        if len(paths_list_str) == 0:
            return None

        # 对路径字符串进行tokenize
        tokenized_paths = self.tokenizer(
            paths_list_str, padding=False, add_special_tokens=False
        ).input_ids

        # 为每个路径添加结束token
        tokenized_path_list = [
            ids + [self.tokenizer.eos_token_id] for ids in tokenized_paths
        ]

        # 构建MarisaTrie前缀树
        return MarisaTrie(tokenized_path_list, max_token_id=len(self.tokenizer) + 1)

    def get_graph_index_with_dynamic_search(self, question_dict, query, embedding_model, fact_embedding_store,
                                            all_entities=None, top_k=1, max_length=5, triple_embeddings_cache=None,
                                            enable_top_control=True, top_type="fixed", top_value=50,max_search_paths=50):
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
            g = utils.build_graph(question_dict["graph"], self.undirected)

            # 步骤1：实体到图节点的关联
            expanded_entities, expanded_relations = utils.find_similar_nodes_for_entities(
                g, all_entities, embedding_model, top_k
            )

            print(f"Original entities and relations: {all_entities}")
            print(f"Expanded entities: {expanded_entities}")
            print(f"Expanded relations: {expanded_relations}")

            # 步骤2：使用动态搜索方法
            enable_dynamic_search = "dynamic_search" in self.Reretrieval_methods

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
                enable_relation_filter = "relation_filter" in self.Reretrieval_methods
                paths_list = utils.dfs_all_paths(g, expanded_entities, relation_list=expanded_relations,
                                                 max_length=max_length, enable_relation_filter=enable_relation_filter)

        # TODO 去重路径
        unique_paths = []
        seen_paths = set()
        for path in paths_list:
            path_str = utils.path_to_string(path, use_path_tags=self.use_path_tags)
            if path_str not in seen_paths:
                unique_paths.append(path)
                seen_paths.add(path_str)

        print(f"Total paths found: {len(paths_list)}")
        print(f"Unique paths after deduplication: {len(unique_paths)}")

        # 将路径转换为字符串格式
        paths_list_str = [utils.path_to_string(p, use_path_tags=self.use_path_tags) for p in unique_paths]
        if len(paths_list_str) == 0:
            return None

        # 按路径自身的起始实体进行分组
        entity_paths = {}
        for path in paths_list_str:
            # 提取路径的起始实体（假设路径格式为 "entity - relation -> ..."）
            if " - " in path:
                start_entity = path.split(" - ")[0].strip()
                # 不再检查是否在query_entities_with_relation中，直接按起始实体分组
                if start_entity not in entity_paths:
                    entity_paths[start_entity] = []
                entity_paths[start_entity].append(path)
            else:
                # 如果路径格式不符合预期，尝试其他解析方式
                print(f"警告: 无法解析路径格式: {path}")

        print(f"按路径起始实体分组: {[(entity, len(paths)) for entity, paths in entity_paths.items()]}")

        # 对每个实体分别进行路径生成
        all_tries,all_entities = [],[]
        for entity, entity_search_paths in entity_paths.items():
            print(f"  处理实体 '{entity}': {len(entity_search_paths)} 条路径")

            # 应用路径数量限制
            if max_search_paths is not None and max_search_paths > 0:
                original_count = len(entity_search_paths)
                entity_search_paths = entity_search_paths[:max_search_paths]
                print(f"    路径限制: 从 {original_count} 条路径限制到 {len(entity_search_paths)} 条路径")

            if not entity_search_paths:
                print(f"    警告: 实体 '{entity}' 没有有效路径，跳过")
                continue

            # 对路径字符串进行tokenize
            tokenized_paths = self.tokenizer(
                entity_search_paths, padding=False, add_special_tokens=False
            ).input_ids

            # 为每个路径添加结束token
            tokenized_path_list = [
                ids + [self.tokenizer.eos_token_id] for ids in tokenized_paths
            ]

            # 构建MarisaTrie前缀树
            trie = MarisaTrie(tokenized_path_list, max_token_id=len(self.tokenizer) + 1)
            all_tries.append(trie)
            all_entities.append(entity)
        return all_tries,all_entities


    def build_input_query(self, question_dict):
        """
        构建输入查询，可能会追加专门的docs筛选和start_node的筛选

        Args:
            question_dict: 问题数据字典

        Returns:
            构建好的输入查询字符串
        """
        question = question_dict["question"]
        start_node = question_dict.get("Reretrieval_entity", [])
        docs = question_dict.get("docs", [])

        # TODO 追加筛选

        # 使用默认提示词模板
        input_text = self.format_input_with_template(question, start_node, docs=docs)

        return input_text

    # def find_similar_nodes_for_entities(self,):

    def collect_all_entities_from_questions(self, questions_list):
        """
        从问题列表中收集所有实体

        Args:
            questions_list: 问题列表，每个元素包含q_entity字段

        Returns:
            所有实体的集合
        """
        all_entities = set()
        for question in questions_list:
            if "q_entity" in question:
                entities = question["q_entity"]
                if isinstance(entities, list):
                    all_entities.update(entities)
                else:
                    all_entities.add(entities)
        return list(all_entities)

    def build_comprehensive_graph_index(self, questions_list, similarity_threshold=0.8):
        """
        构建综合图索引，基于所有问题的实体

        Args:
            questions_list: 问题列表
            similarity_threshold: 相似度阈值

        Returns:
            包含所有有效路径的MarisaTrie对象
        """
        all_entities = self.collect_all_entities_from_questions(questions_list)
        if not all_entities or not questions_list:
            return None

        question_dict = questions_list[0]
        g = utils.build_graph(question_dict["graph"], self.undirected)

        all_paths = []
        for entity in all_entities:
            if self.add_rule:
                rules = question_dict.get('predicted_paths', [])
                if rules:
                    entity_paths = self.apply_rules(g, rules, [entity])
                else:
                    entity_paths = utils.dfs(g, [entity], self.index_path_length)
            else:
                entity_paths = utils.dfs(g, [entity], self.index_path_length)
            all_paths.extend(entity_paths)

        # 去重
        unique_paths = []
        seen_paths = set()
        for path in all_paths:
            path_str = utils.path_to_string(path, use_path_tags=self.use_path_tags)
            if path_str not in seen_paths:
                unique_paths.append(path)
                seen_paths.add(path_str)

        paths_list_str = [utils.path_to_string(p, use_path_tags=self.use_path_tags) for p in unique_paths]
        if len(paths_list_str) == 0:
            return None

        tokenized_paths = self.tokenizer(
            paths_list_str, padding=False, add_special_tokens=False
        ).input_ids

        tokenized_path_list = [
            ids + [self.tokenizer.eos_token_id] for ids in tokenized_paths
        ]

        return MarisaTrie(tokenized_path_list, max_token_id=len(self.tokenizer) + 1)

    def filter_paths_by_similarity(self, paths, questions_list, threshold):
        """
        基于与问题的相似度过滤路径

        Args:
            paths: 路径列表
            questions_list: 问题列表
            threshold: 相似度阈值

        Returns:
            过滤后的路径列表
        """
        # 这里可以实现具体的相似度计算逻辑
        # 例如：计算路径与问题的语义相似度

        # 简化实现：暂时返回所有路径
        # 您可以在这里添加具体的相似度计算逻辑
        return paths

    def get_path_statistics(self, paths):
        """
        获取路径统计信息

        Args:
            paths: 路径列表

        Returns:
            包含统计信息的字典
        """
        if not paths:
            return {}

        stats = {
            'total_paths': len(paths),
            'avg_path_length': 0,
            'max_path_length': 0,
            'min_path_length': float('inf'),
            'entities_covered': set(),
            'relations_covered': set()
        }

        total_length = 0
        for path in paths:
            path_length = len(path)
            total_length += path_length
            stats['max_path_length'] = max(stats['max_path_length'], path_length)
            stats['min_path_length'] = min(stats['min_path_length'], path_length)

            for h, r, t in path:
                stats['entities_covered'].add(h)
                stats['entities_covered'].add(t)
                stats['relations_covered'].add(r)

        if paths:
            stats['avg_path_length'] = total_length / len(paths)
            stats['entities_covered'] = len(stats['entities_covered'])
            stats['relations_covered'] = len(stats['relations_covered'])

        return stats


class PathGenerationPromptBuilder(GraphConstrainedPromptBuilder):
    """
    Path generation prompt builder

    Specialized prompt builder for generating reasoning paths
    """
    ZERO_SHOT_PROMPT = """Given a question, please generate some inference paths starting from the topic entity in the candidate document to answer this question.

# Question: 
{question}
# Topic entities: 
{entities}
# Candidate Document:
{docs}
Reasoning path:
"""
    ZERO_SHOT_PROMPT_LARGE = """The reasoning path is a triplet sequence in KG, which connects the subject entity in the question with the answer entity. Given a question, please generate some inference paths starting from the topic entity in the candidate document to answer this question.

    # Question: 
    {question}
    # Topic entities: 
    {entities}
    # Candidate Document:
    {docs}
    Reasoning path:
    """
    # TODO Add few shot prompt docs
    FEW_SHOT_PROMPT = """Reasoning path is a sequence of triples in the KG that connects the topic entities in the question to answer entities. Given a question, please generate some reasoning paths in the KG starting from the topic entities to answer the question.

# Question:
what is the name of justin bieber brother
# Topic entities: 
Justin Bieber
# Reasoning path:
Justin Bieber -> people.person.parents -> Jeremy Bieber -> people.person.children -> Jaxon Bieber

# Question:
where to fly into bali?
# Topic entities: 
Bali
# Reasoning path:
Bali -> location.location.contains -> Ngurah Rai International Airport

# Question:
what country is the grand bahama island in?
# Topic entities: 
Grand Bahama
# Reasoning path:
Grand Bahama -> location.location.containedby -> Bahamas

# Question:
who is the prime minister of ethiopia?
# Topic entities: 
Ethiopia
# Reasoning path:
Ethiopia -> government.governmental_jurisdiction.governing_officials -> m.0l0j4x3 -> government.government_position_held.office_holder -> Hailemariam Desalegn

# Question: 
{question}
# Topic entities: 
{entities}
# Reasoning path:
"""


class JointReasoningPromptBuilder(GraphConstrainedPromptBuilder):
    """
    Joint reasoning prompt builder

    Prompt builder that generates both reasoning paths and answers
    """
    PATH_START_TOKEN = "<PATH>"  # Path start marker
    PATH_END_TOKEN = "</PATH>"  # Path end marker

    ZERO_SHOT_PROMPT = """Reasoning path is a sequence of triples in the KG that connects the topic entities in the question to answer entities. It should start with <PATH> and end with </PATH>. When given a question, please generate some reasoning paths in the KG starting from the topic entities that you believe can aid in answering it. Then, use these reasoning paths to derive the answer to the question.

# Question: 
{question}
# Topic entities: 
{entities}
# Candidate Document:
{docs}
"""
    ZERO_SHOT_NO_MORE_THAN_10_PROMPT = """Reasoning path is a sequence of triples in the KG that connects the topic entities in the question to answer entities. It should start with <PATH> and end with </PATH>. When given a question, please generate some reasoning paths in the KG starting from the topic entities that you believe can aid in answering it. Then, use these reasoning paths to derive the answer to the question. Do not generate more than 10 reasoning paths.

# Question: 
{question}
# Topic entities: 
{entities}
"""
    MULTIPATH_GEN_PROMPT = """Reasoning path is a sequence of triples in the KG that connects the topic entities in the question to answer entities. Given the question, please generate some reasoning paths in the KG starting from the topic entities that you believe can aid in answering it.

# Question: 
{question}
# Topic entities: 
{entities}
# Reasoning paths:
"""

    def get_graph_index(self, question_dict):
        """
        重写父类方法，为路径添加特殊标记

        Args:
            question_dict: 问题数据字典

        Returns:
            包含特殊标记的MarisaTrie前缀树
        """
        if "paths" in question_dict:
            paths_list = question_dict["paths"]
        else:
            g = utils.build_graph(question_dict["graph"], self.undirected)
            paths_list = utils.dfs(g, question_dict["q_entity"], self.index_path_length)

        # 为路径添加开始和结束标记
        paths_list_str = [f"{self.PATH_START_TOKEN}{utils.path_to_string(path)}{self.PATH_END_TOKEN}" for path in
                          paths_list]
        if len(paths_list_str) == 0:
            return None

        # tokenize并构建前缀树
        tokenized_paths = self.tokenizer(
            paths_list_str, padding=False, add_special_tokens=False
        ).input_ids

        return MarisaTrie(tokenized_paths, max_token_id=len(self.tokenizer) + 1)


class PathGenerationWithAnswerPromptBuilder(JointReasoningPromptBuilder):
    """
    Path generation with answer prompt builder

    Inherits from JointReasoningPromptBuilder, specialized for generating reasoning paths and answers
    """
    ZERO_SHOT_PROMPT = """Reasoning path is a sequence of triples in the KG that connects the topic entities in the question to answer entities. Given a question, please generate some reasoning paths in the KG starting from the topic entities to answer the question.

# Question: 
{question}
# Topic entities: 
{entities}
# Candidate Document:
{docs}
"""
    MCQ_ZERO_SHOT_PROMPT = """Reasoning path is a sequence of triples in the KG that connects the topic entities in the question to answer entities. Given a question, please generate some reasoning paths in the KG starting from the topic entities to answer the question.

# Question: 
{question}
# Topic entities: 
{entities}
# Answer Choices:
{choices}
"""

    def __init__(self, tokenizer, prompt="zero-shot", undirected=False, index_path_length=2, add_rule=False,
                 Reretrieval_methods=None, use_path_tags=True) -> None:
        """
        初始化带答案的路径生成提示词构建器

        Args:
            tokenizer: 分词器
            prompt: 提示词模式
            undirected: 是否使用无向图
            index_path_length: 图索引路径最大长度
            add_rule: 是否添加规则推理
            Reretrieval_methods: Reretrieval方法列表，用于控制各种功能开关
            use_path_tags: 是否使用<PATH></PATH>标签
        """
        super().__init__(tokenizer, prompt, undirected, index_path_length, add_rule, Reretrieval_methods, use_path_tags)
        self.Reretrieval_methods = Reretrieval_methods if Reretrieval_methods is not None else []


class RetrievalPromptBuilder(GraphConstrainedPromptBuilder):
    """
    Retrieval prompt builder

    Prompt builder for entity, relation and triple retrieval
    """
    entity_template = '''Question: {question}
Please generate entities that are relevant to the question.'''
    relation_template = '''Question: {question}
Please generate relations that are relevant to the question.'''
    triple_template = '''Question: {question}
Please generate triples that are relevant to the question.'''

    def __init__(self, tokenizer, prompt="zero-shot", undirected=False, index_path_length=2, add_rule=False,
                 Reretrieval_methods=None) -> None:
        """
        初始化检索提示词构建器

        Args:
            tokenizer: 分词器
            prompt: 提示词模式
            undirected: 是否使用无向图
            index_path_length: 图索引路径最大长度
            add_rule: 是否添加规则推理
            Reretrieval_methods: Reretrieval方法列表，用于控制各种功能开关
        """
        self.tokenizer = tokenizer
        self.prompt = prompt
        self.undirected = undirected
        self.index_path_length = index_path_length
        self.add_rule = add_rule
        self.Reretrieval_methods = Reretrieval_methods if Reretrieval_methods is not None else []

    def apply_rules(self, graph, rules, source_entities):
        """
        应用推理规则

        Args:
            graph: 知识图谱
            rules: 推理规则列表
            source_entities: 源实体列表

        Returns:
            应用规则后得到的路径列表
        """
        results = []
        for entity in source_entities:
            for rule in rules:
                res = utils.bfs_with_rule(graph, entity, rule)
                results.extend(res)
        return results

    def get_graph_index(self, question_dict):
        """
        构建多个前缀树：实体、关系、三元组

        Args:
            question_dict: 问题数据字典

        Returns:
            (trie_list, entity_list, relation_list, triple_list, paths_list)
        """
        cache_paths_list = None
        if "paths" in question_dict:
            cache_paths_list = question_dict["paths"]

        g = utils.build_graph(question_dict["graph"], self.undirected)

        if self.add_rule:
            rules = question_dict['predicted_paths']
            if len(rules) > 0:
                paths_list = self.apply_rules(g, rules, question_dict["q_entity"])
            else:
                if cache_paths_list is not None:
                    paths_list = cache_paths_list
                else:
                    paths_list = utils.dfs(g, question_dict["q_entity"], self.index_path_length)
        else:
            if cache_paths_list is not None:
                paths_list = cache_paths_list
            else:
                paths_list = utils.dfs(g, question_dict["q_entity"], self.index_path_length)

        paths_list_str = [utils.path_to_string(p) for p in paths_list]
        if len(paths_list_str) == 0:
            return None, None, None, None, None

        # 提取所有实体、关系和三元组
        relation_list = set()
        entity_list = set()
        triple_list = set()
        for path in paths_list:
            for h, rel, t in path:
                relation_list.add(rel)
                entity_list.add(h)
                entity_list.add(t)
                triple_list.add((h, rel, t))

        # 构建实体前缀树
        tokenized_entity_list = self.tokenizer(list(entity_list), padding=False, add_special_tokens=False).input_ids
        tokenized_entity_list = [
            ids + [self.tokenizer.eos_token_id] for ids in tokenized_entity_list
        ]
        entity_trie = MarisaTrie(tokenized_entity_list)

        # 构建关系前缀树
        tokenized_relation_list = self.tokenizer(list(relation_list), padding=False, add_special_tokens=False).input_ids
        tokenized_relation_list = [
            ids + [self.tokenizer.eos_token_id] for ids in tokenized_relation_list
        ]
        relation_trie = MarisaTrie(tokenized_relation_list)

        # 构建三元组前缀树
        triple_list_str = [f"[{h}, {rel}, {t}]" for h, rel, t in triple_list]
        tokenized_triple_list = self.tokenizer(triple_list_str, padding=False, add_special_tokens=False).input_ids
        tokenized_triple_list = [
            ids + [self.tokenizer.eos_token_id] for ids in tokenized_triple_list
        ]
        triple_trie = MarisaTrie(tokenized_triple_list)

        return [entity_trie, relation_trie, triple_trie], entity_list, relation_list, triple_list, paths_list

    def process_input(self, question_dict, return_trie=True):
        """
        处理输入数据，构建检索提示词

        Args:
            question_dict: 问题数据字典
            return_trie: 是否返回前缀树

        Returns:
            (query_list, ground_paths, trie, entity_list, relation_list, triple_list, paths_list)
        """
        question = question_dict["question"]
        start_node = question_dict["q_entity"]
        answer_node = question_dict["a_entity"]

        trie = None
        if return_trie:
            trie, entity_list, relation_list, triple_list, paths_list = self.get_graph_index(question_dict)

        g = utils.build_graph(question_dict["graph"], self.undirected)
        truth_paths = utils.get_truth_paths(start_node, answer_node, g)
        ground_paths = [utils.path_to_string(path) for path in truth_paths]

        if not question.endswith("?"):
            question += "?"

        # 构建三种检索查询
        entity_query = self.entity_template.format(question=question)
        relation_query = self.relation_template.format(question=question)
        triple_query = self.triple_template.format(question=question)

        return [entity_query, relation_query,
                triple_query], ground_paths, trie, entity_list, relation_list, triple_list, paths_list


class PromptBuilder(object):
    """
    General prompt builder

    Used for building various types of QA prompts, supports multiple reasoning modes
    """
    # Instruction template definitions
    ROG_SAQ_INSTRUCTION = """Please answer the following questions. Please keep the answer as simple as possible and return all the possible answer as a list."""
    MCQ_INSTRUCTION = """Please answer the following questions. Please select the answers from the given choices and return the answer only."""
    SAQ_INSTRUCTION = """Please answer the given question. Please keep the answer as simple as possible and only return answers. Please return each answer at a new line."""
    MCQ_RULE_INSTRUCTION = """Based on the reasoning paths, please answer the given question. Please select the answers from the given choices and return the answers only."""
    ROG_SAQ_RULE_INSTRUCTION = """Based on the reasoning paths, please answer the given question. Please keep the answer as simple as possible and return all the possible answers as a list."""
    ROG_SAQ_GRAPH_INSTRUCTION = """Based on the knowledge graph, please answer the given question. Please keep the answer as simple as possible and return all the possible answers as a list."""
    SAQ_RULE_INSTRUCTION = """Based on the reasoning paths, please answer the given question. Please keep the answer as simple as possible and only return answers."""
    SAQ_GRAPH_INSTRUCTION = """Based on the knowledge graph, please answer the given question. Please keep the answer as simple as possible."""
    MCQ_EXPLAIN_INSTRUCTION = """Based on the reasoning paths, please select the answers from the given choices and explain why."""
    SAQ_EXPLAIN_INSTRUCTION = """Based on the reasoning paths, please answer the given question and explain why."""

    # Prompt components
    COT = """ Let's think it step by step."""  # Chain of thought prompt
    EXPLAIN = """ Please explain your answer."""  # Explanation prompt
    QUESTION = """Question:\n{question}"""  # Question template
    GRAPH_CONTEXT = """Reasoning Paths:\n{context}\n\n"""  # Graph context template
    SIMPLE_GRAPH_CONTEXT = """Subgraph:\n{context}\n\n"""  # Simple graph context template
    CHOICES = """\nChoices:\n{choices}"""  # Choices template
    EACH_LINE = """ Please return each answer in a new line."""  # One answer per line
    GCR_PROMPT = "\nAnswer: "  # GCR answer prompt

    def __init__(
            self,
            add_rule=False,
            add_path=False,
            use_true=False,
            cot=False,
            explain=False,
            use_random=False,
            each_line=False,
            simple_graph=False,
            edge_graph=False,
            maximun_token=4096,
            use_rog_prompt=False,
            use_gcr=False,
            tokenize: Callable = lambda x: len(x),
            Reretrieval_methods=None,
    ):
        """
        初始化提示词构建器

        Args:
            add_rule: 是否添加规则推理
            add_path: 是否添加路径推理
            use_true: 是否使用真实路径
            cot: 是否使用思维链
            explain: 是否要求解释
            use_random: 是否使用随机路径
            each_line: 是否每行一个答案
            simple_graph: 是否使用简单图表示
            edge_graph: 是否使用边图表示
            maximun_token: 最大token数
            use_rog_prompt: 是否使用ROG提示词
            use_gcr: 是否使用GCR提示词
            tokenize: tokenize函数
            Reretrieval_methods: Reretrieval方法列表，用于控制各种功能开关
        """
        self.add_path = add_path
        self.add_rule = add_rule
        self.use_true = use_true
        self.use_random = use_random
        self.cot = cot
        self.explain = explain
        self.simple_graph = simple_graph
        self.edge_graph = edge_graph
        self.maximun_token = maximun_token
        self.tokenize = tokenize
        self.each_line = each_line
        self.use_rog_prompt = use_rog_prompt
        self.use_gcr = use_gcr
        self.Reretrieval_methods = Reretrieval_methods if Reretrieval_methods is not None else []

        # 如果使用ROG提示词，更新指令
        if use_rog_prompt:
            self.SAQ_INSTRUCTION = self.ROG_SAQ_INSTRUCTION
            self.SAQ_RULE_INSTRUCTION = self.ROG_SAQ_RULE_INSTRUCTION
            self.SAQ_GRAPH_INSTRUCTION = self.ROG_SAQ_GRAPH_INSTRUCTION
            global PROMPT_TEMPLATE
            PROMPT_TEMPLATE = ROG_ROMPT_TEMPLATE

    def apply_rules(self, graph, rules, source_entities):
        """
        应用推理规则

        Args:
            graph: 知识图谱
            rules: 推理规则列表
            source_entities: 源实体列表

        Returns:
            应用规则后得到的路径列表
        """
        results = []
        for entity in source_entities:
            for rule in rules:
                res = utils.bfs_with_rule(graph, entity, rule)
                results.extend(res)
        return results

    def direct_answer(self, question_dict):
        """
        直接基于规则推理生成答案

        Args:
            question_dict: 问题数据字典

        Returns:
            预测的答案列表
        """
        graph = utils.build_graph(question_dict["graph"])
        entities = question_dict["q_entity"]
        rules = question_dict["predicted_paths"]
        prediction = []
        if len(rules) > 0:
            reasoning_paths = self.apply_rules(graph, rules, entities)
            for p in reasoning_paths:
                if len(p) > 0:
                    prediction.append(p[-1][-1])  # 取路径的最后一个实体作为答案
        return prediction

    def process_input(self, question_dict):
        """
        处理输入数据，构建完整的提示词

        Args:
            question_dict: 问题数据字典

        Returns:
            完整的提示词字符串
        """
        question = question_dict["question"]

        # 确保问题以问号结尾
        if not question.endswith("?"):
            question += "?"

        # 处理路径信息
        if self.add_path:
            if self.use_true:
                lists_of_paths = question_dict["ground_paths"]  # 使用真实路径
            else:
                lists_of_paths = question_dict['predicted_paths']  # 使用预测路径
        else:
            if self.add_rule:
                # 基于规则推理
                graph = utils.build_graph(question_dict["graph"])
                entities = question_dict["q_entity"]
                if self.use_true:
                    rules = question_dict["ground_paths"]
                elif self.use_random:
                    _, rules = utils.get_random_paths(entities, graph)
                else:
                    rules = question_dict["predicted_paths"]
                if len(rules) > 0:
                    reasoning_paths = self.apply_rules(graph, rules, entities)
                    lists_of_paths = [utils.path_to_string(p) for p in reasoning_paths]
                else:
                    lists_of_paths = []

        # 处理简单图表示
        if self.simple_graph:
            graph = utils.build_graph(question_dict["graph"])
            rules = question_dict["predicted_paths"]
            entities = question_dict["q_entity"]
            subgraph = set()
            if len(rules) > 0:
                reasoning_paths = self.apply_rules(graph, rules, entities)
                for p in reasoning_paths:
                    for triple in p:
                        subgraph.add(triple)
            subgraph = list(subgraph)
            list_of_graph = []
            for head, relation, tail in subgraph:
                list_of_graph.append(f"[ {head} | {relation} | {tail} ]")

        # 处理边图表示
        if self.edge_graph:
            graph = utils.build_graph(question_dict["graph"])
            rules = question_dict["predicted_paths"]
            entities = question_dict["q_entity"]
            subgraph = set()
            if len(rules) > 0:
                reasoning_paths = self.apply_rules(graph, rules, entities)
                for p in reasoning_paths:
                    for triple in p:
                        subgraph.add(triple)
            subgraph = list(subgraph)

        # 构建基础输入
        input_text = self.QUESTION.format(question=question)

        # 处理多选题
        if len(question_dict['choices']) > 0:
            choices = '\n'.join(question_dict['choices'])
            input_text += self.CHOICES.format(choices=choices)
            if self.add_rule or self.add_path:
                if self.explain:
                    instruction = self.MCQ_EXPLAIN_INSTRUCTION
                else:
                    instruction = self.MCQ_RULE_INSTRUCTION
            else:
                instruction = self.MCQ_INSTRUCTION
        # 处理简答题
        else:
            if self.add_rule or self.add_path:
                if self.explain:
                    instruction = self.SAQ_EXPLAIN_INSTRUCTION
                else:
                    instruction = self.SAQ_RULE_INSTRUCTION
            elif self.simple_graph:
                instruction = self.SAQ_GRAPH_INSTRUCTION
            else:
                instruction = self.SAQ_INSTRUCTION

        # 添加思维链提示
        if self.cot:
            instruction += self.COT

        # 添加每行一个答案提示
        if self.each_line:
            instruction += self.EACH_LINE

        # 添加GCR答案提示
        if self.use_gcr:
            instruction += self.GCR_PROMPT

        # 添加推理路径上下文
        if self.add_rule or self.add_path:
            other_prompt = PROMPT_TEMPLATE.format(
                instruction=instruction,
                input=self.GRAPH_CONTEXT.format(context="") + input_text,
            )
            context = self.check_prompt_length(
                other_prompt, lists_of_paths, self.maximun_token
            )

            input_text = self.GRAPH_CONTEXT.format(context=context) + input_text

        # 添加简单图上下文
        if self.simple_graph:
            other_prompt = PROMPT_TEMPLATE.format(
                instruction=instruction,
                input=self.SIMPLE_GRAPH_CONTEXT.format(context="") + input_text,
            )
            context = self.check_prompt_length(
                other_prompt, list_of_graph, self.maximun_token
            )

            input_text = self.SIMPLE_GRAPH_CONTEXT.format(context=context) + input_text

        # 添加边图上下文
        if self.edge_graph:
            node2id = {}
            list_of_graph = []
            for h, r, t in subgraph:
                if h not in node2id:
                    node2id[h] = len(node2id)
                if t not in node2id:
                    node2id[t] = len(node2id)
                list_of_graph.append((node2id[h], r, node2id[t]))
            node_list = "\n".join([f"{v}: {k}" for k, v in node2id.items()])
            other_prompt = PROMPT_TEMPLATE.format(
                instruction=instruction,
                input=self.SIMPLE_GRAPH_CONTEXT.format(context=node_list) + input_text,
            )
            context = self.check_prompt_length(
                other_prompt, list_of_graph, self.maximun_token
            )

            input_text = (
                    self.SIMPLE_GRAPH_CONTEXT.format(
                        context="node_id,node_attr\n"
                                + node_list
                                + "src,edge_attr,dst\n"
                                + context
                    )
                    + input_text
            )

        # 最终格式化
        input_text = PROMPT_TEMPLATE.format(instruction=instruction, input=input_text)

        return input_text

    def check_prompt_length(self, prompt, list_of_paths, maximun_token):
        """
        检查提示词长度，如果过长则截断路径列表

        Args:
            prompt: 基础提示词
            list_of_paths: 路径列表
            maximun_token: 最大token数

        Returns:
            截断后的路径字符串
        """
        all_paths = "\n".join(list_of_paths)
        all_tokens = prompt + all_paths
        if self.tokenize(all_tokens) < maximun_token:
            return all_paths
        else:
            # 随机打乱路径顺序
            random.shuffle(list_of_paths)
            new_list_of_paths = []
            # 逐个添加路径，直到达到token限制
            for p in list_of_paths:
                tmp_all_paths = "\n".join(new_list_of_paths + [p])
                tmp_all_tokens = prompt + tmp_all_paths
                if self.tokenize(tmp_all_tokens) > maximun_token:
                    return "\n".join(new_list_of_paths)
                new_list_of_paths.append(p)
