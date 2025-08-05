import networkx as nx
from collections import deque

from .utils import path_to_string
from ...utils.misc_utils import compute_mdhash_id
import logging

logger = logging.getLogger(__name__)

def build_graph(graph: list, undirected = False) -> nx.DiGraph | nx.Graph:
    if undirected:
        G = nx.Graph()
    else:
        G = nx.DiGraph()
    for triplet in graph:
        h, r, t = triplet
        G.add_edge(h.strip(), t.strip(), relation=r.strip())
    return G


def dfs(graph, start_node_list, max_length):
    """
    Find all paths within max_length starting from start_node_list in graph using DFS.

    Args:
        graph (nx.DiGraph): Directed graph
        start_node (List[str]): A list of start nodes
        max_length (int): Maximum length of path

    Returns:
        List[List[tuple]]: Find paths
    """
    def dfs_visit(node, path):
        if len(path) > max_length:
            return
        try:
            for neighbor in graph.neighbors(node):
                rel = graph[node][neighbor]["relation"]
                new_path = path + [(node, rel, neighbor)]
                if len(new_path) <= max_length:
                    path_lists.add(tuple(new_path))
                dfs_visit(neighbor, new_path)
        except Exception as e:
            print(e)
            pass

    path_lists = set()
    for start_node in start_node_list:
        dfs_visit(start_node, [])

    return list(path_lists)

#TODO 搜索目前仅仅依据实体去寻找但是目前是从query中获取命名实体但是有时候命名实体中可能会是三元组中的关系，因此现有搜索方式有局限，应该实体和关系一起去获取相关路径，以及之后可能得追加过滤模块简单大模型过滤就行
def dfs_all_paths(graph, entity_list, relation_list=None, max_length=5, min_length=2, enable_relation_filter=True):
    """
    为每个实体找到图中所有相关的完整路径，避免循环和无效路径
    
    算法策略：
    1. 使用路径级别的访问控制，每个路径维护自己的已访问节点集合
    2. 实时循环检测，在添加新节点时立即检查是否会导致循环
    3. 精确的叶子节点判断，检查是否还有未访问的有效邻居
    4. 支持最小/最大路径长度控制
    5. 支持关系列表验证，只有包含指定关系的路径才被认为有效（可选）

    Args:
        graph (nx.DiGraph): 有向图
        entity_list (List[str]): 实体列表
        relation_list (List[str], optional): 关系列表，用于验证路径有效性
        max_length (int, optional): 最大路径长度，如果为None则不限制长度
        min_length (int): 最小路径长度，默认为1
        enable_relation_filter (bool): 是否启用关系过滤，默认为True

    Returns:
        List[List[tuple]]: 所有找到的有效完整路径
    """

    valid_paths_count = 0
    filtered_paths_count = 0
    
    def is_path_valid_by_relations(path, relation_list):
        """
        检查路径是否包含指定关系列表中的至少一个关系
        
        Args:
            path: 路径，包含三元组列表
            relation_list: 指定的关系列表
            
        Returns:
            bool: 路径是否有效
        """
        if not relation_list:
            return True  # 如果没有指定关系列表，认为所有路径都有效
        
        path_relations = {edge[1] for edge in path}  # 获取路径中的所有关系
        return bool(path_relations.intersection(set(relation_list)))  # 检查是否有交集

    def dfs_visit_all(node, path, path_visited_nodes):
        """
        深度优先搜索访问所有节点
        
        Args:
            node: 当前节点
            path: 当前路径
            path_visited_nodes: 当前路径中已访问的节点集合
        """
        nonlocal valid_paths_count, filtered_paths_count
        
        # 检查路径长度限制
        if max_length is not None and len(path) >= max_length:
            # 如果达到最大长度，直接添加当前路径（如果有效）
            if len(path) >= min_length:
                if enable_relation_filter and is_path_valid_by_relations(path, relation_list):
                    path_lists.add(tuple(path))
                    valid_paths_count += 1
                elif enable_relation_filter:
                    filtered_paths_count += 1
                    logger.debug(f"路径被关系验证过滤: {path} - 不包含指定关系 {relation_list}")
                elif not enable_relation_filter:
                    # 如果未启用关系过滤，直接添加路径
                    path_lists.add(tuple(path))
                    valid_paths_count += 1
            return

        # 检查循环：当前节点是否在当前路径中
        if node in path_visited_nodes:
            return

        # 获取当前节点的所有邻居
        try:
            neighbors = list(graph.neighbors(node))
            
            # 过滤掉已经在当前路径中的邻居（避免循环）
            valid_neighbors = [n for n in neighbors if n not in path_visited_nodes]
            
            # 如果没有有效邻居，说明到达叶子节点
            if not valid_neighbors:
                # 如果是叶子节点，且路径长度满足要求，检查路径有效性并添加
                if len(path) >= min_length:
                    if enable_relation_filter and is_path_valid_by_relations(path, relation_list):
                        path_lists.add(tuple(path))
                        valid_paths_count += 1
                    elif enable_relation_filter:
                        filtered_paths_count += 1
                        logger.debug(f"路径被关系验证过滤: {path} - 不包含指定关系 {relation_list}")
                    elif not enable_relation_filter:
                        # 如果未启用关系过滤，直接添加路径
                        path_lists.add(tuple(path))
                        valid_paths_count += 1
                return
            
            # 更新当前路径的已访问节点集合
            new_path_visited = path_visited_nodes | {node}
            
            # 遍历所有有效邻居
            for neighbor in valid_neighbors:
                rel = graph[node][neighbor].get("relation", "")
                new_path = path + [(node, rel, neighbor)]
                
                # 递归访问邻居节点
                dfs_visit_all(neighbor, new_path, new_path_visited)
                
        except Exception as e:
            logger.error(f"Error in dfs_visit_all for node {node}: {e}")

    path_lists = set()

    for entity in entity_list:
        if entity in graph:
            # 从每个实体开始搜索，每个路径维护自己的访问集合
            dfs_visit_all(entity, [], set())
        else:
            logger.warning(f"Entity '{entity}' not found in graph")

    # 去重和过滤
    unique_paths = []
    seen_paths = set()
    
    for path in path_lists:
        # 转换为字符串进行去重
        path_str = path_to_string(path)
        
        # 检查路径是否有效且未重复
        if is_valid_path(path, entity_list) and path_str not in seen_paths:
            unique_paths.append(list(path))
            seen_paths.add(path_str)
    
    logger.info(f"路径搜索完成: 找到 {len(unique_paths)} 条有效路径，过滤了 {filtered_paths_count} 条无效路径")
    if enable_relation_filter and relation_list:
        logger.info(f"关系过滤已启用，使用的关系过滤列表: {relation_list}")
    elif not enable_relation_filter:
        logger.info(f"关系过滤已禁用，所有路径都被保留")
    else:
        logger.info(f"关系过滤已启用，但未提供关系列表")
    
    return unique_paths

def dfs_dynamic_search(graph, entity_list, query, embedding_model, fact_embedding_store, 
                      relation_list=None, max_length=10, min_length=2,
                      final_path_score_threshold=0.2, beam_search_top_k=50,
                      decay_factor=0.9, mid_path_length=5, activation_factor=1.1,
                      pruning_score_threshold=0.45, triple_embeddings_cache=None,
                      enable_top_control=True, top_type="fixed", top_value=50):
    """
    动态搜索有效路径，使用优化的激活和衰减策略
    
    主要改进：
    1. 使用预计算的三元组嵌入向量缓存，避免重复计算
    2. 改进的衰减策略：对超过mid_path_length的三元组进行个别衰减
    3. 激活机制作用于整个路径的所有跳数
    4. 新增剪枝机制：路径长度超过mid_path_length时进行早期剪枝
    5. 灵活的Top控制：支持固定数量或比例控制最终返回的路径数量
    
    Args:
        graph (nx.DiGraph): 有向图
        entity_list (List[str]): 实体列表
        query (str): 查询文本
        embedding_model: 嵌入模型
        fact_embedding_store: 事实嵌入存储
        relation_list (List[str], optional): 关系列表
        max_length (int): 最大路径长度，默认10
        min_length (int): 最小路径长度，默认2
        final_path_score_threshold (float): 最终路径分数阈值，默认0.2
        beam_search_top_k (int): beam search Top-K，默认50
        decay_factor (float): 衰减系数，默认0.9
        mid_path_length (int): 开始衰减的路径长度，默认5
        activation_factor (float): 激活系数，默认1.1
        pruning_score_threshold (float): 剪枝分数阈值，默认0.45
        triple_embeddings_cache (Dict[Tuple, Any]): 预计算的三元组嵌入缓存
        enable_top_control (bool): 是否启用Top控制，默认True
        top_type (str): Top控制类型，'fixed'为固定数量，'ratio'为比例，默认'fixed'
        top_value (Union[int, float]): Top控制值，整数表示固定数量，浮点数表示比例，默认50
        
    Returns:
        List[List[tuple]]: 所有找到的有效路径
    """
    import numpy as np
    
    # 检查必要的参数
    if embedding_model is None:
        logger.error("embedding_model 不能为 None")
        return []
    
    if fact_embedding_store is None:
        logger.error("fact_embedding_store 不能为 None")
        return []
    
    logger.info(f"开始优化动态搜索路径，参数: mid_path_length={mid_path_length}, "
               f"activation_factor={activation_factor}, decay_factor={decay_factor}, "
               f"beam_topk={beam_search_top_k}, final_threshold={final_path_score_threshold}, "
               f"pruning_threshold={pruning_score_threshold}")
    
    # 获取查询的嵌入向量
    try:
        query_embedding = embedding_model.batch_encode([query], norm=True)[0]
    except Exception as e:
        logger.error(f"Error encoding query: {e}")
        return []
    
    # 使用预计算的三元组嵌入缓存
    if triple_embeddings_cache is not None:
        logger.info(f"使用预计算的三元组嵌入缓存，共{len(triple_embeddings_cache)}个三元组")
        triple_embeddings_cache_dict = triple_embeddings_cache
        triple_similarity_cache = {}
        
        # 计算所有缓存三元组与查询的相似度
        for triple, embedding in triple_embeddings_cache_dict.items():
            similarity = np.dot(query_embedding, embedding)
            triple_similarity_cache[triple] = float(similarity)
        
        logger.info(f"使用预计算缓存完成 {len(triple_similarity_cache)} 个三元组相似度计算")
    else:
        # 如果没有提供缓存，则按原有方式计算（保持向后兼容）
        logger.info("未提供三元组嵌入缓存，将按需计算嵌入")
        # 预计算所有可能的三元组的嵌入向量
        logger.info("预计算所有三元组的嵌入向量...")
        triple_embeddings_cache_dict = {}
        triple_similarity_cache = {}
        
        # 收集所有可能的三元组
        all_triples = set()
        for node in graph.nodes():
            try:
                for neighbor in graph.neighbors(node):
                    relation = graph[node][neighbor].get("relation", "")
                    triple = (node, relation, neighbor)
                    all_triples.add(triple)
            except Exception as e:
                logger.debug(f"Error getting neighbors for {node}: {e}")
        
        # 批量计算三元组嵌入和相似度
        logger.info(f"开始批量计算 {len(all_triples)} 个三元组的嵌入向量...")
        triple_strs = [str(triple) for triple in all_triples]
        
        # 尝试从存储中获取嵌入，对于缺失的进行批量计算
        missing_triples = []
        missing_triple_strs = []
        
        for triple, triple_str in zip(all_triples, triple_strs):
            triple_hash = compute_mdhash_id(content=triple_str, prefix="fact-")
            try:
                fact_row = fact_embedding_store.get_row(triple_hash)
                if fact_row is not None:
                    # 从存储中获取嵌入
                    triple_embedding = fact_embedding_store.get_embeddings([triple_hash])[0]
                    triple_embeddings_cache_dict[triple] = triple_embedding
                    # 计算相似度
                    similarity = np.dot(query_embedding, triple_embedding)
                    triple_similarity_cache[triple] = float(similarity)
                else:
                    missing_triples.append(triple)
                    missing_triple_strs.append(triple_str)
            except Exception as e:
                missing_triples.append(triple)
                missing_triple_strs.append(triple_str)
        
        # 批量计算缺失的嵌入
        if missing_triple_strs:
            logger.info(f"批量计算 {len(missing_triple_strs)} 个缺失的三元组嵌入...")
            try:
                missing_embeddings = embedding_model.batch_encode(missing_triple_strs, norm=True)
                for i, (triple, triple_str) in enumerate(zip(missing_triples, missing_triple_strs)):
                    embedding = missing_embeddings[i]
                    triple_embeddings_cache_dict[triple] = embedding
                    # 计算相似度
                    similarity = np.dot(query_embedding, embedding)
                    triple_similarity_cache[triple] = float(similarity)
                    
                    # 存储到fact_embedding_store
                    try:
                        fact_embedding_store.insert_strings([triple_str])
                    except Exception as e:
                        logger.debug(f"Error storing triple embedding: {e}")
            except Exception as e:
                logger.error(f"Error in batch encoding: {e}")
                return []
        
        logger.info(f"三元组嵌入预计算完成，共缓存 {len(triple_embeddings_cache_dict)} 个嵌入向量")
    
    def is_triple_activated(triple, similarity_score, relation_list):
        """
        判断三元组是否被激活
        激活条件：
        1. 相似度>0.6 且关系在关系列表中，或
        2. 相似度>0.9
        """
        relation = triple[1]
        
        # 条件1：相似度>0.6且关系在关系列表中
        if similarity_score > 0.6 and relation_list and relation in relation_list:
            return True
        
        # 条件2：相似度>0.9
        if similarity_score > 0.9:
            return True
        
        return False
    
    def calculate_path_score_optimized(path, query_embedding):
        """
        优化的路径分数计算，使用预计算的嵌入向量
        """
        if not path:
            return 0.0
        
        try:
            # 使用预计算的嵌入向量
            triple_embeddings = []
            activation_count = 0
            
            for i, triple in enumerate(path):
                # 获取预计算的相似度
                similarity = triple_similarity_cache.get(triple, 0.0)
                
                # 检查是否被激活（在所有跳数中都考虑激活）
                if is_triple_activated(triple, similarity, relation_list):
                    activation_count += 1
                
                # 获取预计算的嵌入向量
                triple_embedding = triple_embeddings_cache_dict.get(triple)
                if triple_embedding is not None:
                    # 对于超过mid_path_length的三元组进行个别衰减 TODO向量衰减不靠谱。不考虑
                    # if i >= mid_path_length:
                    #     decay_steps = i - mid_path_length + 1
                    #     decay_penalty = decay_factor ** decay_steps
                    #     # 对嵌入向量进行衰减
                    #     triple_embedding = triple_embedding * decay_penalty
                    
                    triple_embeddings.append(triple_embedding)
                else:
                    logger.debug(f"Triple embedding not found: {triple}")
                    # 如果没有预计算的嵌入，跳过这个三元组
                    continue
            
            if not triple_embeddings:
                return 0.0
            
            # 计算三元组嵌入的平均值
            avg_embedding = np.mean(triple_embeddings, axis=0)
            
            # 计算平均嵌入与查询的相似度
            base_score = np.dot(query_embedding, avg_embedding)
            
            # 应用激活系数
            activation_boost = activation_factor ** activation_count
            
            final_score = base_score * activation_boost
            
            logger.debug(f"路径分数计算: base={base_score:.4f}, activation_boost={activation_boost:.4f}, "
                        f"final={final_score:.4f}, activation_count={activation_count}, path_length={len(path)}")
            
            return float(final_score)
            
        except Exception as e:
            logger.debug(f"Error calculating path score: {e}")
            return 0.0
    
    def should_prune_path(path, current_node, neighbor):
        """
        判断是否应该剪枝某个路径扩展
        当路径长度超过mid_path_length时，检查新三元组的分数是否过低
        """
        if len(path) < mid_path_length:
            return False
        
        # 构建新的三元组
        try:
            relation = graph[current_node][neighbor].get("relation", "")
            new_triple = (current_node, relation, neighbor)
            
            # 获取三元组相似度
            similarity = triple_similarity_cache.get(new_triple, 0.0)
            
            # 计算衰减后的分数
            decay_steps = len(path) - mid_path_length + 1
            decayed_score = similarity * (decay_factor ** decay_steps)
            
            # 如果衰减后的分数过低，则剪枝
            if decayed_score <= pruning_score_threshold:
                logger.debug(f"剪枝路径: 三元组 {new_triple} 衰减后分数 {decayed_score:.4f} <= {pruning_score_threshold}")
                return True
            
            return False
            
        except Exception as e:
            logger.debug(f"Error in pruning check: {e}")
            return False
    
    # 深度优先搜索实现，搜索到叶子节点后再评估路径
    def dfs_search_complete_paths(start_entities):
        """
        深度优先搜索，只在找到完整路径时才进行评估
        """
        complete_paths = []
        
        def dfs_visit(current_node, current_path, visited_nodes):
            """
            递归访问节点，构建完整路径
            """
            # 检查路径长度限制
            if len(current_path) >= max_length:
                # 达到最大长度，如果满足最小长度要求，则添加到完整路径
                if len(current_path) >= min_length:
                    path_score = calculate_path_score_optimized(current_path, query_embedding)
                    if path_score >= final_path_score_threshold:
                        complete_paths.append((list(current_path), path_score))
                return
            
            # 获取所有有效邻居
            try:
                neighbors = list(graph.neighbors(current_node))
                valid_neighbors = [n for n in neighbors if n not in visited_nodes]
            except Exception as e:
                logger.debug(f"Error getting neighbors: {e}")
                valid_neighbors = []
            
            # 如果没有有效邻居，说明到达叶子节点
            if not valid_neighbors:
                if len(current_path) >= min_length:
                    path_score = calculate_path_score_optimized(current_path, query_embedding)
                    if path_score >= final_path_score_threshold:
                        complete_paths.append((list(current_path), path_score))
            else:
                # 扩展到所有有效邻居
                for neighbor in valid_neighbors:
                    # 检查是否应该剪枝
                    if should_prune_path(current_path, current_node, neighbor):
                        continue
                    
                    try:
                        relation = graph[current_node][neighbor].get("relation", "")
                        new_triple = (current_node, relation, neighbor)
                        new_path = current_path + [new_triple]
                        new_visited = visited_nodes | {neighbor}
                        
                        # 递归访问邻居
                        dfs_visit(neighbor, new_path, new_visited)
                        
                    except Exception as e:
                        logger.debug(f"Error expanding path: {e}")
                        continue
        
        # 从每个起始实体开始搜索
        for entity in start_entities:
            if entity in graph:
                dfs_visit(entity, [], {entity})
        
        return complete_paths
    
    # 执行搜索
    logger.info("开始深度优先搜索完整路径...")
    complete_paths = dfs_search_complete_paths(entity_list)
    
    # 去重、排序和过滤
    unique_paths = []
    seen_paths = set()
    
    # 按分数排序
    complete_paths.sort(key=lambda x: x[1], reverse=True)
    
    for path, score in complete_paths:
        # 过滤分数过低的路径
        if score < final_path_score_threshold:
            continue
            
        path_str = path_to_string(path)
        if path_str not in seen_paths:
            unique_paths.append(path)
            seen_paths.add(path_str)
    
    # 应用Top控制逻辑
    if enable_top_control and len(unique_paths) > 0:
        if top_type == "fixed":
            # 固定数量控制
            top_count = int(top_value)
            unique_paths = unique_paths[:top_count]
            logger.info(f"应用固定数量Top控制: 保留前 {top_count} 条路径")
        elif top_type == "ratio":
            # 比例控制
            ratio = float(top_value)
            if ratio > 1.0:
                logger.warning(f"比例值 {ratio} 大于1.0，将使用1.0")
                ratio = 1.0
            elif ratio < 0.0:
                logger.warning(f"比例值 {ratio} 小于0.0，将使用0.0")
                ratio = 0.0
            
            top_count = max(1, int(len(unique_paths) * ratio))  # 至少保留1条路径
            unique_paths = unique_paths[:top_count]
            logger.info(f"应用比例Top控制: 保留 {ratio:.2%} 的路径，共 {top_count} 条")
        else:
            logger.warning(f"未知的top_type: {top_type}，保留所有路径")
    else:
        if not enable_top_control:
            logger.info("Top控制已禁用，保留所有找到的路径")
        else:
            logger.info("未找到路径，跳过Top控制")
    
    logger.info(f"优化动态搜索完成: 找到 {len(unique_paths)} 条有效路径")
    if complete_paths:
        logger.info(f"最高分数路径分数: {complete_paths[0][1]:.4f}")
        if len(complete_paths) > 1:
            # 显示实际保留路径的最低分数
            actual_last_index = min(len(unique_paths) - 1, len(complete_paths) - 1)
            if actual_last_index > 0:
                logger.info(f"最低分数路径分数: {complete_paths[actual_last_index][1]:.4f}")
    
    return unique_paths

def dfs_dynamic_search_beam_backup(graph, entity_list, query, embedding_model, fact_embedding_store, 
                                  relation_list=None, max_length=10, min_length=2,
                                  final_path_score_threshold=0.2, beam_search_top_k=50,
                                  decay_factor=0.9, mid_path_length=5, activation_factor=1.1):
    """
    备用版本：使用原有beam search的动态搜索函数
    
    注意：此函数目前不启用，仅作为备用实现保留
    包含原有的beam search逻辑和旧版本的分数计算方式
    
    Args:
        graph (nx.DiGraph): 有向图
        entity_list (List[str]): 实体列表
        query (str): 查询文本
        embedding_model: 嵌入模型
        fact_embedding_store: 事实嵌入存储
        relation_list (List[str], optional): 关系列表
        max_length (int): 最大路径长度，默认10
        min_length (int): 最小路径长度，默认2
        final_path_score_threshold (float): 最终路径分数阈值，默认0.2
        beam_search_top_k (int): beam search Top-K，默认50
        decay_factor (float): 衰减系数，默认0.9
        mid_path_length (int): 开始衰减的路径长度，默认5
        activation_factor (float): 激活系数，默认1.1
        
    Returns:
        List[List[tuple]]: 所有找到的有效路径
    """
    import numpy as np
    
    # 检查必要的参数
    if embedding_model is None:
        logger.error("embedding_model 不能为 None")
        return []
    
    if fact_embedding_store is None:
        logger.error("fact_embedding_store 不能为 None")
        return []
    
    logger.info(f"开始备用beam search动态搜索路径，参数: mid_path_length={mid_path_length}, "
               f"activation_factor={activation_factor}, decay_factor={decay_factor}, "
               f"beam_topk={beam_search_top_k}, final_threshold={final_path_score_threshold}")
    
    # 获取查询的嵌入向量
    try:
        query_embedding = embedding_model.batch_encode([query], norm=True)[0]
    except Exception as e:
        logger.error(f"Error encoding query: {e}")
        return []
    
    def calculate_triple_similarity(triple, query_embedding):
        """计算三元组与查询的相似度"""
        try:
            triple_str = str(triple)
            triple_hash = compute_mdhash_id(content=triple_str, prefix="fact-")
            
            # 尝试从fact_embedding_store获取嵌入
            try:
                fact_row = fact_embedding_store.get_row(triple_hash)
                if fact_row is not None:
                    # 从存储中获取嵌入
                    triple_embedding = fact_embedding_store.get_embeddings([triple_hash])[0]
                else:
                    # 如果不存在，计算新的嵌入
                    triple_embedding = embedding_model.batch_encode([triple_str], norm=True)[0]
                    # 存储到fact_embedding_store
                    fact_embedding_store.insert_strings([triple_str])
            except:
                # 备用方案：直接计算嵌入
                triple_embedding = embedding_model.batch_encode([triple_str], norm=True)[0]
            
            # 计算余弦相似度
            similarity = np.dot(query_embedding, triple_embedding)
            return float(similarity)
        except Exception as e:
            logger.debug(f"Error calculating triple similarity: {e}")
            return 0.0
    
    def is_triple_activated(triple, similarity_score, relation_list):
        """
        判断三元组是否被激活
        激活条件：
        1. 相似度>0.6 且关系在关系列表中，或
        2. 相似度>0.9
        """
        relation = triple[1]
        
        # 条件1：相似度>0.6且关系在关系列表中
        if similarity_score > 0.6 and relation_list and relation in relation_list:
            return True
        
        # 条件2：相似度>0.9
        if similarity_score > 0.9:
            return True
        
        return False
    
    def calculate_path_score_with_embeddings(path, query_embedding):
        """
        使用嵌入平均的方式计算路径分数（原有版本）
        """
        if not path:
            return 0.0
        
        try:
            # 获取所有三元组的嵌入向量
            triple_embeddings = []
            activation_count = 0
            
            for i, triple in enumerate(path):
                # 计算三元组相似度
                similarity = calculate_triple_similarity(triple, query_embedding)
                
                # 检查是否在前两条路径中且被激活（仅在前两条中考虑激活）
                if i < 2 and is_triple_activated(triple, similarity, relation_list):
                    activation_count += 1
                
                # 获取三元组嵌入
                triple_str = str(triple)
                try:
                    triple_hash = compute_mdhash_id(content=triple_str, prefix="fact-")
                    fact_row = fact_embedding_store.get_row(triple_hash)
                    if fact_row is not None:
                        triple_embedding = fact_embedding_store.get_embeddings([triple_hash])[0]
                    else:
                        triple_embedding = embedding_model.batch_encode([triple_str], norm=True)[0]
                        fact_embedding_store.insert_strings([triple_str])
                except:
                    triple_embedding = embedding_model.batch_encode([triple_str], norm=True)[0]
                
                triple_embeddings.append(triple_embedding)
            
            # 计算三元组嵌入的平均值
            avg_embedding = np.mean(triple_embeddings, axis=0)
            
            # 计算平均嵌入与查询的相似度
            base_score = np.dot(query_embedding, avg_embedding)
            
            # 应用激活系数（激活三元组数量 * activation_factor）
            activation_boost = activation_factor ** activation_count
            
            # 应用路径长度衰减（如果路径长度 > mid_path_length）
            if len(path) > mid_path_length:
                decay_steps = len(path) - mid_path_length
                decay_penalty = decay_factor ** decay_steps
            else:
                decay_penalty = 1.0
            
            final_score = base_score * activation_boost * decay_penalty
            
            logger.debug(f"路径分数计算: base={base_score:.4f}, activation_boost={activation_boost:.4f}, "
                        f"decay_penalty={decay_penalty:.4f}, final={final_score:.4f}, "
                        f"activation_count={activation_count}, path_length={len(path)}")
            
            return float(final_score)
            
        except Exception as e:
            logger.debug(f"Error calculating path score with embeddings: {e}")
            return 0.0
    
    # Beam Search实现
    class PathState:
        def __init__(self, path, visited_nodes, score):
            self.path = path
            self.visited_nodes = visited_nodes
            self.score = score
        
        def __lt__(self, other):
            return self.score > other.score  # 用于优先队列，分数越高优先级越高
    
    import heapq
    
    # 初始化beam search
    beam = []
    final_paths = []
    
    # 为每个起始实体创建初始状态
    for entity in entity_list:
        if entity in graph:
            initial_state = PathState([], {entity}, 0.0)
            heapq.heappush(beam, initial_state)
    
    # Beam search主循环
    iteration = 0
    while beam:
        iteration += 1
        logger.debug(f"Beam search iteration {iteration}, beam size: {len(beam)}")
        
        current_beam = []
        
        # 处理当前beam中的所有状态
        while beam and len(current_beam) < beam_search_top_k:
            current_beam.append(heapq.heappop(beam))
        
        next_beam = []
        
        for state in current_beam:
            current_path = state.path
            current_visited = state.visited_nodes
            
            # 如果路径长度达到最大值，评估并添加到最终路径
            if len(current_path) >= max_length:
                if len(current_path) >= min_length:
                    path_score = calculate_path_score_with_embeddings(current_path, query_embedding)
                    if path_score >= final_path_score_threshold:
                        final_paths.append((current_path, path_score))
                continue
            
            # 确定当前节点
            if not current_path:
                # 起始状态，使用实体列表中的实体
                for entity in entity_list:
                    if entity in graph and entity in current_visited:
                        current_node = entity
                        break
                else:
                    continue
            else:
                current_node = current_path[-1][2]  # 路径最后一个三元组的尾节点
            
            # 获取所有邻居（不再进行预筛选）
            try:
                neighbors = list(graph.neighbors(current_node))
                valid_neighbors = [n for n in neighbors if n not in current_visited]
            except Exception as e:
                logger.debug(f"Error getting neighbors: {e}")
                valid_neighbors = []
            
            # 如果没有有效邻居，检查是否可以作为最终路径
            if not valid_neighbors:
                if len(current_path) >= min_length:
                    path_score = calculate_path_score_with_embeddings(current_path, query_embedding)
                    if path_score >= final_path_score_threshold:
                        final_paths.append((current_path, path_score))
            else:
                # 扩展路径到所有有效邻居
                for neighbor in valid_neighbors:
                    try:
                        rel = graph[current_node][neighbor].get("relation", "")
                        new_triple = (current_node, rel, neighbor)
                        new_path = current_path + [new_triple]
                        new_visited = current_visited | {neighbor}
                        
                        # 计算新路径的分数
                        new_score = calculate_path_score_with_embeddings(new_path, query_embedding)
                        
                        new_state = PathState(new_path, new_visited, new_score)
                        next_beam.append(new_state)
                    except Exception as e:
                        logger.debug(f"Error expanding path: {e}")
                        continue
        
        # 更新beam，保持top-K
        beam = []
        next_beam.sort(key=lambda x: x.score, reverse=True)
        for state in next_beam[:beam_search_top_k]:
            heapq.heappush(beam, state)
    
    # 去重、过滤和排序最终路径
    unique_paths = []
    seen_paths = set()
    
    # 按分数排序
    final_paths.sort(key=lambda x: x[1], reverse=True)
    
    for path, score in final_paths:
        # 过滤分数低于阈值的路径
        if score < final_path_score_threshold:
            continue
            
        path_str = path_to_string(path)
        if path_str not in seen_paths:
            unique_paths.append(list(path))
            seen_paths.add(path_str)
    
    # 最终只保留TOP 50
    unique_paths = unique_paths[:50]
    
    logger.info(f"备用beam search动态搜索完成: 找到 {len(unique_paths)} 条有效路径")
    if final_paths:
        logger.info(f"最高分数路径分数: {final_paths[0][1]:.4f}")
        if len(final_paths) > 1:
            logger.info(f"最低分数路径分数: {final_paths[min(len(final_paths)-1, 49)][1]:.4f}")
    
    return unique_paths

def is_valid_path(path, entity_list):
    """
    检查路径是否有效
    
    Args:
        path: 路径
        entity_list: 起始实体列表
        
    Returns:
        bool: 路径是否有效
    """
    if not path:
        return False
    
    # 检查路径是否以起始实体开始
    start_entity = path[0][0]
    if start_entity not in entity_list:
        return False
    
    # 检查是否有循环（节点重复）
    nodes_in_path = [edge[0] for edge in path] + [path[-1][2]]
    if len(nodes_in_path) != len(set(nodes_in_path)):
        return False
    
    # 检查关系是否合理
    for i, (h, r, t) in enumerate(path):
        # TODO 后续考虑跳过一些明显无意义的关系，以及追加过滤模块
        # if r in ["released in", "filmed in"] and t in entity_list:
        #     return False
        
        # 检查反向关系（如果存在）
        if i > 0:
            prev_h, prev_r, prev_t = path[i-1]
            if t == prev_h and r == prev_r:
                return False
    
    return True



# 定义一个函数来进行宽度优先搜索
def bfs_with_rule(graph, start_node, target_rule, max_p=10):
    result_paths = []
    queue = deque([(start_node, [])])  # 使用队列存储待探索节点和对应路径
    while queue:
        current_node, current_path = queue.popleft()

        # 如果当前路径符合规则，将其添加到结果列表中
        if len(current_path) == len(target_rule):
            result_paths.append(current_path)
            # if len(result_paths) >= max_p:
            #     break

        # 如果当前路径长度小于规则长度，继续探索
        if len(current_path) < len(target_rule):
            if current_node not in graph:
                continue
            for neighbor in graph.neighbors(current_node):
                # 剪枝：如果当前边类型与规则中的对应位置不匹配，不继续探索该路径
                rel = graph[current_node][neighbor]["relation"]
                if rel != target_rule[len(current_path)] or len(current_path) > len(
                    target_rule
                ):
                    continue
                queue.append((neighbor, current_path + [(current_node, rel, neighbor)]))

    return result_paths


def get_truth_paths(q_entity: list, a_entity: list, graph: nx.Graph) -> list:
    """
    Get shortest paths connecting question and answer entities.
    """
    # Select paths
    paths = []
    for h in q_entity:
        if h not in graph:
            continue
        for t in a_entity:
            if t not in graph:
                continue
            try:
                for p in nx.all_shortest_paths(graph, h, t):
                    paths.append(p)
            except:
                pass
    # Add relation to paths
    result_paths = []
    for p in paths:
        tmp = []
        for i in range(len(p) - 1):
            u = p[i]
            v = p[i + 1]
            tmp.append((u, graph[u][v]["relation"], v))
        result_paths.append(tmp)
    return result_paths


def get_simple_paths(q_entity: list, a_entity: list, graph: nx.Graph, hop=2) -> list:
    """
    Get all simple paths connecting question and answer entities within given hop
    """
    # Select paths
    paths = []
    for h in q_entity:
        if h not in graph:
            continue
        for t in a_entity:
            if t not in graph:
                continue
            try:
                for p in nx.all_simple_edge_paths(graph, h, t, cutoff=hop):
                    paths.append(p)
            except:
                pass
    # Add relation to paths
    result_paths = []
    for p in paths:
        result_paths.append([(e[0], graph[e[0]][e[1]]["relation"], e[1]) for e in p])
    return result_paths


def find_similar_nodes_for_entities(graph, entity_list, embedding_model=None, top_k=1, score_threshold=0.90, 
                                  relation_top_k=2, relation_score_threshold=0.85):
    """
    为每个实体找到图中向量余弦相似度最高的前top_k个图节点和关联边

    Args:
        graph (nx.DiGraph): 有向图
        entity_list (List[str]): 实体列表
        embedding_model: 嵌入模型，用于计算相似度
        top_k (int): 返回相似度最高的前k个节点
        score_threshold (float): 节点相似度分数阈值，只有大于此阈值的节点才会被加入结果
        relation_top_k (int): 返回相似度最高的前k个关系，默认为5（比节点更宽松）
        relation_score_threshold (float): 关系相似度分数阈值，默认为0.75（比节点更宽松）

    Returns:
        Tuple[List[str], List[str]]: (匹配的节点列表, 匹配的关系列表)
    """
    if embedding_model is None:
        # 如果没有提供嵌入模型，直接返回原始实体列表和空关系列表
        return list(entity_list), []

    all_nodes = list(graph.nodes())

    
    # 获取所有边的关系
    all_relations = set()

    for edge in graph.edges(data=True):
        source, target, data = edge
        relation = data.get('relation', '')
        if relation:
            all_relations.add(relation)
    
    all_relations = list(all_relations)
    
    # 使用列表而不是集合来避免迭代时修改的问题
    expanded_entity_list = list(entity_list)
    matched_nodes = set()
    matched_relations = set()

    try:
        # 使用batch_encode方法计算实体的嵌入向量
        entity_embeddings = embedding_model.batch_encode(expanded_entity_list)
        
        # 使用batch_encode方法计算图中所有节点的嵌入向量
        node_embeddings = embedding_model.batch_encode(all_nodes)
        
        # 使用batch_encode方法计算图中所有关系的嵌入向量
        relation_embeddings = embedding_model.batch_encode(all_relations) if all_relations else None
        
        # BGE模型的batch_encode已经返回numpy数组，但为了兼容性保留检查
        if hasattr(entity_embeddings, 'cpu'):
            entity_embeddings = entity_embeddings.cpu().numpy()
        if hasattr(node_embeddings, 'cpu'):
            node_embeddings = node_embeddings.cpu().numpy()
        if relation_embeddings is not None and hasattr(relation_embeddings, 'cpu'):
            relation_embeddings = relation_embeddings.cpu().numpy()

        # 使用批量计算相似度矩阵
        node_similarity_matrix = batch_cosine_similarity(entity_embeddings, node_embeddings)
        relation_similarity_matrix = batch_cosine_similarity(entity_embeddings, relation_embeddings) if relation_embeddings is not None else None
        
        # 为每个实体找到最相似的节点和关系
        for i, entity in enumerate(expanded_entity_list):
            # 1. 处理节点匹配
            entity_node_similarities = node_similarity_matrix[i]
            
            # 创建(节点, 相似度)对
            node_similarities = [(all_nodes[j], entity_node_similarities[j]) for j in range(len(all_nodes))]
            
            # 按相似度排序，取前top_k个
            node_similarities.sort(key=lambda x: x[1], reverse=True)
            
            # 只保留相似度分数大于阈值的节点
            filtered_node_similarities = [(node, score) for node, score in node_similarities[:top_k] if score >= score_threshold]
            
            for node, score in filtered_node_similarities:
                matched_nodes.add(node)
            
            # 2. 处理关系匹配
            if relation_similarity_matrix is not None:
                entity_relation_similarities = relation_similarity_matrix[i]
                
                # 创建(关系, 相似度)对
                relation_similarities = [(all_relations[j], entity_relation_similarities[j]) for j in range(len(all_relations))]
                
                # 按相似度排序，取前relation_top_k个
                relation_similarities.sort(key=lambda x: x[1], reverse=True)
                
                # 只保留相似度分数大于关系阈值的关系
                filtered_relation_similarities = [(relation, score) for relation, score in relation_similarities[:relation_top_k] if score >= relation_score_threshold]
                
                for relation, score in filtered_relation_similarities:
                    matched_relations.add(relation)
                    


        # 将原始实体也加入到匹配节点中
        # matched_nodes.update(expanded_entity_list)

    except Exception as e:
        print(f"Error in finding similar nodes and relations: {e}")
        # 如果出错，返回原始实体列表和空关系列表
        return list(entity_list), []

    return list(matched_nodes), list(matched_relations)


def cosine_similarity(vec1, vec2):
    """
    计算两个向量的余弦相似度

    Args:
        vec1: 第一个向量 (numpy array)
        vec2: 第二个向量 (numpy array)

    Returns:
        float: 余弦相似度
    """
    import numpy as np
    from numpy.linalg import norm

    # 确保输入是numpy数组
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    
    # 确保向量是2D的
    if vec1.ndim == 1:
        vec1 = vec1.reshape(1, -1)
    if vec2.ndim == 1:
        vec2 = vec2.reshape(1, -1)

    # 计算余弦相似度
    dot_product = np.dot(vec1, vec2.T)
    norm1 = norm(vec1, axis=1, keepdims=True)
    norm2 = norm(vec2, axis=1, keepdims=True)

    # 避免除零错误
    denominator = norm1 * norm2
    denominator = np.where(denominator == 0, 1e-8, denominator)

    similarity = dot_product / denominator
    return similarity


def batch_cosine_similarity(query_embeddings, candidate_embeddings):
    """
    批量计算余弦相似度，更高效

    Args:
        query_embeddings: 查询嵌入向量 (n_samples, embedding_dim)
        candidate_embeddings: 候选嵌入向量 (n_candidates, embedding_dim)

    Returns:
        numpy array: 相似度矩阵 (n_samples, n_candidates)
    """
    import numpy as np
    from numpy.linalg import norm
    
    # 确保输入是numpy数组
    query_embeddings = np.array(query_embeddings)
    candidate_embeddings = np.array(candidate_embeddings)
    
    # 归一化向量
    query_norms = norm(query_embeddings, axis=1, keepdims=True)
    candidate_norms = norm(candidate_embeddings, axis=1, keepdims=True)
    
    # 避免除零错误
    query_norms = np.where(query_norms == 0, 1e-8, query_norms)
    candidate_norms = np.where(candidate_norms == 0, 1e-8, candidate_norms)
    
    # 归一化
    query_normalized = query_embeddings / query_norms
    candidate_normalized = candidate_embeddings / candidate_norms
    
    # 计算相似度矩阵
    similarity_matrix = np.dot(query_normalized, candidate_normalized.T)
    
    return similarity_matrix