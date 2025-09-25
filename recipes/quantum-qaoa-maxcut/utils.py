#!/usr/bin/env python3
"""
Utility functions for QAOA Max-Cut implementation.
"""

import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Any
import matplotlib.pyplot as plt
import json


def visualize_graph(graph: nx.Graph, cut: List[int] = None, save_path: str = None) -> None:
    """
    Visualize a graph with optional cut highlighting.
    
    Args:
        graph: NetworkX graph to visualize
        cut: List of nodes in one partition of the cut
        save_path: Path to save the visualization
    """
    plt.figure(figsize=(10, 8))
    
    # Create layout
    pos = nx.spring_layout(graph, seed=42)
    
    # Color nodes based on cut
    if cut is not None:
        node_colors = ['red' if node in cut else 'blue' for node in graph.nodes()]
        edge_colors = []
        for edge in graph.edges():
            if (edge[0] in cut) != (edge[1] in cut):  # Edge crosses the cut
                edge_colors.append('red')
            else:
                edge_colors.append('black')
    else:
        node_colors = 'lightblue'
        edge_colors = 'black'
    
    # Draw graph
    nx.draw(graph, pos, 
            node_color=node_colors,
            edge_color=edge_colors,
            with_labels=True,
            node_size=500,
            font_size=16,
            font_weight='bold')
    
    plt.title("Graph Visualization" + (" with Max-Cut" if cut else ""))
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def evaluate_cut(graph: nx.Graph, cut: List[int]) -> int:
    """
    Evaluate the value of a cut.
    
    Args:
        graph: NetworkX graph
        cut: List of nodes in one partition
        
    Returns:
        Number of edges crossing the cut
    """
    cut_set = set(cut)
    cut_value = 0
    
    for edge in graph.edges():
        if (edge[0] in cut_set) != (edge[1] in cut_set):
            cut_value += 1
    
    return cut_value


def brute_force_max_cut(graph: nx.Graph) -> Tuple[List[int], int]:
    """
    Find the maximum cut using brute force (for small graphs only).
    
    Args:
        graph: NetworkX graph
        
    Returns:
        Tuple of (best_cut, cut_value)
    """
    nodes = list(graph.nodes())
    n = len(nodes)
    
    if n > 20:
        raise ValueError("Graph too large for brute force (>20 nodes)")
    
    best_cut = []
    best_value = 0
    
    # Try all possible cuts (2^n possibilities)
    for i in range(2**n):
        cut = [nodes[j] for j in range(n) if (i >> j) & 1]
        value = evaluate_cut(graph, cut)
        
        if value > best_value:
            best_value = value
            best_cut = cut
    
    return best_cut, best_value


def generate_random_graph_with_known_cut(n: int, cut_size: int, 
                                       intra_prob: float = 0.1, 
                                       inter_prob: float = 0.9) -> Tuple[nx.Graph, List[int]]:
    """
    Generate a random graph with a known good cut.
    
    Args:
        n: Number of nodes
        cut_size: Size of one partition
        intra_prob: Probability of edges within partitions
        inter_prob: Probability of edges between partitions
        
    Returns:
        Tuple of (graph, cut)
    """
    if cut_size >= n:
        raise ValueError("Cut size must be less than number of nodes")
    
    # Define partitions
    partition_1 = list(range(cut_size))
    partition_2 = list(range(cut_size, n))
    
    G = nx.Graph()
    G.add_nodes_from(range(n))
    
    # Add edges within partitions (low probability)
    for i in partition_1:
        for j in partition_1:
            if i < j and np.random.random() < intra_prob:
                G.add_edge(i, j)
    
    for i in partition_2:
        for j in partition_2:
            if i < j and np.random.random() < intra_prob:
                G.add_edge(i, j)
    
    # Add edges between partitions (high probability)
    for i in partition_1:
        for j in partition_2:
            if np.random.random() < inter_prob:
                G.add_edge(i, j)
    
    return G, partition_1


def analyze_qaoa_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze QAOA results and provide additional insights.
    
    Args:
        results: QAOA results dictionary
        
    Returns:
        Enhanced results with analysis
    """
    analysis = {
        'approximation_ratio': None,
        'cut_efficiency': None,
        'parameter_analysis': {},
        'performance_metrics': {}
    }
    
    # Calculate approximation ratio if we can compute optimal
    graph_info = results.get('graph_info', {})
    if graph_info.get('num_nodes', 0) <= 10:  # Only for small graphs
        try:
            edges = graph_info.get('edges', [])
            G = nx.Graph()
            G.add_edges_from(edges)
            
            optimal_cut, optimal_value = brute_force_max_cut(G)
            qaoa_value = results.get('cut_value', 0)
            
            if optimal_value > 0:
                analysis['approximation_ratio'] = qaoa_value / optimal_value
                analysis['optimal_cut_value'] = optimal_value
                analysis['optimal_cut'] = optimal_cut
        except Exception as e:
            analysis['approximation_error'] = str(e)
    
    # Analyze parameters
    params = results.get('optimal_parameters', {})
    if params:
        beta_params = params.get('beta', [])
        gamma_params = params.get('gamma', [])
        
        analysis['parameter_analysis'] = {
            'beta_mean': np.mean(beta_params) if beta_params else 0,
            'beta_std': np.std(beta_params) if beta_params else 0,
            'gamma_mean': np.mean(gamma_params) if gamma_params else 0,
            'gamma_std': np.std(gamma_params) if gamma_params else 0,
            'beta_range': [min(beta_params), max(beta_params)] if beta_params else [0, 0],
            'gamma_range': [min(gamma_params), max(gamma_params)] if gamma_params else [0, 0]
        }
    
    # Performance metrics
    analysis['performance_metrics'] = {
        'cut_density': results.get('cut_value', 0) / max(results.get('num_edges', 1), 1),
        'qubits_per_edge': results.get('num_qubits', 0) / max(results.get('num_edges', 1), 1),
        'evaluations_per_qubit': results.get('function_evaluations', 0) / max(results.get('num_qubits', 1), 1)
    }
    
    return analysis


def export_results_summary(results: Dict[str, Any], analysis: Dict[str, Any], 
                         output_path: str = "/tmp/qaoa_summary.txt") -> None:
    """
    Export a human-readable summary of QAOA results.
    
    Args:
        results: QAOA results
        analysis: Analysis results
        output_path: Path to save summary
    """
    with open(output_path, 'w') as f:
        f.write("QAOA Max-Cut Results Summary\n")
        f.write("=" * 40 + "\n\n")
        
        # Basic results
        f.write(f"Cut Value: {results.get('cut_value', 'N/A'):.4f}\n")
        f.write(f"Energy: {results.get('energy', 'N/A'):.4f}\n")
        f.write(f"Number of Qubits: {results.get('num_qubits', 'N/A')}\n")
        f.write(f"Number of Edges: {results.get('num_edges', 'N/A')}\n")
        f.write(f"QAOA Depth: {results.get('qaoa_depth', 'N/A')}\n")
        f.write(f"Function Evaluations: {results.get('function_evaluations', 'N/A')}\n\n")
        
        # Analysis
        if analysis.get('approximation_ratio'):
            f.write(f"Approximation Ratio: {analysis['approximation_ratio']:.4f}\n")
            f.write(f"Optimal Cut Value: {analysis.get('optimal_cut_value', 'N/A')}\n\n")
        
        # Parameters
        params = results.get('optimal_parameters', {})
        if params:
            f.write("Optimal Parameters:\n")
            f.write(f"  Beta: {params.get('beta', [])}\n")
            f.write(f"  Gamma: {params.get('gamma', [])}\n\n")
        
        # Performance metrics
        perf = analysis.get('performance_metrics', {})
        if perf:
            f.write("Performance Metrics:\n")
            f.write(f"  Cut Density: {perf.get('cut_density', 'N/A'):.4f}\n")
            f.write(f"  Qubits per Edge: {perf.get('qubits_per_edge', 'N/A'):.4f}\n")
            f.write(f"  Evaluations per Qubit: {perf.get('evaluations_per_qubit', 'N/A'):.4f}\n")


def validate_graph_input(graph_data: Any) -> nx.Graph:
    """
    Validate and convert various graph input formats to NetworkX graph.
    
    Args:
        graph_data: Graph data in various formats
        
    Returns:
        NetworkX graph
    """
    if isinstance(graph_data, nx.Graph):
        return graph_data
    
    elif isinstance(graph_data, dict):
        # Assume adjacency dict format
        G = nx.Graph()
        for node, neighbors in graph_data.items():
            for neighbor in neighbors:
                G.add_edge(node, neighbor)
        return G
    
    elif isinstance(graph_data, list):
        # Assume edge list format
        G = nx.Graph()
        G.add_edges_from(graph_data)
        return G
    
    elif isinstance(graph_data, str):
        # Try to parse as JSON
        try:
            parsed = json.loads(graph_data)
            return validate_graph_input(parsed)
        except json.JSONDecodeError:
            raise ValueError("Invalid graph string format")
    
    else:
        raise ValueError(f"Unsupported graph input type: {type(graph_data)}")
