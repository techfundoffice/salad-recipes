#!/usr/bin/env python3
"""
Comprehensive test suite for QAOA Max-Cut implementation.
"""

import unittest
import numpy as np
import networkx as nx
import json
import tempfile
import os
from unittest.mock import patch, MagicMock

from run_qaoa import QAOAMaxCut, create_sample_graph, main
from utils import (
    evaluate_cut, brute_force_max_cut, generate_random_graph_with_known_cut,
    analyze_qaoa_results, validate_graph_input
)


class TestGraphGeneration(unittest.TestCase):
    """Test graph generation functions."""
    
    def test_random_graph_generation(self):
        """Test random graph generation."""
        graph = create_sample_graph('random', n=5, p=0.6, seed=42)
        self.assertEqual(len(graph.nodes()), 5)
        self.assertIsInstance(graph, nx.Graph)
        
    def test_complete_graph_generation(self):
        """Test complete graph generation."""
        graph = create_sample_graph('complete', n=4)
        self.assertEqual(len(graph.nodes()), 4)
        self.assertEqual(len(graph.edges()), 6)  # Complete graph: n*(n-1)/2
        
    def test_cycle_graph_generation(self):
        """Test cycle graph generation."""
        graph = create_sample_graph('cycle', n=5)
        self.assertEqual(len(graph.nodes()), 5)
        self.assertEqual(len(graph.edges()), 5)
        
    def test_custom_graph_generation(self):
        """Test custom graph generation."""
        edges = [(0, 1), (1, 2), (2, 0)]
        graph = create_sample_graph('custom', edges=edges)
        self.assertEqual(len(graph.nodes()), 3)
        self.assertEqual(len(graph.edges()), 3)
        
    def test_invalid_graph_type(self):
        """Test invalid graph type raises error."""
        with self.assertRaises(ValueError):
            create_sample_graph('invalid_type')


class TestQAOAMaxCut(unittest.TestCase):
    """Test QAOA Max-Cut implementation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.small_graph = create_sample_graph('complete', n=3)
        self.qaoa_solver = QAOAMaxCut(self.small_graph, p=1, use_ibm_runtime=False)
        
    def test_qaoa_initialization(self):
        """Test QAOA solver initialization."""
        self.assertEqual(self.qaoa_solver.num_qubits, 3)
        self.assertEqual(self.qaoa_solver.p, 1)
        self.assertFalse(self.qaoa_solver.use_ibm_runtime)
        
    def test_cost_hamiltonian_creation(self):
        """Test cost Hamiltonian creation."""
        hamiltonian = self.qaoa_solver._create_cost_hamiltonian()
        self.assertIsNotNone(hamiltonian)
        # For 3-node complete graph, should have terms for each edge
        
    def test_qaoa_circuit_creation(self):
        """Test QAOA circuit creation."""
        beta = [0.5]
        gamma = [0.3]
        circuit = self.qaoa_solver.create_qaoa_circuit(beta, gamma)
        self.assertEqual(circuit.num_qubits, 3)
        self.assertGreater(len(circuit.data), 0)
        
    def test_qaoa_solve_small_graph(self):
        """Test QAOA solving on small graph."""
        result = self.qaoa_solver.solve(maxiter=20)
        
        # Check result structure
        self.assertIn('cut_value', result)
        self.assertIn('energy', result)
        self.assertIn('optimal_parameters', result)
        self.assertIn('num_qubits', result)
        self.assertIn('function_evaluations', result)
        
        # Check result values
        self.assertIsInstance(result['cut_value'], float)
        self.assertIsInstance(result['energy'], float)
        self.assertEqual(result['num_qubits'], 3)
        self.assertGreater(result['function_evaluations'], 0)
        
        # For complete graph with 3 nodes, max cut should be 2
        self.assertLessEqual(result['cut_value'], 2.1)  # Allow small numerical error
        
    def test_qaoa_different_depths(self):
        """Test QAOA with different depths."""
        for p in [1, 2]:
            solver = QAOAMaxCut(self.small_graph, p=p, use_ibm_runtime=False)
            result = solver.solve(maxiter=10)
            self.assertEqual(len(result['optimal_parameters']['beta']), p)
            self.assertEqual(len(result['optimal_parameters']['gamma']), p)


class TestUtilityFunctions(unittest.TestCase):
    """Test utility functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.triangle_graph = nx.Graph([(0, 1), (1, 2), (2, 0)])
        
    def test_evaluate_cut(self):
        """Test cut evaluation function."""
        # For triangle graph, cutting any single node gives cut value 2
        cut_value = evaluate_cut(self.triangle_graph, [0])
        self.assertEqual(cut_value, 2)
        
        # Cutting no nodes gives cut value 0
        cut_value = evaluate_cut(self.triangle_graph, [])
        self.assertEqual(cut_value, 0)
        
    def test_brute_force_max_cut(self):
        """Test brute force max cut solver."""
        best_cut, best_value = brute_force_max_cut(self.triangle_graph)
        self.assertEqual(best_value, 2)  # Triangle graph max cut is 2
        self.assertEqual(len(best_cut), 1)  # One node on one side
        
    def test_brute_force_large_graph_error(self):
        """Test brute force solver raises error for large graphs."""
        large_graph = nx.complete_graph(25)
        with self.assertRaises(ValueError):
            brute_force_max_cut(large_graph)
            
    def test_generate_random_graph_with_known_cut(self):
        """Test random graph generation with known cut."""
        graph, cut = generate_random_graph_with_known_cut(6, 3, intra_prob=0.1, inter_prob=0.9)
        self.assertEqual(len(graph.nodes()), 6)
        self.assertEqual(len(cut), 3)
        
        # Verify the cut is reasonable
        cut_value = evaluate_cut(graph, cut)
        self.assertGreater(cut_value, 0)
        
    def test_validate_graph_input_networkx(self):
        """Test graph input validation with NetworkX graph."""
        validated = validate_graph_input(self.triangle_graph)
        self.assertIsInstance(validated, nx.Graph)
        self.assertEqual(len(validated.edges()), 3)
        
    def test_validate_graph_input_edge_list(self):
        """Test graph input validation with edge list."""
        edges = [(0, 1), (1, 2), (2, 0)]
        validated = validate_graph_input(edges)
        self.assertIsInstance(validated, nx.Graph)
        self.assertEqual(len(validated.edges()), 3)
        
    def test_validate_graph_input_adjacency_dict(self):
        """Test graph input validation with adjacency dictionary."""
        adj_dict = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
        validated = validate_graph_input(adj_dict)
        self.assertIsInstance(validated, nx.Graph)
        self.assertEqual(len(validated.edges()), 3)
        
    def test_validate_graph_input_json_string(self):
        """Test graph input validation with JSON string."""
        edges_json = '[[0, 1], [1, 2], [2, 0]]'
        validated = validate_graph_input(edges_json)
        self.assertIsInstance(validated, nx.Graph)
        self.assertEqual(len(validated.edges()), 3)
        
    def test_validate_graph_input_invalid(self):
        """Test graph input validation with invalid input."""
        with self.assertRaises(ValueError):
            validate_graph_input("invalid string")
            
        with self.assertRaises(ValueError):
            validate_graph_input(123)


class TestAnalysisTools(unittest.TestCase):
    """Test analysis and reporting tools."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.sample_result = {
            'cut_value': 1.8,
            'energy': -0.3,
            'optimal_parameters': {
                'beta': [0.5, 0.7],
                'gamma': [0.3, 0.4]
            },
            'num_qubits': 4,
            'num_edges': 5,
            'qaoa_depth': 2,
            'function_evaluations': 50,
            'graph_info': {
                'type': 'random',
                'nodes': [0, 1, 2, 3],
                'edges': [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)],
                'num_nodes': 4,
                'num_edges': 5
            }
        }
        
    def test_analyze_qaoa_results(self):
        """Test QAOA results analysis."""
        analysis = analyze_qaoa_results(self.sample_result)
        
        self.assertIn('parameter_analysis', analysis)
        self.assertIn('performance_metrics', analysis)
        
        # Check parameter analysis
        param_analysis = analysis['parameter_analysis']
        self.assertIn('beta_mean', param_analysis)
        self.assertIn('gamma_mean', param_analysis)
        self.assertEqual(param_analysis['beta_mean'], 0.6)  # (0.5 + 0.7) / 2
        self.assertEqual(param_analysis['gamma_mean'], 0.35)  # (0.3 + 0.4) / 2
        
        # Check performance metrics
        perf_metrics = analysis['performance_metrics']
        self.assertIn('cut_density', perf_metrics)
        self.assertIn('qubits_per_edge', perf_metrics)


class TestMainFunction(unittest.TestCase):
    """Test main execution function."""
    
    def test_main_with_environment_variables(self):
        """Test main function with environment variables."""
        with patch.dict(os.environ, {
            'GRAPH_TYPE': 'complete',
            'NUM_NODES': '3',
            'QAOA_DEPTH': '1',
            'MAX_ITERATIONS': '20',
            'OUTPUT_FILE': '/tmp/test_qaoa_result.json'
        }):
            # Mock the file writing to avoid actual file operations
            with patch('builtins.open', create=True) as mock_open:
                mock_file = MagicMock()
                mock_open.return_value.__enter__.return_value = mock_file
                
                result = main()
                
                # Check that result is returned
                self.assertIsInstance(result, dict)
                self.assertIn('cut_value', result)
                self.assertIn('graph_info', result)
                
    def test_main_with_custom_edges(self):
        """Test main function with custom edges."""
        with patch.dict(os.environ, {
            'GRAPH_TYPE': 'custom',
            'CUSTOM_EDGES': '[[0,1],[1,2],[2,0]]',
            'QAOA_DEPTH': '1',
            'MAX_ITERATIONS': '10',
            'OUTPUT_FILE': '/tmp/test_qaoa_custom.json'
        }):
            with patch('builtins.open', create=True) as mock_open:
                mock_file = MagicMock()
                mock_open.return_value.__enter__.return_value = mock_file
                
                result = main()
                
                self.assertEqual(result['graph_info']['num_nodes'], 3)
                self.assertEqual(result['graph_info']['num_edges'], 3)


class TestErrorHandling(unittest.TestCase):
    """Test error handling and edge cases."""
    
    def test_empty_graph(self):
        """Test handling of empty graph."""
        empty_graph = nx.Graph()
        with self.assertRaises(ValueError):
            QAOAMaxCut(empty_graph, p=1)
            
    def test_single_node_graph(self):
        """Test handling of single node graph."""
        single_node = nx.Graph()
        single_node.add_node(0)
        # Should raise error for graph with no edges
        with self.assertRaises(ValueError):
            QAOAMaxCut(single_node, p=1)
            
    def test_invalid_qaoa_depth(self):
        """Test invalid QAOA depth."""
        graph = create_sample_graph('complete', n=3)
        with self.assertRaises(ValueError):
            QAOAMaxCut(graph, p=0)  # Invalid depth
            
    def test_invalid_max_iterations(self):
        """Test invalid max iterations."""
        graph = create_sample_graph('complete', n=3)
        solver = QAOAMaxCut(graph, p=1)
        with self.assertRaises(ValueError):
            solver.solve(maxiter=-1)


class TestIntegration(unittest.TestCase):
    """Integration tests for complete workflow."""
    
    def test_complete_workflow_random_graph(self):
        """Test complete workflow with random graph."""
        # Generate graph
        graph = create_sample_graph('random', n=5, p=0.6, seed=42)
        
        # Solve with QAOA
        solver = QAOAMaxCut(graph, p=1, use_ibm_runtime=False)
        result = solver.solve(maxiter=30)
        
        # Analyze results
        analysis = analyze_qaoa_results(result)
        
        # Verify reasonable results
        self.assertGreater(result['cut_value'], 0)
        self.assertLessEqual(result['cut_value'], len(graph.edges()))
        self.assertIn('approximation_ratio', analysis)
        
    def test_complete_workflow_known_solution(self):
        """Test complete workflow with graph of known solution."""
        # Create triangle graph (known max cut = 2)
        graph = nx.Graph([(0, 1), (1, 2), (2, 0)])
        
        # Solve with QAOA
        solver = QAOAMaxCut(graph, p=2, use_ibm_runtime=False)
        result = solver.solve(maxiter=50)
        
        # Check approximation quality
        optimal_cut, optimal_value = brute_force_max_cut(graph)
        approximation_ratio = result['cut_value'] / optimal_value
        
        # Should get reasonable approximation (at least 50% for this simple case)
        self.assertGreater(approximation_ratio, 0.5)
        
    def test_json_serialization(self):
        """Test that results can be serialized to JSON."""
        graph = create_sample_graph('complete', n=3)
        solver = QAOAMaxCut(graph, p=1, use_ibm_runtime=False)
        result = solver.solve(maxiter=10)
        
        # Should be able to serialize to JSON without errors
        try:
            json_str = json.dumps(result)
            parsed = json.loads(json_str)
            self.assertIn('cut_value', parsed)
        except (TypeError, ValueError) as e:
            self.fail(f"JSON serialization failed: {e}")


def run_performance_benchmark():
    """Run performance benchmark for different graph sizes."""
    print("\nPerformance Benchmark")
    print("=" * 50)
    
    import time
    
    for n in [3, 4, 5, 6]:
        graph = create_sample_graph('random', n=n, p=0.6, seed=42)
        solver = QAOAMaxCut(graph, p=1, use_ibm_runtime=False)
        
        start_time = time.time()
        result = solver.solve(maxiter=20)
        end_time = time.time()
        
        print(f"n={n}: {end_time - start_time:.2f}s, "
              f"cut={result['cut_value']:.3f}, "
              f"evals={result['function_evaluations']}")


if __name__ == '__main__':
    # Run unit tests
    print("Running QAOA Max-Cut Test Suite")
    print("=" * 50)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestGraphGeneration,
        TestQAOAMaxCut,
        TestUtilityFunctions,
        TestAnalysisTools,
        TestMainFunction,
        TestErrorHandling,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Run performance benchmark if tests pass
    if result.wasSuccessful():
        run_performance_benchmark()
        print(f"\nAll tests passed! ({result.testsRun} tests)")
    else:
        print(f"\nTests failed: {len(result.failures)} failures, {len(result.errors)} errors")
        exit(1)
