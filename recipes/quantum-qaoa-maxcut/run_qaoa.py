#!/usr/bin/env python3
"""
QAOA Max-Cut Implementation for Salad Recipes

This script implements the Quantum Approximate Optimization Algorithm (QAOA)
for solving the Maximum Cut problem on graphs using Qiskit.
"""

import os
import json
import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Any
import logging

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms import QAOA
from qiskit_algorithms.utils import algorithm_globals

# Optional: IBM Runtime for cloud execution
try:
    from qiskit_ibm_runtime import QiskitRuntimeService, Estimator as RuntimeEstimator
    IBM_RUNTIME_AVAILABLE = True
except ImportError:
    IBM_RUNTIME_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class QAOAMaxCut:
    """QAOA implementation for Maximum Cut problem."""
    
    def __init__(self, graph: nx.Graph, p: int = 1, use_ibm_runtime: bool = False):
        """
        Initialize QAOA Max-Cut solver.
        
        Args:
            graph: NetworkX graph for Max-Cut problem
            p: Number of QAOA layers (depth)
            use_ibm_runtime: Whether to use IBM Quantum Runtime
        """
        # Validate inputs
        if not isinstance(graph, nx.Graph):
            raise TypeError("Graph must be a NetworkX Graph object")
        if len(graph.nodes()) == 0:
            raise ValueError("Graph must have at least one node")
        if len(graph.edges()) == 0:
            raise ValueError("Graph must have at least one edge for Max-Cut problem")
        if not isinstance(p, int) or p < 1:
            raise ValueError("QAOA depth p must be a positive integer")
            
        self.graph = graph
        self.p = p
        self.use_ibm_runtime = use_ibm_runtime
        self.num_qubits = len(graph.nodes())
        
        # Set random seed for reproducibility
        algorithm_globals.random_seed = 42
        
        # Initialize estimator
        self.estimator = self._setup_estimator()
        
        # Create cost Hamiltonian
        self.cost_hamiltonian = self._create_cost_hamiltonian()
        
    def _setup_estimator(self):
        """Setup the quantum estimator (local or IBM Runtime)."""
        if self.use_ibm_runtime and IBM_RUNTIME_AVAILABLE:
            try:
                service = QiskitRuntimeService()
                backend = service.least_busy(operational=True, simulator=False)
                logger.info(f"Using IBM Runtime backend: {backend.name}")
                return RuntimeEstimator(backend=backend)
            except Exception as e:
                logger.warning(f"Failed to setup IBM Runtime: {e}. Falling back to local simulator.")
                
        # Use local simulator
        logger.info("Using local Qiskit StatevectorEstimator")
        return StatevectorEstimator()
    
    def _create_cost_hamiltonian(self) -> SparsePauliOp:
        """Create the cost Hamiltonian for Max-Cut problem."""
        pauli_list = []
        coeffs = []
        
        for edge in self.graph.edges():
            i, j = edge
            # For Max-Cut, we want to maximize the number of cut edges
            # Cost function: sum over edges of (1 - Z_i * Z_j) / 2
            # This gives 1 if edge is cut, 0 if not cut
            pauli_str = ['I'] * self.num_qubits
            pauli_str[i] = 'Z'
            pauli_str[j] = 'Z'
            
            pauli_list.append(''.join(pauli_str))
            coeffs.append(-0.5)  # Negative because we want to maximize
            
            # Add constant term (1/2 for each edge)
            pauli_list.append('I' * self.num_qubits)
            coeffs.append(0.5)
        
        return SparsePauliOp(pauli_list, coeffs)
    
    def create_qaoa_circuit(self, beta: List[float], gamma: List[float]) -> QuantumCircuit:
        """
        Create QAOA circuit with given parameters.
        
        Args:
            beta: Mixing angles
            gamma: Cost angles
            
        Returns:
            QAOA quantum circuit
        """
        qc = QuantumCircuit(self.num_qubits)
        
        # Initial state: equal superposition
        qc.h(range(self.num_qubits))
        
        # QAOA layers
        for layer in range(self.p):
            # Cost unitary (problem-specific)
            for edge in self.graph.edges():
                i, j = edge
                qc.rzz(2 * gamma[layer], i, j)
            
            # Mixing unitary
            for qubit in range(self.num_qubits):
                qc.rx(2 * beta[layer], qubit)
        
        return qc
    
    def solve(self, maxiter: int = 100) -> Dict[str, Any]:
        """
        Solve Max-Cut using QAOA.
        
        Args:
            maxiter: Maximum iterations for classical optimizer
            
        Returns:
            Dictionary containing results
        """
        # Validate maxiter
        if not isinstance(maxiter, int) or maxiter < 1:
            raise ValueError("maxiter must be a positive integer")
        logger.info(f"Starting QAOA Max-Cut for graph with {self.num_qubits} nodes, {len(self.graph.edges())} edges")
        
        # Setup QAOA
        optimizer = COBYLA(maxiter=maxiter)
        from qiskit.primitives import StatevectorSampler
        sampler = StatevectorSampler()
        qaoa = QAOA(
            sampler=sampler,
            optimizer=optimizer,
            reps=self.p
        )
        
        # Run QAOA
        logger.info("Running QAOA optimization...")
        result = qaoa.compute_minimum_eigenvalue(self.cost_hamiltonian)
        
        # Extract results
        optimal_params = result.optimal_point
        optimal_value = result.optimal_value
        
        # Get the optimal circuit - parameters are in order [beta_0, gamma_0, beta_1, gamma_1, ...]
        beta_opt = [optimal_params[2*i] for i in range(self.p)]
        gamma_opt = [optimal_params[2*i + 1] for i in range(self.p)]
        
        optimal_circuit = self.create_qaoa_circuit(beta_opt, gamma_opt)
        
        # Calculate cut value (convert from energy)
        # Energy = -cut_value + constant, so cut_value = -energy + constant
        num_edges = len(self.graph.edges())
        cut_value = -optimal_value + num_edges / 2
        
        logger.info(f"QAOA completed. Cut value: {cut_value:.4f}")
        
        return {
            'cut_value': float(cut_value),
            'energy': float(optimal_value),
            'optimal_parameters': {
                'beta': [float(x) for x in beta_opt],
                'gamma': [float(x) for x in gamma_opt]
            },
            'num_qubits': int(self.num_qubits),
            'num_edges': int(num_edges),
            'qaoa_depth': int(self.p),
            'function_evaluations': int(result.cost_function_evals)
        }


def create_sample_graph(graph_type: str = "random", **kwargs) -> nx.Graph:
    """Create a sample graph for testing."""
    if graph_type == "random":
        n = kwargs.get('n', 4)
        p = kwargs.get('p', 0.6)
        seed = kwargs.get('seed', 42)
        return nx.erdos_renyi_graph(n, p, seed=seed)
    
    elif graph_type == "complete":
        n = kwargs.get('n', 4)
        return nx.complete_graph(n)
    
    elif graph_type == "cycle":
        n = kwargs.get('n', 4)
        return nx.cycle_graph(n)
    
    elif graph_type == "custom":
        # Create from edge list
        edges = kwargs.get('edges', [(0, 1), (1, 2), (2, 3), (3, 0)])
        G = nx.Graph()
        G.add_edges_from(edges)
        return G
    
    else:
        raise ValueError(f"Unknown graph type: {graph_type}")


def main():
    """Main execution function."""
    # Configuration from environment variables
    graph_type = os.getenv('GRAPH_TYPE', 'random')
    num_nodes = int(os.getenv('NUM_NODES', '4'))
    edge_prob = float(os.getenv('EDGE_PROB', '0.6'))
    qaoa_depth = int(os.getenv('QAOA_DEPTH', '1'))
    max_iterations = int(os.getenv('MAX_ITERATIONS', '100'))
    use_ibm_runtime = os.getenv('USE_IBM_RUNTIME', 'false').lower() == 'true'
    
    # Custom edges (if provided)
    custom_edges_str = os.getenv('CUSTOM_EDGES', '')
    custom_edges = []
    if custom_edges_str:
        try:
            custom_edges = json.loads(custom_edges_str)
        except json.JSONDecodeError:
            logger.warning("Invalid CUSTOM_EDGES format, using default graph")
    
    logger.info(f"Configuration: graph_type={graph_type}, nodes={num_nodes}, depth={qaoa_depth}")
    
    # Create graph
    if graph_type == "custom" and custom_edges:
        graph = create_sample_graph(graph_type, edges=custom_edges)
    else:
        graph = create_sample_graph(
            graph_type, 
            n=num_nodes, 
            p=edge_prob
        )
    
    logger.info(f"Created graph with {len(graph.nodes())} nodes and {len(graph.edges())} edges")
    
    # Solve Max-Cut with QAOA
    qaoa_solver = QAOAMaxCut(graph, p=qaoa_depth, use_ibm_runtime=use_ibm_runtime)
    result = qaoa_solver.solve(maxiter=max_iterations)
    
    # Add graph information to result
    result['graph_info'] = {
        'type': graph_type,
        'nodes': list(graph.nodes()),
        'edges': list(graph.edges()),
        'num_nodes': len(graph.nodes()),
        'num_edges': len(graph.edges())
    }
    
    # Output results
    output_file = os.getenv('OUTPUT_FILE', '/tmp/qaoa_result.json')
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    logger.info(f"Results saved to {output_file}")
    
    # Also print to stdout for container logs
    print(json.dumps(result, indent=2))
    
    return result


if __name__ == "__main__":
    main()
