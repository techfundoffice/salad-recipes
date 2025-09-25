# QAOA Max-Cut Quantum Computing Recipe

This recipe implements the **Quantum Approximate Optimization Algorithm (QAOA)** for solving the **Maximum Cut problem** on graphs using Qiskit. The implementation supports both local quantum simulation and IBM Quantum Runtime execution.

## Overview

The Maximum Cut problem is a classic optimization problem where the goal is to partition the vertices of a graph into two sets such that the number of edges between the sets is maximized. QAOA is a hybrid quantum-classical algorithm that can find approximate solutions to this NP-hard problem.

## Features

- **Flexible Graph Input**: Support for random graphs, complete graphs, cycle graphs, and custom edge lists
- **Configurable QAOA Depth**: Adjustable number of QAOA layers for better approximation
- **Multiple Backends**: Local simulation with Qiskit Aer or cloud execution with IBM Quantum Runtime
- **GPU Acceleration**: Optional GPU support for larger quantum simulations
- **Comprehensive Output**: Detailed results including optimal parameters, cut values, and performance metrics

## Configuration

The container can be configured using environment variables:

### Graph Configuration
- `GRAPH_TYPE`: Type of graph to generate (`random`, `complete`, `cycle`, `custom`)
- `NUM_NODES`: Number of nodes in the graph (default: 4)
- `EDGE_PROB`: Edge probability for random graphs (default: 0.6)
- `CUSTOM_EDGES`: JSON array of custom edges, e.g., `[[0,1],[1,2],[2,3]]`

### QAOA Configuration
- `QAOA_DEPTH`: Number of QAOA layers (default: 1)
- `MAX_ITERATIONS`: Maximum iterations for classical optimizer (default: 100)

### Execution Configuration
- `USE_IBM_RUNTIME`: Use IBM Quantum Runtime (`true`/`false`, default: `false`)
- `QISKIT_IBM_TOKEN`: IBM Quantum token (required if `USE_IBM_RUNTIME=true`)
- `OUTPUT_FILE`: Path to save results JSON (default: `/tmp/output/qaoa_result.json`)

### Container Configuration
- `INTERACTIVE_MODE`: Keep container running after computation (`true`/`false`)
- `SERVE_RESULTS`: Start HTTP server to serve results (`true`/`false`)

## Usage Examples

### Basic Usage (Random Graph)
```bash
docker run ghcr.io/techfundoffice/quantum-qaoa-maxcut:latest
```

### Custom Graph with Specific Parameters
```bash
docker run -e GRAPH_TYPE=custom \
           -e CUSTOM_EDGES='[[0,1],[1,2],[2,3],[3,0],[0,2]]' \
           -e QAOA_DEPTH=2 \
           -e MAX_ITERATIONS=200 \
           ghcr.io/techfundoffice/quantum-qaoa-maxcut:latest
```

### Complete Graph with IBM Runtime
```bash
docker run -e GRAPH_TYPE=complete \
           -e NUM_NODES=6 \
           -e USE_IBM_RUNTIME=true \
           -e QISKIT_IBM_TOKEN=your_token_here \
           ghcr.io/techfundoffice/quantum-qaoa-maxcut:latest
```

### Interactive Mode with Result Server
```bash
docker run -p 8080:8080 \
           -e INTERACTIVE_MODE=true \
           -e SERVE_RESULTS=true \
           ghcr.io/techfundoffice/quantum-qaoa-maxcut:latest
```

## Output Format

The algorithm outputs a JSON file with the following structure:

```json
{
  "cut_value": 3.8542,
  "energy": -3.3542,
  "optimal_parameters": {
    "beta": [0.7854],
    "gamma": [0.3927]
  },
  "num_qubits": 4,
  "num_edges": 5,
  "qaoa_depth": 1,
  "function_evaluations": 42,
  "graph_info": {
    "type": "random",
    "nodes": [0, 1, 2, 3],
    "edges": [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]],
    "num_nodes": 4,
    "num_edges": 5
  }
}
```

## GPU Support

For larger quantum simulations, use the GPU-enabled version:

```bash
docker run --gpus all ghcr.io/techfundoffice/quantum-qaoa-maxcut:gpu
```

The GPU version includes:
- `qiskit-aer-gpu` for GPU-accelerated quantum simulation
- CUDA support for numerical computations
- Optimized default parameters for larger problems

## Deployment on Salad

### Container Group Configuration

```json
{
  "name": "qaoa-maxcut-solver",
  "container": {
    "image": "ghcr.io/techfundoffice/quantum-qaoa-maxcut:latest",
    "resources": {
      "cpu": 2,
      "memory": 4096,
      "gpuClasses": ["rtx4090"] // Optional, for GPU version
    },
    "environmentVariables": {
      "GRAPH_TYPE": "random",
      "NUM_NODES": "8",
      "QAOA_DEPTH": "2",
      "MAX_ITERATIONS": "150"
    }
  },
  "replicas": 1,
  "restartPolicy": "never"
}
```

### Batch Processing

For processing multiple graphs, you can deploy multiple container instances with different configurations:

```bash
# Process different graph sizes in parallel
for nodes in 4 6 8 10; do
  salad container-groups create \
    --name "qaoa-nodes-$nodes" \
    --image ghcr.io/techfundoffice/quantum-qaoa-maxcut:latest \
    --env NUM_NODES=$nodes \
    --env QAOA_DEPTH=2 \
    --replicas 1
done
```

## Algorithm Details

### QAOA Implementation

The implementation uses the standard QAOA approach:

1. **Problem Encoding**: The Max-Cut problem is encoded as a cost Hamiltonian using Pauli-Z operators
2. **Parameterized Circuit**: A parameterized quantum circuit with alternating cost and mixing layers
3. **Classical Optimization**: COBYLA optimizer to find optimal circuit parameters
4. **Result Extraction**: Convert the optimal energy to cut value and extract solution

### Cost Hamiltonian

For the Max-Cut problem, the cost Hamiltonian is:

```
H_C = Σ_{(i,j) ∈ E} (1 - Z_i Z_j) / 2
```

Where the sum is over all edges (i,j) in the graph, and Z_i represents the Pauli-Z operator on qubit i.

### Performance Considerations

- **Circuit Depth**: Higher QAOA depth (p) generally provides better approximation but requires more quantum resources
- **Graph Size**: The number of qubits equals the number of graph vertices
- **Classical Optimization**: The number of parameters scales as 2p (p beta and p gamma parameters)

## Troubleshooting

### Common Issues

1. **Memory Issues**: For large graphs, increase container memory allocation
2. **IBM Runtime Errors**: Verify your IBM Quantum token and account access
3. **GPU Not Available**: Ensure NVIDIA Docker runtime is installed for GPU support

### Debugging

Enable verbose logging by setting:
```bash
export QISKIT_LOGGING_LEVEL=DEBUG
```

### Performance Tuning

- Start with small graphs (4-6 nodes) and low QAOA depth (p=1)
- Increase depth gradually for better approximation
- Use GPU version for graphs with >10 nodes
- Consider IBM Runtime for access to real quantum hardware

## References

- [QAOA Paper](https://arxiv.org/abs/1411.4028) - Original QAOA algorithm
- [Qiskit Documentation](https://qiskit.org/documentation/) - Qiskit quantum computing framework
- [Max-Cut Problem](https://en.wikipedia.org/wiki/Maximum_cut) - Problem definition and complexity

## License

This recipe is provided under the same license as the Salad Recipes repository.
