#!/bin/bash

# QAOA Max-Cut Container Startup Script

echo "Starting QAOA Max-Cut Quantum Computing Container"
echo "================================================="

# Print configuration
echo "Configuration:"
echo "  Graph Type: $GRAPH_TYPE"
echo "  Number of Nodes: $NUM_NODES"
echo "  Edge Probability: $EDGE_PROB"
echo "  QAOA Depth: $QAOA_DEPTH"
echo "  Max Iterations: $MAX_ITERATIONS"
echo "  Use IBM Runtime: $USE_IBM_RUNTIME"
echo "  Output File: $OUTPUT_FILE"

if [ ! -z "$CUSTOM_EDGES" ]; then
    echo "  Custom Edges: $CUSTOM_EDGES"
fi

echo ""

# Check if IBM Runtime credentials are provided
if [ "$USE_IBM_RUNTIME" = "true" ]; then
    if [ -z "$QISKIT_IBM_TOKEN" ]; then
        echo "Warning: USE_IBM_RUNTIME is true but QISKIT_IBM_TOKEN is not set"
        echo "Falling back to local simulation"
        export USE_IBM_RUNTIME=false
    else
        echo "IBM Runtime enabled with provided token"
    fi
fi

# Check GPU availability if using GPU image
if [ ! -z "$USE_GPU" ] && [ "$USE_GPU" = "true" ]; then
    echo "Checking GPU availability..."
    nvidia-smi || echo "Warning: GPU not available, falling back to CPU"
fi

# Create output directory if it doesn't exist
mkdir -p "$(dirname "$OUTPUT_FILE")"

# Run the QAOA algorithm
echo "Starting QAOA Max-Cut computation..."
echo ""

python run_qaoa.py

# Check if execution was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "QAOA computation completed successfully!"
    
    # Display results if output file exists
    if [ -f "$OUTPUT_FILE" ]; then
        echo "Results saved to: $OUTPUT_FILE"
        echo ""
        echo "Results summary:"
        echo "----------------"
        
        # Extract key results using jq if available, otherwise use python
        if command -v jq &> /dev/null; then
            echo "Cut Value: $(jq -r '.cut_value' "$OUTPUT_FILE")"
            echo "Energy: $(jq -r '.energy' "$OUTPUT_FILE")"
            echo "Qubits: $(jq -r '.num_qubits' "$OUTPUT_FILE")"
            echo "Edges: $(jq -r '.num_edges' "$OUTPUT_FILE")"
            echo "Function Evaluations: $(jq -r '.function_evaluations' "$OUTPUT_FILE")"
        else
            python -c "
import json
with open('$OUTPUT_FILE', 'r') as f:
    data = json.load(f)
print(f\"Cut Value: {data.get('cut_value', 'N/A')}\")
print(f\"Energy: {data.get('energy', 'N/A')}\")
print(f\"Qubits: {data.get('num_qubits', 'N/A')}\")
print(f\"Edges: {data.get('num_edges', 'N/A')}\")
print(f\"Function Evaluations: {data.get('function_evaluations', 'N/A')}\")
"
        fi
    fi
    
    echo ""
    echo "Container execution completed successfully."
else
    echo ""
    echo "Error: QAOA computation failed!"
    exit 1
fi

# Keep container running if in interactive mode
if [ "$INTERACTIVE_MODE" = "true" ]; then
    echo ""
    echo "Interactive mode enabled. Container will remain running."
    echo "Connect to the container to explore results or run additional computations."
    
    # Start a simple HTTP server to serve results (optional)
    if [ "$SERVE_RESULTS" = "true" ]; then
        echo "Starting HTTP server on port 8080 to serve results..."
        cd "$(dirname "$OUTPUT_FILE")"
        python -m http.server 8080
    else
        # Just keep the container alive
        tail -f /dev/null
    fi
fi
