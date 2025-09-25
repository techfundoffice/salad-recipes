# QAOA Max-Cut Quantum Computing Container
# Base image with Python 3.11
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libblas-dev \
    liblapack-dev \
    gfortran \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY run_qaoa.py .
COPY utils.py .
COPY start.sh .

# Make start script executable
RUN chmod +x start.sh

# Create output directory
RUN mkdir -p /tmp/output

# Set environment variables with defaults
ENV GRAPH_TYPE=random
ENV NUM_NODES=4
ENV EDGE_PROB=0.6
ENV QAOA_DEPTH=1
ENV MAX_ITERATIONS=100
ENV USE_IBM_RUNTIME=false
ENV OUTPUT_FILE=/tmp/output/qaoa_result.json
ENV CUSTOM_EDGES=""

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import qiskit; print('Qiskit available')" || exit 1

# Expose port for potential web interface (future enhancement)
EXPOSE 8080

# Default command
CMD ["./start.sh"]
