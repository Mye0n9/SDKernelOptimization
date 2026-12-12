Hi all,

 

Below is a list of half-term class project ideas.

 

These are only suggestions—you are welcome to propose your own topic. However, these examples should give you a sense of the direction and scope expected for your project. You may either:

- Add details and extensions to the high-level ideas listed below, or

- Start from one of the reference papers, reproduce its results (if code or data is available), and improve upon it.

 

1. Roofline Performance Modeling for CUDA Kernels

- Profile a chosen CUDA kernel using Nsight Compute and build a Roofline model.

- Quantify how various optimizations (loop unrolling, tiling, caching, shared-memory staging, instruction reordering, etc.) affect the kernel’s operational intensity and position on the Roofline plot.

References:

https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9624-performance-analysis-of-gpu-accelerated-applications-using-the-roofline-model.pdf

https://www.vldb.org/pvldb/vol17/p441-cao.pdf

https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9059264

 

2. Pipeline parallelism with multiple GPUs 

- Partition a computation (e.g., a CNN or Transformer model) across multiple GPUs. 

- Implement asynchronous data transfers and stream-level concurrency to overlap computation and communication 

References:

https://arxiv.org/abs/1806.03377

https://dl.acm.org/doi/pdf/10.14778/3725688.3725718

https://dl.acm.org/doi/10.1145/3620666.3651359

 

3. Multi-GPU stencil computation 

- Implement a 2D or 3D stencil computation using a single GPU or multiple GPUs. 

- Measure scaling and latency-hiding efficiency. 

References:

https://developer.download.nvidia.com/CUDA/CUDA_Zone/papers/gpu_3dfd_rev.pdf

https://dl.acm.org/doi/abs/10.1145/2304576.2304619

https://ieeexplore.ieee.org/document/10793164

 

4. GPU-based graph processing

- Implement a distributed BFS or PageRank on GPUs

- Evaluate scalability, load balancing, and memory access efficiency.

References:

https://www.vldb.org/pvldb/vol11/p297-jia.pdf

https://dl.acm.org/doi/full/10.1145/3744904

https://vldb.org/pvldb/vol13/p15-shi.pdf

 

5. Particle simulation (N-body problem) 

- Implement a CUDA-based particle interaction simulation. 

- Explore different algorithms: Barnes-Hut approximation or uniform grid binning.

- Compare performance on single vs. multiple GPUs.

References:

https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda

https://dl.acm.org/doi/10.1145/3330345.3330348

 

6. CUDA+CPU hybrid acceleration 

- Implement a workload that splits tasks between CPU threads and GPU kernels 

- Profile compute overlap and design a hybrid scheduling algorithm for optimal throughput. 

References: 

https://dl.acm.org/doi/10.1145/3329785.3329926

https://arxiv.org/html/2506.03296v2

https://arxiv.org/abs/2008.05718

https://ieeexplore.ieee.org/document/6031578

 

7. Sparse matrix-vector multiplication (SpMV) optimization

- Implement different SpMV strategies (CSR, ELL, COO) and compare their performance 

- Explore shared memory buffering and warp-level load balancing. 

References:

https://dl.acm.org/doi/10.1145/3676847

https://ieeexplore.ieee.org/document/8577693

https://www.vldb.org/pvldb/vol4/p231-yang.pdf

 

8. Multi-stream overlap optimization

- Investigate how multiple CUDA streams can be used to hide data transfer latency.

- Develop a benchmark that varies the degree of overlap and measures efficiency.

References:

https://arxiv.org/html/2501.05938v1

https://arxiv.org/html/2504.19519v1

 

9. Unified memory optimization

- Compare performance and page migration overheads between Unified Memory and manual cudaMemcpy() for a real workload (e.g., CNN models). 

- Devise mechanisms to improve unified memory performance. 

 

10. GPU-accelerated DataFrame Operations (cuDF/RAPIDS)

- Implement a subset of Pandas-like operations (groupby, join, aggregation) using CUDA or the RAPIDS cuDF library.

- Compare throughput with CPU-based Pandas on large datasets.

- Identify GPU bottlenecks and implement optimizations to improve efficiency.

References: 

https://github.com/rapidsai/cudf

https://www.vldb.org/pvldb/vol17/p441-cao.pdf

 

11. GPU-accelerated clustering or graph analytics in cuGraph

- Use RAPIDS cuGraph or implement GPU graph algorithms for community detection or connected components.

References:

https://github.com/rapidsai/cugraph

 

12. Parallel k-means clustering 

- Implement k-means clustering on GPU using multiple optimizations strategies (e.g., shared-memory staging of centroids, warp-level reduction) 

- Compare against scikit-learn and cuML implementations.

References:

https://github.com/rapidsai/cuml

https://ieeexplore.ieee.org/document/10763758/

https://dl.acm.org/doi/10.1145/3710848.3710887

 

13. Multi-GPU collective communication with NCCL

- Extend an existing single-node GPU kernel to a multi-node version using NCCL. 

- Measure latency and bandwidth under different input data sizes, GPU counts, and communication primitive types. 

- Try communication/communication overlap using CUDA streams.

References:

https://github.com/NVIDIA/nccl (외부 사이트로 연결합니다.)

https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html (외부 사이트로 연결합니다.)

https://dl.acm.org/doi/10.1145/3712285.3759774 (외부 사이트로 연결합니다.)

 

14. FP32 or FP64 emulation using Tensor Cores 

- Study how Tensor Cores can accelerate computations that are normally performed in FP32 or FP64

- Apply existing emulation methods to a small scientific computing or ML workload, such as linear solvers, convolution, attention, or batched GEMM. 

- Evaluate both performance and numerical accuracy 

References:

https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/ (외부 사이트로 연결합니다.)

https://arxiv.org/abs/2203.03341 (외부 사이트로 연결합니다.)

https://pmc.ncbi.nlm.nih.gov/articles/PMC7295351 (외부 사이트로 연결합니다.)

 

Thanks,

Hyojin