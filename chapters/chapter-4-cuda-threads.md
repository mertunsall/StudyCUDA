# Chapter 4: CUDA Threads

CHAPTER
CUDA Threads
4
CHAPTER CONTENTS
4.1 CUDA Thread Organization.................................................................................. 59
4.2 Using blockIdx and threadIdx ................................................................... 64
4.3 Synchronization and Transparent Scalability ....................................................... 68
4.4 Thread Assignment............................................................................................. 70
4.5 Thread Scheduling and Latency Tolerance .......................................................... 71
4.6 Summary ........................................................................................................... 74
4.7 Exercises........................................................................................................... 74
INTRODUCTION
Fine-grained, data-parallel threads are the fundamental means of parallel
execution in CUDA. As we explained in Chapter 3, launching a CUDA
kernel function creates a grid of threads that all execute the kernel function.
That is, the kernel function specifies the C statements that are executed by
each individual thread created when the kernel is launched at runtime. This
chapter presents more details on the organization, resource assignment, and
scheduling of threads in a grid. A CUDA programmer who understands
these details is well equipped to write and to understand high-performance
CUDA applications.
4.1 CUDA THREAD ORGANIZATION
Because all threads in a grid execute the same kernel function, they rely on
unique coordinates to distinguish themselves from each other and to iden-
tify the appropriate portion of the data to process. These threads are
organized into a two-level hierarchy using unique coordinates—blockIdx
(for block index) and threadIdx (for thread index)—assigned to them by
the CUDA runtime system. The blockIdx and threadIdx appear as built-
in, preinitialized variables that can be accessed within kernel functions.
59


When a thread executes the kernel function, references to the blockIdx and
threadIdx variables return the coordinates of the thread. Additional built-in
variables, gridDim and blockDim, provide the dimension of the grid and the
dimension of each block respectively.
Figure 4.1 shows a simple example of CUDA thread organization. The
grid in this example consists of N thread blocks, each with a blockIdx.x
value that ranges from 0 to N – 1. Each block, in turn, consists of M threads,
each with a threadIdx.x value that ranges from 0 to M – 1. All blocks at
the grid level are organized as a one-dimensional (1D) array; all threads
within each block are also organized as a 1D array. Each grid has a total
of N*M threads.
The black box of each thread block in Figure 4.1 shows a fragment
of the kernel code. The code fragment uses the threadID ¼ blockIdx.x *
blockDim.x þ threadIdx to identify the part of the input data to read from
and the part of the output data structure to write to. Thread 3 of Block 0 has
a threadID value of 0*M þ 3 ¼ 3. Thread 3 of Block 5 has a threadID
value of 5*M þ 3.
Assume a grid has 128 blocks (N ¼ 128) and each block has 32 threads
(M ¼ 32). In this example, access to blockDim in the kernel returns 32.
There are a total of 128*32 ¼ 4096 threads in the grid. Thread 3 of Block
0 has a threaded value of 0*32 þ 3 ¼ 3. Thread 3 of Block 5 has a
threaded value of 5*32 þ 3 ¼ 163. Thread 15 of Block 102 has a threaded
value of 3279. The reader should verify that every one of the 4096 threads
has its own unique threaded value. In Figure 4.1, the kernel code uses
threadID variable to index into the input[]and the output[]arrays. If
we assume that both arrays are declared with 4096 elements, then each
thread will take one of the input elements and produce one of the output
elements.
In general, a grid is organized as a 2D array of blocks. Each block is
organized into a 3D array of threads. The exact organization of a grid is
determined by the execution configuration provided at kernel launch. The
first parameter of the execution configuration specifies the dimensions of
the grid in terms of number of blocks. The second specifies the dimensions
of each block in terms of number of threads. Each such parameter is a dim3
type, which is essentially a C struct with three unsigned integer fields: x,
y, and z. Because grids are 2D arrays of block dimensions, the third field of
the grid dimension parameter is ignored; it should be set to 1 for clarity.
The following host code can be used to launch the kernel whose organiza-
tion is shown in Figure 4.1:
60
CHAPTER 4 CUDA Threads


int threadID = blockIdx.x *
blockDim.x + threadIdx.x;
…
float x = input[threadID];
float y = func(x);
output[threadID] = y;
…
threadIdx.x
Thread block 0
…
Thread block 1
Thread block N - 1
int threadID
= blockIdx.x *
blockDim.x
+ threadIdx.x;
…
float x = input[threadID];
float y = func(x);
output[threadID] = y;
…
int threadID = blockIdx.x * 
blockDim.x + threadIdx.x;
…
float x = input[threadID];
float y = func(x);
output[threadID] = y;
…
… M-1
M-1
M-1
4
3
2
1
0
5
…
4
3
2
1
0
5
…
4
3
2
1
0
5
FIGURE 4.1
Overview of CUDA thread organization.
61
4.1 CUDA Thread Organization


dim3 dimGrid(128, 1, 1);
dim3 dimBlock(32, 1, 1);
KernelFunction<<<dimGrid, dimBlock>>>(. . .);
The first two statements initialize the execution configuration para-
meters. Because the grid and the blocks are 1D arrays, only the first dimen-
sion of dimBlock and dimGrid are used. The other dimensions are set to 1.
The third statement is the actual kernel launch. The execution configuration
parameters are between <<< and >>>. Note that scalar values can also
be used for the execution configuration parameters if a grid or block has
only one dimension; for example, the same grid can be launched with one
statement:
KernelFunction<<<128, 32>>>(. . .);
The values of gridDim.x and gridDim.y can range from 1 to 65,535.
The values of gridDim.x and gridDim.y can be calculated based on other
variables at kernel launch time. Once a kernel is launched, its dimensions
cannot change. All threads in a block share the same blockIdx value.
The blockIdx.x value ranges between 0 and gridDim.x  1, and the
blockIdx.y value between 0 and gridDim.y 1.
Figure 4.2 shows a small 2D grid that is launched with the following
host code:
dim3 dimGrid(2, 2, 1);
dim3 dimBlock(4, 2, 2);
KernelFunction<<<dimGrid, dimBlock>>>(. . .);
The grid consists of four blocks organized into a 22 array. Each block
in Figure 4.2 is labeled with (blockIdx.x, blockIdx.y); for example,
Block(1,0) has blockIdx.x ¼ 1 and blockIdx.y ¼ 0.
In general, blocks are organized into 3D arrays of threads. All blocks in
a grid have the same dimensions. Each threadIdx consists of three compo-
nents: the x coordinate threadIdx.x, the y coordinate threadIdx.y, and
the z coordinate threadIdx.z. The number of threads in each dimension
of a block is specified by the second execution configuration parameter
given at the kernel launch. With the kernel, this configuration parameter
can be accessed as a predefined struct variable, blockDim. The total size
of a block is limited to 512 threads, with flexibility in distributing these ele-
ments into the three dimensions as long as the total number of threads does
not exceed 512. For example, (512, 1, 1), (8, 16, 2), and (16, 16, 2) are all
allowable blockDim values, but (32, 32, 1) is not allowable because the total
number of threads would be 1024.
62
CHAPTER 4 CUDA Threads


Figure 4.2 also illustrates the organization of threads within a block.
In this example, each block is organized into 422 arrays of threads.
Because all blocks within a grid have the same dimensions, we only
need to show one of them. Figure 4.2 expands block (1, 1) to show its 16
threads; for example, thread (2, 1, 0) has threadIdx.x ¼ 2, threadIdx.y
¼ 1, and threadIdx.z ¼ 0. Note that, in this example, we have 4 blocks
of 16 threads each, with a grand total of 64 threads in the grid. We have
used these small numbers to keep the illustration simple. Typical CUDA
grids contain thousands to millions of threads.
Host
Device
Grid 1
Kernel
1
Block
(0, 0)
Block
(1, 0)
Grid 2
Block (1, 1)
(0,0,1)
(1,0,1)
(2,0,1)
(3,0,1)
Kernel
2
Block
(0, 1)
Block
(1, 1)
Thread
(0,0,0)
Thread
(1,0,0)
Thread
(2,0,0)
Thread
(3,0,0)
Thread
(0,1,0)
Thread
(1,1,0)
Thread
(2,1,0)
Thread
(3,1,0)
FIGURE 4.2
A multidimensional example of CUDA grid organization.
63
4.1 CUDA Thread Organization


4.2 USING blockIdx AND threadIdx
From the programmer’s point of view, the main functionality of blockIdx
and threadIdx variables is to provide threads with a means to distinguish
among themselves when executing the same kernel. One common usage
for threadIdx and blockIdx is to determine the area of data that a thread
is to work on. This was illustrated by the simple matrix multiplication
code in Figure 3.11, where the dot product loop uses threadIdx.x
and threadIdx.y to identify the row of Md and column of Nd to work
on. We will now cover more sophisticated usage of these variables.
One limitation of the simple code in Figure 3.11 is that it can only han-
dle matrices of up to 16 elements in each dimension. This limitation comes
from the fact that the kernel function does not use blockIdx. As a result,
we are limited to using only one block of threads. Even if we used more
blocks, threads from different blocks would end up calculating the same
Pd element if they have the same threadIdx value. Recall that each block
can have up to 512 threads. With each thread calculating one element of
Pd, we can calculate up to 512 Pd elements with the code. For square
matrices, we are limited to 1616 because 3232 requires more than 512
threads per block.
In order to accommodate larger matrices, we need to use multiple thread
blocks. Figure 4.3 shows the basic idea of such an approach. Conceptually,
we break Pd into square tiles. All the Pd elements of a tile are computed by
a block of threads. By keeping the dimensions of these Pd tiles small, we
keep the total number of threads in each block under 512, the maximal allow-
able block size. In Figure 4.3, for simplicity, we abbreviate threadIdx.x and
threadIdx.y as
tx and
ty. Similarly, we abbreviate
blockIdx.x
and blockIdx.y as bx and by.
Each thread still calculates one Pd element. The difference is that it
must use its blockIdx values to identify the tile that contains its element
before it uses its threadIdx values to identify its element inside the tile.
That is, each thread now uses both threadIdx and blockIdx to identify
the Pd element to work on. This is portrayed in Figure 4.3, where the bx,
by, tx, and ty values of threads calculating the Pd elements are marked
in both x and y dimensions. All threads calculating the Pd elements within
a tile have the same blockIdx values.
Assume that the dimensions of a block are square and are specified by
the variable TILE_WIDTH. Each dimension of Pd is now divided into sec-
tions of TILE_WIDTH elements each, as shown on the left and top edges of
Figure 4.3. Each block handles such a section. Thus, a thread can find the
64
CHAPTER 4 CUDA Threads


x index of its Pd element as (bx*TILE_WIDTH þ tx) and the y index as
(by*TILE_WIDTH þ ty). That is, thread (tx, ty) in block (bx, by) is to use
row (by*TILE_WIDTH þ ty) of Md and column (bx*TILE_WIDTH þ tx) of
Nd to calculate the Pd element at column (bx*TILE_WIDTH þ tx) and row
(by*TILE_WIDTH þ ty).
Figure 4.4 shows a small example of using multiple blocks to calculate
Pd. For simplicity, we use a very small TILE_WIDTH value (2) so we can fit
the entire example in one picture. The Pd matrix is now divided into 4 tiles.
Each dimension of Pd is now divided into sections of 2 elements. Each
block needs to calculate 4 Pd elements. We can do so by creating blocks
that are organized into 22 arrays of threads, with each thread calculating
bx
tx
0
1
2
Nd
0 1
TILE_WIDTH-1
2
WIDTH
Md
Pd
0
0
TILE_WIDTH
by
ty
2
1
TILE_WIDTH-1
1
TILE_WIDTHE
WIDTH
3
WIDTH
WIDTH
2
Pdsub
FIGURE 4.3
Matrix multiplication using multiple blocks by tiling Pd.
65
4.2 Using blockIdx and threadIdx


one Pd element. In the example, thread (0, 0) of block (0, 0) calculates
Pd0,0, whereas thread (0, 0) of block (1, 0) calculates Pd2,0. It is easy to
verify that one can identify the Pd element calculated by thread (0, 0)
of block (1, 0) with the formula given above: Pd[bx* TILE_WIDTH þ tx]
[by* TILE_WIDTH þ ty] ¼ Pd[1*2 þ 0][0*2 þ 0] ¼ Pd[2][0]. The reader
should work through the index derivation for as many threads as it takes to
become comfortable with the concept.
Once we have identified the indices for the Pd element to be calculated by
a thread, we also have identified the row (y) index of Md and the column (x)
index of Nd for input values. As shown in Figure 4.3, the row index of Md
used by thread (tx, ty) of block (bx, by) is (by*TILE_WIDTH þ ty). The col-
umn index of Nd used by the same thread is (bx*TILE_WIDTH þ tx). We are
now ready to revise the kernel of Figure 3.11 into a version that uses multiple
blocks to calculate Pd.
Figure 4.5 illustrates the multiplication actions in each thread block. For
the small matrix multiplication, threads in block (0, 0) produce four dot
products: Thread (0, 0) generates Pd0,0 by calculating the dot product of
row 0 of Md and column 0 of Nd. Thread (1, 0) generates Pd1,0 by calcu-
lating the dot product of row 0 of Md and column 1 of Nd. The arrows of
Pd0,0, Pd1,0, Pd0,1, and Pd1,1 shows the row and column used for generat-
ing their result value.
Figure 4.6 shows a revised matrix multiplication kernel function that
uses multiple blocks. In Figure 4.6, each thread uses its blockIdx and
threadIdx values to identify the row index (Row) and the column index
Block(0,0)
Block(0,1)
Block(1,1)
Block(1,0)
Pd0,0
Pd0,1
Pd0,2
Pd0,3
Pd1,0
Pd1,1
Pd1,2
Pd1,3
Pd2,0
Pd2,1
Pd2,2
Pd2,3
Pd3,0
Pd3,1
Pd3,2
Pd3,3
TILE_WIDTH = 2
FIGURE 4.4
A simplified example of using multiple blocks to calculate Pd.
66
CHAPTER 4 CUDA Threads


(Col) of the Pd element that it is responsible for. It then performs a dot
product on the row of Md and column of Nd to generate the value of the
Pd element. It eventually writes the Pd value to the appropriate global
memory location. Note that this kernel can handle matrices of up to 16 
65,535 elements in each dimension. In the situation where matrices larger
than this new limit are to be multiplied, one can divide the Pd matrix into
submatrices of a size permitted by the kernel. Each submatrix would still be
Nd1,1
Nd1,0
Nd0,0
Nd0,1
Nd0,3Nd1,3
Nd1,2
Nd0,2
Pd1,0
Md0,0Md1,0Md2,0
Pd0,0
Pd2,0 Pd3,0
Md1,1
Md0,1
Md2,1
Pd0,1 Pd1,1
Pd0,2
Pd2,2 Pd3,2
Pd1,2
Pd3,1
Pd2,1
Pd0,3
Pd2,3 Pd3,3
Pd1,3
Md3,0
Md3,1
FIGURE 4.5
Matrix multiplication actions of one thread block.
FIGURE 4.6
Revised matrix multiplication kernel using multiple blocks.
67
4.2 Using blockIdx and threadIdx


processed by an ample number of blocks (65,535  65,535). All of these
blocks can run in parallel with each other and will fully utilize parallel
execution resources of any processors in the foreseeable future.
Figure 4.7 shows the revised host code to be used in the MatrixMultipli-
cation() stub function to launch the revised kernel. Note that the dimGrid
now receives the value of Width/TILE_WIDTH for both the x dimension and
the y dimension. The revised code now launches the MatrixMulKernel()
with multiple blocks. Note that the code treats the Md, Nd, and Pd arrays as
1D array with row major layout. The calculation of the indices used to access
Md, Nd, and Pd is the same as that in Section 3.3.
4.3 SYNCHRONIZATION AND TRANSPARENT SCALABILITY
CUDA allows threads in the same block to coordinate their activities using
a barrier synchronization function, __syncthreads(). When a kernel
function calls __syncthreads(), the thread that executes the function call
will be held at the calling location until every thread in the block reaches
the location. This ensures that all threads in a block have completed a phase
of their execution of the kernel before any moves on to the next phase. We
will discuss an important use of __syncthreads() in Chapter 5.
Barrier synchronization is a simple and popular method of coordinating par-
allel activities. In real life, we often use barrier synchronization to coordinate
parallel activities of multiple persons; for example, assume that four friends
go to a shopping mall in a car. They can all go to different stores to buy their
own clothes. This is a parallel activity and is much more efficient than if they
all remain as a group and sequentially visit the stores to shop for their clothes.
However, barrier synchronization is needed before they leave the mall. They
have to wait until all four friends have returned to the car before they can leave.
Without barrier synchronization, one or more persons could be left at the mall
when the car leaves, which could seriously damage their friendship!
FIGURE 4.7
Revised host code for launching the revised kernel.
68
CHAPTER 4 CUDA Threads


In CUDA, a __syncthreads() statement must be executed by all
threads in a block. When a __syncthreads() statement is placed in an if
statement, either all threads in a block execute the path that includes
the __syncthreads() or none of them does. For an if–then–else statement,
if each path has a __syncthreads() statement, then either all threads in a
block execute the __syncthreads() on the then path or all of them execute
the else path. The two __syncthreads() are different barrier synchroniza-
tion points. If a thread in a block executes the then path and another exe-
cutes the else path, then they would be waiting at different barrier
synchronization points. They would end up waiting for each other forever.
The ability to synchronize also imposes execution constraints on threads
within a block. These threads should execute in close time proximity with
each other to avoid excessively long waiting times. CUDA runtime systems
satisfy this constraint by assigning execution resources to all threads in a
block as a unit; that is, when a thread of a block is assigned to an execution
resource, all other threads in the same block are also assigned to the same
resource. This ensures the time proximity of all threads in a block and
prevents excessive waiting time during barrier synchronization.
This leads us to a major tradeoff in the design of CUDA barrier syn-
chronization. By not allowing threads in different blocks to perform barrier
synchronization with each other, the CUDA runtime system can execute
blocks in any order relative to each other because none of them must wait
for each other. This flexibility enables scalable implementations as shown
in Figure 4.8. In a low-cost implementation with only a few execution
resources, one can execute a small number of blocks at the same time
Device
Kernel grid
Device
Block 0
Block 1
Block 0
Block 1
Block 2
Block 3
Block 4
Block 5
Block 6
Block 7
Block 0
Block 1
Block 2
Block 3
time
Block 4
Block 5
Block 4
Block 5
Block 6
Block 7
Each block can execute in any order relative to
other blocks.
Block 7
Block 6
Block 2
Block 3
FIGURE 4.8
Transparent scalability for CUDA programs allowed by the lack of synchronization
constraints between blocks.
69
4.3 Synchronization and Transparent Scalability


(shown as executing two blocks a time on the left-hand side of Figure 4.8).
In a high-end implementation with more execution resources, one can exe-
cute a large number of blocks at the same time (shown as executing four
blocks at a time on the right-hand side of Figure 4.8). The ability to execute
the same application code at a wide range of speeds allows the production
of a wide range of implementations according to the cost, power, and per-
formance requirements of particular market segments. A mobile processor,
for example, may execute an application slowly but at extremely low power
consumption, and a desktop processor may execute the same application
at a higher speed while consuming more power. Both execute exactly
the same application program with no change to the code. The ability to
execute the same application code on hardware with different numbers
of execution resources is referred to as transparent scalability, which
reduces the burden on application developers and improves the usability
of applications.
4.4 THREAD ASSIGNMENT
Once a kernel is launched, the CUDA runtime system generates the
corresponding grid of threads. These threads are assigned to execution
resources on a block-by-block basis. In the current generation of hardware,
the execution resources are organized into streaming multiprocessors
(SMs); for example, the NVIDIA GT200 implementation has 30 stream-
ing multiprocessors, 2 of which are shown in Figure 4.9. Up to 8 blocks
can be assigned to each SM in the GT200 design as long as there are
enough resources to satisfy the needs of all of the blocks. In situations with
an insufficient amount of any one or more types of resources needed for the
simultaneous execution of 8 blocks, the CUDA runtime automatically
reduces the number of blocks assigned to each SM until the resource usage
is under the limit. With 30 SMs in the GT200 processor, up to 240 blocks
can be simultaneously assigned to them. Most grids contain many more
than 240 blocks. The runtime system maintains a list of blocks that need
to execute and assigns new blocks to SMs as they complete the execution
of blocks previously assigned to them.
Figure 4.9 shows an example in which three thread blocks are assigned to
each SM. One of the SM resource limitations is the number of threads that
can be simultaneously tracked and scheduled. Hardware resources are required
for SMs to maintain the thread, block IDs, and track their execution status. In
the GT200 design, up to 1024 threads can be assigned to each SM. This could
70
CHAPTER 4 CUDA Threads


be in the form of 4 blocks of 256 threads each, 8 blocks of 128 threads each,
etc. It should be obvious that 16 blocks of 64 threads each is not possible, as
each SM can only accommodate up to 8 blocks. Because the GT200 has 30
SMs, up to 30,720 threads can be simultaneously residing in the SMs for exe-
cution. The number of threads that can be assigned to each SM increased
from the G80 to the GT200. Each SM in G80 can accommodate 768 threads,
and, because the G80 has 16 SMs, up to 12,288 threads can be simultaneously
residing in the SMs for execution. The transparent scalability of CUDA
allows the same application code to run unchanged on G80 and GT200.
4.5 THREAD SCHEDULING AND LATENCY TOLERANCE
Thread scheduling is strictly an implementation concept and thus must be
discussed in the context of specific hardware implementations. In the
GT200 implementation, once a block is assigned to a streaming multipro-
cessor, it is further divided into 32-thread units called warps. The size of
warps is implementation specific. In fact, warps are not part of the CUDA
specification; however, knowledge of warps can be helpful in understanding
and optimizing the performance of CUDA applications on particular genera-
tions of CUDA devices. The warp is the unit of thread scheduling in SMs.
SP
SP
MT
IU
IU
MT
t0 t1 t2 … tm
t0 t1 t2 … tm
Blocks
Shared
Memory
Shared
Memory
Blocks
SM 1
SM 0
FIGURE 4.9
Thread block assignment to streaming multiprocessors (SMs).
71
4.5 Thread Scheduling and Latency Tolerance


Figure 4.10 shows the division of blocks into warps in the GT200. Each
warp consists of 32 threads of consecutive threadIdx values: Threads
0 through 31 form the first warp, threads 32 through 63 the second warp,
and so on. In this example, three blocks (Block 1, Block 2, and Block 3)
are all assigned to an SM. Each of the three blocks is further divided into
warps for scheduling purposes.
We can calculate the number of warps that reside in an SM for a given
block size and a given number of blocks assigned to each SM. In Fig-
ure 4.10, for example, if each block has 256 threads, then we can determine
that each block has 256/32 or 8 warps. With 3 blocks in each SM, we have
8  3 ¼ 24 warps in each SM. This is, in fact, the maximal number of warps
that can reside in each SM in the G80, as there can be no more than 768
threads in each SM, which amounts to 768/32 ¼ 24 warps. This number
increases to 32 warps per SM for the GT200.
Block 1 Warps
•   •   •
•   •   •
•   •   •
Block 2 Warps
Block 3 Warps
Instruction L1
Streaming multiprocessor
Instruction fetch/dispatch
Shared memory
SFU
SFU
SP
SP
SP
SP
SP
SP
SP
SP
t0 t1 t2
t31
...
t0 t1 t2
t31
...
t0 t1 t2
t31
...
FIGURE 4.10
Blocks partitioned into warps for thread scheduling.
72
CHAPTER 4 CUDA Threads


A legitimate question is why do we need to have so many warps in an
SM if there are only 8 SPs in an SM? The answer is that this is how CUDA
processors efficiently execute long-latency operations such as global mem-
ory accesses. When an instruction executed by the threads in a warp must
wait for the result of a previously initiated long-latency operation, the warp
is not selected for execution. Another resident warp that is no longer wait-
ing for results is selected for execution. If more than one warp is ready for
execution, a priority mechanism is used to select one for execution. This
mechanism of filling the latency of expensive operations with work from
other threads is often referred to as latency hiding.
Note that warp scheduling is also used for tolerating other types of long-
latency operations such as pipelined floating-point arithmetic and branch
instructions. With enough warps around, the hardware will likely find a
warp to execute at any point in time, thus making full use of the execution
hardware in spite of these long-latency operations. The selection of ready
warps for execution does not introduce any idle time into the execution
timeline, which is referred to as zero-overhead thread scheduling. With
warp scheduling, the long waiting time of warp instructions is hidden by
executing instructions from other warps. This ability to tolerate long-
latency operations is the main reason why graphics processing units (GPUs)
do not dedicate nearly as much chip area to cache memories and branch
prediction mechanisms as central processing units (CPUs) do. As a result,
GPUs can dedicate more of their chip area to floating-point execution
resources.
We are now ready to do a simple exercise.1 For matrix multiplication,
should we use 88, 1616, or 3232 thread blocks for the GT200? To
answer the question, we can analyze the pros and cons of each choice. If
we use 88 blocks, each block would have only 64 threads, and we will
need 1024/64 ¼ 12 blocks to fully occupy an SM; however, because we
are limited to 8 blocks in each SM, we will end up with only 64  8 ¼
512 threads in each SM. This means that the SM execution resources will
likely be underutilized because there will be fewer warps to schedule
around long-latency operations.
1Note that this is an overly simplified exercise. As we will explain in Chapter 5, the usage
of other resources such as registers and shared memory must also be considered when
determining the most appropriate block dimensions. This exercise highlights the interac-
tions between the limit on the number of thread blocks and the limit on the number of
threads that can be assigned to each SM.
73
4.5 Thread Scheduling and Latency Tolerance


The 1616 blocks give 256 threads per block. This means that each SM
can take 1024/256 ¼ 4 blocks. This is within the 8-block limitation. This is
a good configuration because we will have full thread capacity in each SM
and the maximal number of warps for scheduling around the long-latency
operations. The 3232 blocks exceed the limitation of up to 512 threads
per block.
4.6 SUMMARY
The kernel execution configuration defines the dimensions of a grid and its
blocks. Unique coordinates in blockIdx and threadIdx variables allow
threads of a grid to identify themselves and their domains. It is the pro-
grammer’s responsibility to use these variables in kernel functions so the
threads can properly identify the portion of the data to process. This model
of programming compels the programmer to organize threads and their data
into hierarchical and multidimensional organizations.
Once a grid is launched, its blocks are assigned to streaming multipro-
cessors in arbitrary order, resulting in transparent scalability of CUDA
applications. The transparent scalability comes with the limitation that
threads in different blocks cannot synchronize with each other. The only
safe way for threads in different blocks to synchronize with each other
is to terminate the kernel and start a new kernel for the activities after the
synchronization point.
Threads are assigned to SMs for execution on a block-by-block basis.
For GT200 processors, each SM can accommodate up to 8 blocks or 1024
threads, whichever becomes a limitation first. Once a block is assigned to
an SM, it is further partitioned into warps. At any time, the SM executes only
a subset of its resident warps for execution. This allows the other warps to wait
for long-latency operations without slowing down the overall execution
throughput of the massive number of execution units.
4.7 EXERCISES
4.1
A student mentioned that he was able to multiply two 10241024
matrices using a tiled matrix multiplication code with 1024 thread
blocks on the G80. He further mentioned that each thread in a thread
block calculates one element of the result matrix. What would be your
reaction and why?
74
CHAPTER 4 CUDA Threads


4.2
The following kernel is executed on a large matrix, which is tiled into
submatrices. To manipulate tiles, a new CUDA programmer has
written the following device kernel to transpose each tile in the
matrix. The tiles are of size BLOCK_SIZE by BLOCK_SIZE, and each of
the dimensions of matrix A is known to be a multiple of BLOCK_SIZE.
The kernel invocation and code are shown below. BLOCK_SIZE is
known at compile time but could be set anywhere from 1 to 20.
dim3 blockDim(BLOCK_SIZE,BLOCK_SIZE);
dim3 gridDim(A_width/blockDim.x,A_height/blockDim.y);
BlockTranspose<<<gridDim, blockDim>>>(A, A_width, A_height);
__global__ void
BlockTranspose(float* A_elements, int A_width, int A_height)
{
__shared__ float blockA[BLOCK_SIZE][BLOCK_SIZE];
int baseIdx ¼ blockIdx.x * BLOCK_SIZE þ threadIdx.x;
baseIdx þ¼ (blockIdx.y * BLOCK_SIZE þ threadIdx.y) * A_width;
blockA[threadIdx.y][threadIdx.x] ¼ A_elements[baseIdx];
A_elements[baseIdx] ¼ blockA[threadIdx.x][threadIdx.y];
}
Out of the possible range of values for BLOCK_SIZE, for what values of
BLOCK_SIZE will this kernel function correctly when executing on the
device?
4.3
If the code does not execute correctly for all BLOCK_SIZE values,
suggest a fix to the code to make it work for all BLOCK_SIZE values.
75
4.7 Exercises


This page intentionally left blank
