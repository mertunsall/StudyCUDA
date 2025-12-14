# Chapter 5: CUDA Memories

CHAPTER
CUDA Memories
5
CHAPTER CONTENTS
5.1 Importance of Memory Access Efficiency ............................................................ 78
5.2 CUDA Device Memory Types ............................................................................... 79
5.3 A Strategy for Reducing Global Memory Traffic.................................................... 83
5.4 Memory as a Limiting Factor to Parallelism......................................................... 90
5.5 Summary ........................................................................................................... 92
5.6 Exercises........................................................................................................... 93
INTRODUCTION
So far, we have learned to write a CUDA kernel function that is executed
by a massive number of threads. The data to be processed by these threads
are first transferred from the host memory to the device global memory.
The threads then access their portion of the data from the global memory
using their block IDs and thread IDs. We have also learned more details
of the assignment and scheduling of threads for execution. Although this
is a very good start, these simple CUDA kernels will likely achieve only
a small fraction of the potential speed of the underlying hardware. The poor
performance is due to the fact that global memory, which is typically
implemented with dynamic random access memory (DRAM), tends to have
long access latencies (hundreds of clock cycles) and finite access band-
width. Although having many threads available for execution can theo-
retically tolerate long memory access latencies, one can easily run into a
situation where traffic congestion in the global memory access paths pre-
vents all but a few threads from making progress, thus rendering some
of the streaming multiprocessors (SMs) idle. In order to circumvent such
congestion, CUDA provides a number of additional methods for accessing
memory that can remove the majority of data requests to the global
memory. In this chapter, you will learn to use these memories to boost
the execution efficiency of CUDA kernels.
77


5.1 IMPORTANCE OF MEMORY ACCESS EFFICIENCY
We can illustrate the effect of memory access efficiency by calculating the
expected performance level of the matrix multiplication kernel code shown
in Figure 4.6, replicated here in Figure 5.1. The most important part of the
kernel in terms of execution time is the for loop that performs dot product
calculations. In every iteration of this loop, two global memory accesses are
performed for one floating-point multiplication and one floating-point addi-
tion. Thus, the ratio of floating-point calculation to the global memory
access operation is 1 to 1, or 1.0. We will refer to this ratio as the compute
to global memory access (CGMA) ratio, defined as the number of floating-
point calculations performed for each access to the global memory within a
region of a CUDA program.
The CGMA ratio has major implications on the performance of a CUDA
kernel. For example, the NVIDIA G80 supports 86.4 gigabytes per second
(GB/s) of global memory access bandwidth. The highest achievable float-
ing-point calculation throughput is limited by the rate at which the input
data can be loaded from the global memory. With 4 bytes in each single-
precision floating-point datum, one can expect to load not more than
21.6 (86.4/4) giga single-precision data per second. With a CGMA ratio
of 1.0, the matrix multiplication kernel will execute at no more than 21.6
billion floating-point operations per second (gigaflops), as each floating
FIGURE 5.1
Matrix multiplication kernel using multiple blocks (see Figure 4.6).
78
CHAPTER 5 CUDA Memories


point operation requires one single-precision global memory datum. Although
21.6 gigaflops is a respectable number, it is only a tiny fraction of the peak per-
formance of 367 gigaflops for the G80. We will need to increase the CGMA
ratio to achieve a higher level of performance for the kernel.
5.2 CUDA DEVICE MEMORY TYPES
CUDA supports several types of memory that can be used by programmers
to achieve high CGMA ratios and thus high execution speeds in their
kernels. Figure 5.2 shows these CUDA device memories. At the bottom
of the figure, we see global memory and constant memory. These types
of memory can be written (W) and read (R) by the host by calling applica-
tion programming interface (API) functions. We have already introduced
global memory in Chapter 3. The constant memory supports short-latency,
high-bandwidth, read-only access by the device when all threads simul-
taneously access the same location.
Registers and shared memory in Figure 5.2 are on-chip memories.
Variables that reside in these types of memory can be accessed at very high
speed in a highly parallel manner. Registers are allocated to individual
threads; each thread can only access its own registers. A kernel function
(Device) Grid
Block (0, 0)
Block (1, 0)
Shared Memory
Registers
Registers
Shared Memory
Registers
Registers
Thread (0, 0)
Thread (1, 0)
Thread (0, 0)
Thread (1, 0)
–
R/W per-thread registers
R/W per-thread local memory
–
–
R/W per-block shared memory
–
R/W per-grid global memory
–
Read only per-grid constant
      memory
–
Transfer data to/from per-grid
      global and constant memories
Global
Memory
Host
Constant
Memory
• Device code can:
Host code can
•
FIGURE 5.2
Overview of the CUDA device memory model.
79
5.2 CUDA Device Memory Types


typically uses registers to hold frequently accessed variables that are private
to each thread. Shared memory is allocated to thread blocks; all threads in a
block can access variables in the shared memory locations allocated to the
block. Shared memory is an efficient means for threads to cooperate by
sharing their input data and the intermediate results of their work. By
declaring a CUDA variable in one of the CUDA memory types, a CUDA
programmer dictates the visibility and access speed of the variable.
Table 5.1 presents the CUDA syntax for declaring program variables
into the various types of device memory. Each such declaration also gives
its declared CUDA variable a scope and lifetime. Scope identifies the range
of threads that can access the variable: by a single thread only, by all
threads of a block, or by all threads of all grids. If the scope of a variable
is a single thread, a private version of the variable will be created for every
thread; each thread can only access its private version of the variable. For
example, if a kernel declares a variable whose scope is a thread and it is
launched with 1 million threads, then 1 million versions of the variable
will be created so each thread initializes and uses its own version of the
variable.
Lifetime specifies the portion of the program’s execution duration when
the variable is available for use: either within a kernel’s invocation or
throughout the entire application. If a variable’s lifetime is within a kernel
invocation, it must be declared within the kernel function body and will be
available for use only by the kernel’s code. If the kernel is invoked several
times, the contents of the variable are not maintained across these invoca-
tions. Each invocation must initialize the variable in order to use them.
On the other hand, if a variable’s lifetime is throughout the entire
Table 5.1 CUDA Variable Type Qualifiers
Variable Declaration
Memory
Scope
Lifetime
Automatic variables other than
arrays
Register
Thread
Kernel
Automatic array variables
Local
Thread
Kernel
__device__, __shared__, int
SharedVar;
Shared
Block
Kernel
__device__, int GlobalVar;
Global
Grid
Application
__device__, __constant__,
int ConstVar;
Constant
Grid
Application
80
CHAPTER 5 CUDA Memories


application, it must be declared outside of any function body. The contents
of the variable are maintained throughout the execution of the application
and are available to all kernels.
As shown in Table 5.1, all automatic scalar variables declared in kernel
and device functions are placed into registers. We refer to variables that are
not arrays as scalar variables. The scopes of these automatic variables are
within individual threads. When a kernel function declares an automatic
variable, a private copy of that variable is generated for every thread that
executes the kernel function. When a thread terminates, all of its automatic
variables also cease to exist. In Figure 5.1, variables tx, ty, and Pvalue are
all automatic variables and fall into this category. Note that accessing these
variables is extremely fast and parallel, but one must be careful not to
exceed the limited capacity of the register storage in the hardware imple-
mentations. We will address this point in Chapter 6.
Automatic array variables are not stored in registers.1 Instead, they are
stored into the global memory and incur long access delays and potential
access congestions. The scope of these arrays is, like automatic scalar vari-
ables, limited to individual threads. That is, a private version of each auto-
matic array is created for and used by every thread. Once a thread
terminates its execution, the contents of its automatic array variables also
cease to exist. From our experience, one seldom needs to use automatic
array variables in kernel functions and device functions.
If a variable declaration is preceded by the keyword __shared__ (each
__ consists of two _ characters), it declares a shared variable in CUDA.
One can also add an optional __device__ in front of __shared__ in the
declaration to achieve the same effect. Such declarations typically reside
within a kernel function or a device function. The scope of a shared vari-
able2 is within a thread block; that is, all threads in a block see the same
version of a shared variable. A private version of the shared variable is cre-
ated for and used by each thread block during kernel execution. The life-
time of a shared variable is within the duration of the kernel. When a
kernel terminates its execution, the contents of its shared variables cease
to exist. Shared variables are an efficient means for threads within a block
to collaborate with each other. Accessing shared memory is extremely fast
1There are some exceptions to this rule. The compiler may decide to store an automatic
array into registers if all accesses are done with constant index values.
2The “extern_shared_SharedArray[]” notation allows the size of a shared
memory array to be determined at runtime. Interested readers are referred to the CUDA
Programming Guide for details.
81
5.2 CUDA Device Memory Types


and highly parallel. CUDA programmers often use shared memory to hold
the portion of global memory data that are heavily used in an execution
phase of the kernel. One may need to adjust the algorithms used to create
execution phases that focus heavily on small portions of the global memory
data, as we will demonstrate with matrix multiplication in Section 5.3.
If a variable declaration is preceded by the keyword __constant__, it
declares a constant variable in CUDA. One can also add an optional
__device__ in front of __constant__ to achieve the same effect. Declara-
tion of constant variables must be outside any function body. The scope of a
constant variable is all grids, meaning that all threads in all grids see the
same version of a constant variable. The lifetime of a constant variable is
the entire application execution. Constant variables are often used for vari-
ables that provide input values to kernel functions. Constant variables are
stored in the global memory but are cached for efficient access. With appro-
priate access patterns, accessing constant memory is extremely fast and par-
allel. Currently, the total size of constant variables in an application is
limited at 65,536 bytes. One may need to break up the input data volume
to fit within this limitation, as we will illustrate in Chapter 8.
A variable whose declaration is preceded only by the keyword
__device__ is a global variable and will be placed in global memory.
Accesses to a global variable are slow; however, global variables are visible
to all threads of all kernels. Their contents also persist through the entire
execution. Thus, global variables can be used as a means for threads to col-
laborate across blocks. One must, however, be aware of the fact that there is
currently no way to synchronize between threads from different thread
blocks or to ensure data consistency across threads when accessing global
memory other than terminating the current kernel execution. Therefore,
global variables are often used to pass information from one kernel invoca-
tion to another kernel invocation.
Note that there is a limitation on the use of pointers with CUDA vari-
ables declared in device memory. In general, pointers are used to point to
data objects in global memory. There are two typical ways in which pointer
usage arises in kernel and device functions. First, if an object is allocated by
a host function, the pointer to the object is initialized by cudaMalloc() and
can be passed to the kernel function as a parameter; for example, the para-
meters Md, Nd, and Pd in Figure 5.1 are such pointers. The second type of
usage is to assign the address of a variable declared in the global memory to
a pointer variable; for example, the statement {float*ptr ¼ &GlobalVar;}
in a kernel function assigns the address of GlobalVar into the automatic
pointer variable ptr.
82
CHAPTER 5 CUDA Memories


5.3 A STRATEGY FOR REDUCING GLOBAL MEMORY TRAFFIC
We have an intrinsic tradeoff in the use of device memories in CUDA.
Global memory is large but slow, whereas the shared memory is small
but fast. A common strategy is to partition the data into subsets called tiles
such that each tile fits into the shared memory. The term tile draws on the
analogy that a large wall (i.e., the global memory data) can often be
covered by tiles (i.e., subsets that each can fit into the shared memory).
An important criterion is that the kernel computations on these tiles can
be done independently of each other. Note that not all data structures
can be partitioned into tiles given an arbitrary kernel function.
The concept of tiling can be illustrated with the matrix multiplication
example. Figure 5.3 shows a small example of matrix multiplication using
multiple blocks. It corresponds to the kernel function in Figure 5.1. This
example assumes that we use four 22 blocks to compute the Pd matrix.
Figure 5.3 highlights the computation done by the four threads of block
(0, 0). These four threads compute Pd0,0, Pd1,0, Pd0,1, and Pd1,1. The
accesses to the Md and Nd elements by thread (0, 0) and thread (1, 0) of
block (0, 0) are highlighted with black arrows.
Figure 5.4 shows the global memory accesses done by all threads in
block(0,0). The threads are listed in the horizontal direction, with the time
of access increasing downward in the vertical direction. Note that each
Nd1,1
Nd1,0
Nd0,0
Nd0,3Nd1,3
Nd1,2
Nd0,1
Nd0,2
Pd1,0
Md2,0
Md1,0
Md0,0
Md3,0
Pd0,0
Pd2,0 Pd3,0
Md1,1
Md0,1
Md2,1Md3,1
Pd0,1 Pd1,1
Pd0,2
Pd2,2 Pd3,2
Pd1,2
Pd3,1
Pd2,1
Pd0,3
Pd2,3 Pd3,3
Pd1,3
FIGURE 5.3
A small example of matrix multiplication using multiple blocks.
83
5.3 A Strategy for Reducing Global Memory Traffic


thread accesses four elements of Md and four elements of Nd during its
execution. Among the four threads highlighted, there is a significant overlap
in terms of the Md and Nd elements they access; for example, thread(0,0)
and thread(1,0) both access Md1,0 as well as the rest of row 0 of Md. Simi-
larly, thread1,0 and thread1,1 both access Nd1,0 as well as the rest of column 1
of Nd.
The kernel in Figure 5.1 is written so both thread(0,0) and thread(1,0)
access these Md row 0 elements from the global memory. If we can some-
how manage to have thread(0,0) and thread(1,0) collaborate so these Md
elements are only loaded from global memory once, we can reduce the total
number of accesses to the global memory by half. In general, we can see
that every Md and Nd element is accessed exactly twice during the execu-
tion of block(0,0); therefore, if all four threads could collaborate in their
accesses to global memory, we could potentially reduce the traffic to the
global memory by half.
The reader should verify that the potential reduction in global memory
traffic in the matrix multiplication example is proportional to the dimension
of the blocks used. With NN blocks, the potential reduction of global
memory traffic would be N. That is, if we use 1616 blocks, we could
potentially reduce the global memory traffic to 1/16 through collaboration
between threads.
We now present an algorithm where threads collaborate to reduce the
traffic to the global memory. The basic idea is to have the threads collabo-
ratively load Md and Nd elements into the shared memory before they
Md1,0 * Nd1,1
Md0,0 * Nd1,0
Pd0,0
Thread(0,0)
Pd1,0
Thread(1,0)
Pd0,1
Thread(0,1)
Pd1,1
Thread(1,1)
Md0,0 * Nd0,0
Md0,1 * Nd0,0
Md0,1 * Nd1,0
Md1,0 * Nd0,1
Md1,1 * Nd0,1
Md1,1 * Nd1,1
Access order
Md2,0 * Nd0,2 Md2,0 * Nd1,2 Md2,1 * Nd0,2
Md2,1 * Nd1,2
Md3,0 * Nd0,3 Md3,0 * Nd1,3 Md3,1 * Nd0,3
Md3,1 * Nd1,3
FIGURE 5.4
Global memory accesses performed by threads in block(0,0).
84
CHAPTER 5 CUDA Memories


individually use these elements in their dot product calculation. Keep in
mind that the size of the shared memory is quite small and one must be
careful not to exceed the capacity of the shared memory when loading these
Md and Nd elements into the shared memory. This can be accomplished by
dividing the Md and Nd matrices into smaller tiles. The size of these tiles is
chosen so they can fit into the shared memory. In the simplest form, the tile
dimensions equal those of the block, as illustrated in Figure 5.5.
In Figure 5.5, we divide Md and Nd into 22 tiles, as delineated by the
thick lines. The dot product calculations performed by each thread are now
divided into phases. In each phase, all threads in a block collaborate to load
a tile of Md and a tile of Nd into the shared memory. This is done by hav-
ing every thread in a block to load one Md element and one Nd element
into the shared memory, as illustrated in Figure 5.6. Each row of Figure 5.6
shows the execution activities of a thread. (Note that time now progresses
from left to right.) We only need to show the activities of threads in
block(0,0); the other blocks all have the same behavior. The shared memory
array for the Md elements is called Mds. The shared memory array for the
Nd elements is called Nds. At the beginning of Phase 1, the four threads of
block(0,0) collaboratively load a tile of Md into shared memory; thread(0,0)
loads Md0,0 into Mds0,0, thread(1,0) loads Md1,0 into Mds1,0, thread(0,1)
loads Md0,1 into Mds0,1, and thread(1,1) loads Md1,1 into Mds1,1. Look at the
Nd1,0
Nd0,0
Nd0,3Nd1,3
Nd1,2
Nd0,2
Md2,0
Md1,0
Md0,0
Md3,0
Pd2,0 Pd3,0
Md1,1
Md0,1
Md2,1Md3,1
Pd0,1 Pd1,1
Pd0,2
Pd2,2 Pd3,2
Pd1,2
Pd3,1
Pd2,1
Pd0,3
Pd2,3 Pd3,3
Pd1,3
Pd1,0
Pd0,0
Nd0,1 Nd1,1
FIGURE 5.5
Tiling Md and Nd to utilize shared memory.
85
5.3 A Strategy for Reducing Global Memory Traffic


second column of Figure 5.6. A tile of Nd is also loaded in a similar manner,
as shown in the third column of Figure 5.6.
After the two tiles of Md and Nd are loaded into the shared memory,
these values are used in the calculation of the dot product. Note that each
value in the shared memory is used twice; for example, the Md1,1 value,
loaded by thread1,1 into Mds1,1, is used twice: once by thread0,1 and once
by thread1,1. By loading each global memory value into shared memory
so it can be used multiple times we reduce the number of accesses to the
global memory. In this case, we reduce the number of accesses to the global
memory by half. The reader should verify that the reduction is by a factor
of N if the tiles are NN elements.
Note that the calculation of each dot product in Figure 5.6 is now per-
formed in two phases, shown as Phase 1 and Phase 2. In each phase, products
of two pairs of the input matrix elements are accumulated into the Pvalue
variable. The first phase calculation is shown in the fourth column of
Figure 5.6; the second phase is in the seventh column. In general, if an input
matrix is of dimension N and the tile size is TILE_WIDTH, the dot product
would be performed in N/TILE_WIDTH phases. The creation of these phases
is key to the reduction of accesses to the global memory. With each phase
focusing on a small subset of the input matrix values, the threads can collabo-
ratively load the subset into the shared memory and use the values in the
shared memory to satisfy their overlapping input needs in the phase.
T0 0
Md0,0
Nd0,0
PValue0,0 +=
Mds0,0*Nds0,0 +
Mds1,0*Nds0,1
Md2,0
Nd0,2
PValue0,0 +=
Mds0,0*Nds0,0 +
Mds1,0*Nds0,1
Phase 1
Phase 2
0,
↓
Mds0,0
↓
Nds0,0
↓
Mds0,0
↓
Nds0,0
T
Md1,0
PValue1,0 +=
Mds0,0*Nds1,0 +
Mds1,0*Nds1,1
Md3,0
Nd1,2
PV lue1,0 +=
Mds0,0*Nds1,0 +
Mds1,0*Nds1,1
T1,0
↓
Mds1,0
Nd1,0
↓
Nds1,0
↓
Mds1,0
↓
Nds1,0
PVa
T0,1
Md0,1
↓
Mds0,1
Nd0,1
↓
Nds0,1
PdValue0,1 +=
Mds0,1*Nds0,0 +
Mds11*Nds0,1
Md2,1
↓
Mds0,1
Nd0,3
↓
Nds0,1
PdValue0,1 +=
Mds0,1*Nds0,0 +
Mds1,1*Nds0,1
T1,1
Md1,1
↓
Nd1,1
↓
PdValue1,1 +=
Mds0,1*Nds1,0 +
Mds1,1*Nds1,1
Md3,1
↓
Mds1,1
Nd1,3
↓
Nds1,1
PdValue1,1 +=
Mds0,1*Nds1,0 +
Mds1,1*Nds1,1
Mds1,1
Nds1,1
time
FIGURE 5.6
Execution phases of a tiled matrix multiplication.
86
CHAPTER 5 CUDA Memories


Note also that Mds and Nds are reused to hold the input values. In each
phase, the same Mds and Nds are used to hold the subset of Md and Nd
elements used in the phase. This allows a much smaller shared memory
to serve most of the accesses to global memory. This is because each phase
focuses on a small subset of the input matrix elements. Such focused access
behavior is called locality. When an algorithm exhibits locality, there is an
opportunity to use small, high-speed memories to serve most of the
accesses and remove these accesses from the global memory. Locality is
as important for achieving high performance in multicore central processing
units (CPUs) as in many-core graphics processing units (GPUs). We will
return to the concept of locality in Chapter 6.
We are now ready to present the tiled kernel function that uses shared
memory to reduce the traffic to global memory. The kernel shown in
Figure 5.7 implements the phases illustrated in Figure 5.6. In Figure 5.7,
Line 1 and Line 2 declare Mds and Nds as shared memory variables.
FIGURE 5.7
Tiled matrix multiplication kernel using shared memories.
87
5.3 A Strategy for Reducing Global Memory Traffic


Recall that the scope of shared memory variables is a block. Thus, all
threads of a block have access to the same Mds and Nds arrays. This is
important, as all threads in a block must have access to the Md and Nd
values loaded into Mds and Nds by their peers so they can use these values
to satisfy their input needs.
Lines 3 and 4 save the threadIdx and blockIdx values into automatic
variables and thus into registers for fast access. Recall that automatic scalar
variables are placed into registers. Their scope is in each individual thread.
That is, one private version of tx, ty, bx, and by is created by the runtime
system for each thread. They will reside in registers that are accessible by
one thread. They are initialized with the threadIdx and blockIdx values
and used many times during the lifetime of thread. Once the thread ends,
the values of these variables also cease to exist.
Lines 5 and 6 determine the row index and column index of the Pd
element that the thread is to produce. As shown in Figure 5.8, the column (x)
index of the Pd element to be produced by a thread can be calculated as bx*TI-
LE_WIDTH þ tx. This is because each block covers TILE_WIDTH elements in the
x dimension. A thread in block bx would have bx blocks of threads, or bx*TI-
LE_WIDTH threads, before it; they cover bx*TILE_WIDTH elements of Pd.
Another tx thread within the same block would cover another tx element
of Pd. Thus, the thread with bx and tx should be responsible for calculating
the Pd element whose x index is bx*TILE_WIDTH þ tx. For the example in
Figure 5.5, the x index of the Pd element to be calculated by thread(1,0)
of block(0,1) is 0*2 þ 1 ¼ 1. Similarly, the y index can be calculated as
by*TILE_WIDTH þ ty. In Figure 5.5, the y index of the Pd element to be calcu-
lated by thread(1,0) of block(0,1) is 1*2 þ 0 ¼ 2. Thus, the Pd element to be
calculated by this thread is Pd1,2.
Line 8 of Figure 5.7 marks the beginning of the loop that iterates
through all the phases of calculating the final Pd element. Each iteration
of the loop corresponds to one phase of the calculation shown in Figure 5.6.
The m variable indicates the number of phases that have already been done
for the dot product. Recall that each phase uses one tile of Md and one tile
of Nd elements; therefore, at the beginning of each phase, m*TILE_WIDTH
pairs of Md and Nd elements have been processed by previous phases.
Recall that all threads in a grid execute the same kernel function.
The threadIdx variable allows them to identify the part of the data they
are to process. Also recall that the thread with by ¼ blockIdx.y and ty ¼
threadIdx.y processes row (by*TILE_WIDTH þ ty) of Md, as shown
at the left side of Figure 5.8. Line 5 stores this number into the Row vari-
able of each thread. Likewise, the thread with bx ¼ blockIdx.x and
88
CHAPTER 5 CUDA Memories


tx ¼ threadIdx.x processes the column (bx*TILE_WIDTH þ tx) of Nd,
as shown at the top of Figure 5.8. Line 6 stores this number into the Col
variable of each thread. These variables will be used when the threads load
Md and Nd elements into the shared memory.
In each phase, Line 9 loads the appropriate Md element into the shared
memory. Because we already know the row index of Md and column index
of Nd elements to be processed by the thread, we will focus on the column
index of Md and row index of Nd. As shown in Figure 5.8, each block has
TILE_WIDTH2 threads that will collaborate to load TILE_WIDTH2 Md ele-
ments into the shared memory. Thus, all we need to do is to assign each
thread to load one Md element. This is conveniently done using the
bx
tx
2
Nd
1
TILE_WIDTH-1
2
Width
k
Md
Pd
1
0
0
by
m
TILE_WIDTH
TILE_WIDTH
TILE_WIDTH
by
ty
2
TILE_WIDTH-1
1
TILE_WIDTHE
WIDTH
k
Width
Width
2
0
1
0
Pdsub
m
bx
TILE_WIDTH
TILE_WIDTH
FIGURE 5.8
Calculation of the matrix indices in tiled multiplication.
89
5.3 A Strategy for Reducing Global Memory Traffic


blockIdx and threadIdx. Note that the beginning index of the section of
Md elements to be loaded is m*TILE_WIDTH; therefore, an easy approach
is to have every thread load an element from that point identified by the
threadIdx value. This is precisely what we have in Line 9, where each
thread loads Md[Row*Width þ (m*TILE_WIDTH þ tx)]. Because the value
of Row is a linear function of ty, each of the TILE_WIDTH2 threads will load
a unique Md element into the shared memory. Together, these threads will
load the orange square subset of Md shown in Figure 5.8. The reader
should use the small example in Figures 5.5 and 5.6 to verify that the
address calculation works correctly.
Line 11 calls the __syncthreads() barrier synchronization function to
make sure that all threads in the same block have completed loading the
Md and Nd tiles into Mds and Nds. Once the tiles of Md and Nd are
loaded in Mds and Nds, the loop in Line 12 performs the phases of the
dot product based on these elements. The progression of the loop for thread
(tx, ty) is shown in Figure 5.8, with the direction of the Md and Nd data
usage marked with k, the loop variable in Line 12. Note that the data will be
accessed from Mds and Nds, the shared memory arrays holding these Md
and Nd elements. Line 14 calls the __syncthreads() barrier synchroniza-
tion function to make sure that all threads of the block have completed
using the Mds and Nds contents before any of them loops back to the next
iteration and loads the next tile of Md and Nd.
The benefit of the tiled algorithm is substantial. For matrix multiplica-
tion, the global memory accesses are reduced by a factor of TILE_WIDTH.
If one uses 1616 tiles, we can reduce the global memory accesses by a
factor of 16. This reduction allows the 86.4-GB/s global memory bandwidth
to serve a much larger floating-point computation rate than the original
algorithm. More specifically, the global memory bandwidth can now sup-
port [(86.4/4)  16] ¼ 345.6 gigaflops, very close to the peak floating-point
performance of the G80. This effectively removes global memory band-
width as the major limiting factor of matrix multiplication performance.
5.4 MEMORY AS A LIMITING FACTOR TO PARALLELISM
Although CUDA registers, shared memory, and constant memory can be
extremely effective in reducing the number of accesses to global memory,
one must be careful not to exceed the capacity of these memories. Each
CUDA device offers a limited amount of CUDA memory, which limits
90
CHAPTER 5 CUDA Memories


the number of threads that can simultaneously reside in the streaming multi-
processors for a given application. In general, the more memory locations
each thread requires, the fewer the number of threads that can reside in each
SM and thus the fewer number of threads that can reside in the entire
processor.
In the G80, each SM has 8K (¼ 8192) registers, which amounts to 128K
(¼ 131,072) registers for the entire processor. This is a very large number,
but it only allows each thread to use a very limited number of registers.
Recall that each G80 SM can accommodate up to 768 threads. In order to
fill this capacity, each thread can use only 8K/768 ¼ 10 registers. If each
thread uses 11 registers, the number of threads that can be executed concur-
rently in each SM will be reduced. Such reduction is done at the block
granularity. For example, if each block contains 256 threads, the number
of threads will be reduced 256 at a time; thus, the next lower number of
threads from 768 would be 512, a 1/3 reduction of threads that can simul-
taneously reside in each SM. This can greatly reduce the number of warps
available for scheduling, thus reducing the processor’s ability to find useful
work in the presence of long-latency operations.
Shared memory usage can also limit the number of threads assigned to
each SM. In the G80, there are 16 kilobytes (kB) of shared memory in each
SM. Keep in mind that shared memory is used by blocks, and recall that
each SM can accommodate up to 8 blocks. In order to reach this maximum,
each block must not use more than 2 kB of shared memory. If each block
uses more than 2 kB of memory, the number of blocks that can reside in
each SM is such that the total amount of shared memory used by these
blocks does not exceed 16 kB; for example, if each block uses 5 kB of
shared memory, no more than 3 blocks can be assigned to each SM.
For the matrix multiplication example, shared memory can become a
limiting factor. For a tile size of 1616, each block requires 16  16 
4 ¼ 1 kB of storage for Mds. Another 1 kB is needed for Nds. Thus, each
block uses 2 kB of shared memory. The 16-kB shared memory allows
8 blocks to simultaneous reside in an SM. Because this is the same as the
maximum allowed by the threading hardware, shared memory is not a lim-
iting factor for this tile size. In this case, the real limitation is the threading
hardware limitation that only 768 threads are allowed in each SM. This lim-
its the number of blocks in each SM to 3. As a result, only 3  2 kB ¼ 6 kB
of the shared memory will be used. These limits do change from device
generation to the next but are properties that can be determined at runtime;
91
5.4 Memory as a Limiting Factor to Parallelism


for example, the GT200 series of processors can support up to 1024 threads
in each SM. See Appendix B for shared memory and other resource limita-
tions in other types of GPU devices.
5.5 SUMMARY
In summary, CUDA defines registers, shared memory, and constant mem-
ory that can be accessed at higher speed and in a more parallel manner than
the global memory. Using these memories effectively will likely require
redesign of the algorithm. We used matrix multiplication as an example
to illustrate tiled algorithms, a popular strategy to enhance the locality of
data access and enable effective use of shared memory. We demonstrated
that, with 1616 tiling, global memory accesses are no longer the major
limiting factor for matrix multiplication performance.
It is, however, important for CUDA programmers to be aware of the
limited sizes of these types of memory. Their capacities are implementation
dependent. Once their capacities are exceeded, they become limiting factors
for the number of threads that can be simultaneously executing in each SM.
The ability to reason about hardware limitations when developing an appli-
cation is a key aspect of computational thinking. The reader is also referred
to Appendix B for a summary of resource limitations of several different
devices.
Although we introduced tiled algorithms in the context of CUDA pro-
gramming, it is an effective strategy for achieving high performance in vir-
tually all types of parallel computing systems. The reason is that an
application must exhibit locality in data access in order to make effective
use of high-speed memories in these systems. In a multicore CPU system,
for example, data locality allows an application to effectively use on-chip
data caches to reduce memory access latency and achieve high per-
formance. Readers will find the tiled algorithm useful when they develop
parallel applications for other types of parallel computing systems using
other programming models.
Our goal for this chapter was to introduce the different types of CUDA
memory. We introduced the tiled algorithm as an effective strategy for
using shared memory, but we have not discussed the use of constant mem-
ory. We will explain the use of constant memory in Chapter 8. Furthermore,
we will study a different form of tiling that enables more effective use of
registers in Chapter 9.
92
CHAPTER 5 CUDA Memories


5.6 EXERCISES
5.1
Consider the matrix addition where each element of the output matrix
is the sum of the corresponding elements of the two input matrices.
Can one use shared memory to reduce the global memory bandwidth
consumption? Hint: Analyze the elements accessed by each thread
and see if there is any commonality between threads.
5.2
Draw the equivalent of Figure 5.4 for an 88 matrix multiplication
with 22 tiling and 44 tiling. Verify that the reduction in global
memory bandwidth is indeed proportional to the dimension size of
the tiles.
5.3
What type of incorrect execution behavior can happen if one forgets
to use __syncthreads() function in the kernel of Figure 5.7? Note
that there are two calls to __syncthreads(), each for a different
purpose.
5.4
Assuming that capacity were not an issue for registers or shared
memory, give one case that it would be valuable to use shared
memory instead of registers to hold values fetched from global
memory. Explain your answer.
93
5.6 Exercises


This page intentionally left blank
