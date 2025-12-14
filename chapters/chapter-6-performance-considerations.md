# Chapter 6: Performance Considerations

CHAPTER
Performance Considerations 6
CHAPTER CONTENTS
6.1 More on Thread Execution.................................................................................. 96
6.2 Global Memory Bandwidth ................................................................................ 103
6.3 Dynamic Partitioning of SM Resources.............................................................. 111
6.4 Data Prefetching .............................................................................................. 113
6.5 Instruction Mix................................................................................................. 115
6.6 Thread Granularity............................................................................................ 116
6.7 Measured Performance and Summary................................................................ 118
6.8 Exercises......................................................................................................... 120
References and Further Reading ........................................................................... 122
INTRODUCTION
Although a CUDA kernel can run correctly on any CUDA device, its
execution speed can vary greatly depending on the resource constraints of
each device. In this chapter, we will discuss the major types of resource
constraints in an actual CUDA device and how they can constrain the level
of parallel execution in this device. In order to achieve their goals, pro-
grammers often have to find ways to achieve a required level of perfor-
mance that is higher than that of an initial version of the application.
In different applications, different constraints may dominate and become
the limiting factors. One can improve the performance of an application on
a particular CUDA device, sometimes dramatically, by trading one resource
usage for another. This strategy works well if the resource constraint thus
alleviated was actually the dominating constraint before the strategy was
applied and the one thus exacerbated does not have negative effects on
parallel execution. Without such understanding, performance tuning would
be guesswork; plausible strategies may or may not lead to performance
enhancements. Beyond insights into these resource constraints, this chapter
further offers principles and case studies designed to cultivate intuition
95


about the type of algorithms that can result in high-performance CUDA
programs. It is also establishes idioms and ideas that will likely lead to
good performance improvements during performance tuning efforts.
6.1 MORE ON THREAD EXECUTION
Let’s first discuss some aspects of thread execution that can limit perfor-
mance. Recall that launching a CUDA kernel generates a grid of threads
that are organized as a two-level hierarchy. At the top level, a grid consists
of a one- or two-dimensional array of blocks. At the bottom level,
each block, in turn, consists of a one-, two-, or three-dimensional array of
threads. In Chapter 4, we discussed the fact that blocks can execute in
any order relative to each other, which allows for transparent scalability
in parallel execution of CUDA kernels; however, we did not say much
about the execution timing of threads within each block.
Conceptually, one should assume that threads in a block can execute in
any order with respect to each other. Barrier synchronizations should be
used whenever we want to ensure that all threads have completed a com-
mon phase of their execution before any of them begin the next phase.
The correctness of executing a kernel should not depend on the fact that
certain threads will execute in synchrony with each other. Having said this,
we also want to point out that, due to various hardware cost considerations,
the current generation of CUDA devices actually does bundle multiple
threads for execution. Such implementation strategy leads to performance
limitations for certain types of kernel function code constructs. It is advan-
tageous for application developers to change these types of constructs to
other equivalent forms that perform better.
As we discussed in Chapter 4, the NVIDIA G80/GT200 implementa-
tion bundles several threads for execution. Each block is partitioned into
warps. This implementation technique helps to reduce hardware costs and
enable some optimizations in servicing memory accesses. In the foreseeable
future, we expect that warp partitioning will remain as a popular implemen-
tation technique; however, the size of warps can easily vary from imple-
mentation to implementation. In the G80/GT200, each warp consists of
32 threads. We will use the G80/GT200 implementation to explain warp
partitioning for the rest of this chapter.
Thread blocks are partitioned into warps based on thread indices. If a thread
block is organized into a one-dimensional array (i.e., only threadIdx.x is
used), then the partition is straightforward. The threadIdx.x values within a
96
CHAPTER 6 Performance Considerations


warp are consecutive and increasing. For a warp size of 32, warp 0 starts with
thread 0 and ends with thread 31, warp 1 starts with thread 32 and ends with
thread 63. In general, warp n starts with thread 32*n and ends with thread
32(n þ 1) – 1. For a block whose size is not a multiple of 32, the last warp will
be padded with extra threads to fill up the 32 threads; for example, if a block
has 48 threads, it will be partitioned into 2 warps, and its warp 1 will be padded
with 16 extra threads.
For blocks that consist of multiple dimensions of threads, the dimensions will
be projected into a linear order before partitioning into warps. The linear order is
determined by lining up the row with larger y and z coordinates after those with
lower ones. That is, if a block consists of two dimensions of threads, one would
form the linear order by placing all threads whose threadIdx.y is 1 after those
whose threadIdx.y is 0. Threads whose threadIdx.y is 2 will be placed after
those whose threadIdx.y is 1, and so on.
Figure 6.1 shows an example of placing threads of a two-dimensional
(2D) block into linear order. The upper part shows the 2D view of the
block. Each thread is shown as T(x,y), with x being the threadIdx.x and
y being threadIdx.y for the thread. The lower part shows the linear view
of the block. The first four threads are those threads whose threadIdx.y is
0; they are placed with increasing threadIdx.x values. The next four
threads are those threads whose threadIdx.y is 1. They are also placed
with their increasing threadIdx.x values. For this example, all 16 threads
form half a warp. The warp will be padded with another 16 threads to
complete a 32-thread warp. Imagine a 2D block with 88 threads. The 64
T(2,0)
T(1,0)
T(0,0)
T(3,0)
T(1,1)
T(0,1)
T(2,1) T(3,1)
T(1,2)
T(0,2)
T(2,2) T(3,2)
Logical 2-D
organization
T(1,3)
T(0,3)
T(2,3) T(3,3)
T(2,0)
T(1,0)
T(0,0)
T(3,0)
T(1,1)
T(0,1)
T(2,1) T(3,1)
T(1,2)
T(0,2)
T(2,2) T(3,2)
T(1,3)
T(0,3)
T(2,3) T(3,3)
Linear order
FIGURE 6.1
Placing threads into linear order.
97
6.1 More on Thread Execution


threads will form 2 warps. The first warp starts from T(0,0) and ends with
T(3,7). The second warp starts with T(4,0) and ends with T(7,7). It would
be a useful exercise to draw out the picture as an exercise.
For a three-dimensional (3D) block, we first place all threads whose
threadIdx.z is 0 into the linear order. Among these threads, they are treated
as a 2D block, as shown in Figure 6.1. All threads whose threadIdx.z is 1
will then be placed into the linear order, and so on. For a 482 block
(4 in the x dimension, 8 in the y dimension, and 2 in the z dimension), the
64 threads will be partitioned into 2 warps, with T(0,0,0) through T(3,7,0)
in the first warp and T(0,0,1) through T(3,7,1) in the second warp.
The hardware executes an instruction for all threads in the same warp,
before moving to the next instruction. This style of execution, called sin-
gle-instruction, multiple-thread (SIMT),1 is motivated by hardware cost
constraints, as it allows the cost of fetching and processing an instruction
to be amortized over a large number of threads. It works well when all
threads within a warp follow the same control flow path when working their
data. For example, for an if–then–else construct, the execution works well
when either all threads execute the then part or all execute the else part.
When threads within a warp take different control flow paths, the simple
execution style no longer works well. In our if–then–else example, when
some threads execute the then part and others execute the else part, the
SIMT execution style no longer works well. In such situations, the execu-
tion of the warp will require multiple passes through these divergent paths.
One pass will be needed for those threads that follow the then part and
another pass for those that follow the else part. These passes are sequential
to each other, thus adding to the execution time.
When threads in the same warp follow different paths of control flow,
we say that these threads diverge in their execution. In the if–then–else
example, if some threads in a warp take the then path and some the else
path, one pass will be used to execute all threads that take the then path.
1Note that SIMT is distinct from single-instruction, multiple-data (SIMD) implementation
techniques, such as the popular Streaming SIMD Extensions (SSE) in CPUs. In an SSE
implementation, the multiple data elements to be processed by a single instruction must
be first collected and packed into a single register. Strict alignment requirements are
involved that often require programmers to use additional instructions to satisfy. In SIMT,
all threads process data in their own registers. There is much less burden on the program-
mers in terms of data collection and package. The option for control flow divergence in
SIMT also simplifies the requirement for programmers to use extra instructions to handle
control flow compared to SSE.
98
CHAPTER 6 Performance Considerations


Another pass will be used to execute the others (ones that take the else
path). Divergence also can arise in other constructs. For example, if threads
in a warp execute a for loop which can iterate 6, 7, or 8 times for different
threads. All threads will finish the first 6 iterations together. Two passes
will be used to execute the 7th iteration, one pass for those that take the
iteration and one for those that do not. Two passes will be used to execute
all threads that need the 8th iteration, one pass for those that take the itera-
tion and one for those that do not take the iteration.
An if–then–else construct can result in thread divergence when its decision
condition is based on threadIdx values. For example, the statement if
(threadIdx.x > 2) {} causes the threads to follow two divergent control
flow paths; threads 0, 1, and 2 follow a different path than threads 3, 4, and 5,
etc. Similarly, a loop can cause thread divergence if its loop condition is based
on threadIdx values. Such usages arise naturally in some important parallel
algorithms. We will use a reduction algorithm to illustrate this point.
A reduction algorithm extracts a single value from an array of values.
The single value could be the sum, the maximal value, the minimal value,
etc., among all elements. All of these types of reductions share the same
computation structure. A reduction can be easily achieved by sequentially
going through every element of the array. When an element is visited, the
action to take depends on the type of reduction being performed. For a
sum reduction, the value of the element being visited at the current step,
or the current value, is added to a running sum. For a maximal reduction,
the current value is compared to a running maximal value of all of the ele-
ments visited so far. If the current value is larger than the running maximal
value, the current element value becomes the running maximal value. For a
minimal reduction, the value of the element currently being visited is com-
pared to a running minimal value. If the current value is smaller than the
running minimal, the current element value becomes the running minimal.
The sequential algorithm ends when all of the elements are visited.
When there are a large number of elements in the array, the time needed
to visit all elements of an array becomes large enough to motivate parallel
execution. A parallel reduction algorithm typically resembles that of a soc-
cer tournament. In fact, the elimination process of the World Cup is a
reduction of “maximal,” where the maximal is defined as the team that
beats all of the other teams. The tournament “reduction” is done by multi-
ple rounds. The teams are divided into pairs. During the first round, all pairs
play in parallel. Winners of the first round advance to the second round,
whose winners advance to the third round, etc. With 16 teams entering a
tournament, the 8 winners will emerge from the first round, 4 winners the
99
6.1 More on Thread Execution


second round, 2 winners the third round, and 1 final winner the fourth
round. It should be easy to see that even with 1024 teams, it takes only
10 rounds to determine the final winner. The trick is to have enough soccer
fields to hold the 512 games in parallel during the first round, 256 games in
the second round, 128 games in the third round, and so on. With enough
fields, even with 60,000 teams, we can determine the final winner in just
16 rounds. Of course, one would need to have enough soccer fields and
enough officials to accommodate the 30,000 games in the first round.
Figure 6.2 shows a kernel function that performs parallel sum reduction.
The original array is in the global memory. Each thread block reduces a
section of the array by loading the elements of the section into the shared
memory and performing parallel reduction. The code that loads the ele-
ments from global memory into the shared memory is omitted from Fig-
ure 6.2 for brevity. The reduction is done in place, which means that the
elements in the shared memory will be replaced by partial sums. Each iter-
ation of the while loop in the kernel function implements a round of reduc-
tion. The —syncthreads() statement in the for loop ensures that all partial
sums for the previous iteration have been generated and thus all threads are
ready to enter the current iteration before any thread is allowed to do so.
This way, all threads that enter the second iteration will be using the values
produced in the first iteration. After the first round, the even elements will
be replaced by the partial sums generated in the first round. After the sec-
ond round, the elements whose indices are multiples of four will be
replaced with the partial sums. After the final round, the total sum of the
entire section will be in element 0. In Figure 6.2, Line 3 initializes the stride
variable to 1. During the first iteration, the if statement in Line 7 is used to
select only the even threads to perform addition between two neighboring
elements.
FIGURE 6.2
A simple sum reduction kernel.
100
CHAPTER 6 Performance Considerations


The execution of the kernel is illustrated in Figure 6.3. The threads and
array elements are shown in the figure as columns, and the contents of the
array at the end of iterations are shown as rows. Time progresses from top
to bottom. As shown in row 1 in Figure 6.3, the even elements of the array
now hold the pair-wise partial sums after iteration 1. Before the second
iteration, the value of the stride variable is doubled to 2. During the second
iteration, only those threads whose indices are multiples of four in
Figure 6.3, will execute the add statement in Line 8 of Figure 6.2. Each
thread generates a partial sum that covers 4 elements, as shown in row
2 of Figure 6.2. With 512 elements in each section, the kernel function
will generate the total for the entire section after 9 iterations. By using
blockDim.x as the loop bound in Line 4 in Figure 6.2, the kernel assumes
that the kernel is launched with the same number of threads as the number
of elements in the section; that is, for a section size of 512, the kernel needs
to be launched with 512 threads.2
Thread 0
Thread 2
Thread 4
Thread 6
Thread 8
Thread 10
0
1
2
3
4
5
7
6
10
9
8
11
0+1
2+3
4+5
6+7
10+11
8+9
1
0...3
4..7
8..11
2
0..7
8..15
3
Array elements 
Iterations
FIGURE 6.3
Execution of the sum reduction kernel.
2Note that using the same number of threads as the number of elements in a section is
wasteful. Half of the threads in a block will never execute. The reader is encouraged to
modify the kernel and the kernel launch execution configuration parameters to eliminate
this waste (see Exercise 6.1).
101
6.1 More on Thread Execution


The kernel in Figure 6.2 clearly has thread divergence. During the first
iteration of the loop, only those threads whose threadIdx.x values are
even will execute the add statement. One pass will be needed to execute
these threads, and one additional pass will be needed to execute those that
do not execute Line 8. In each successive iteration, fewer threads will exe-
cute Line 8, but two passes will still be needed to execute all of the threads.
This divergence can be reduced with a slight change to the algorithm.
Figure 6.4 shows a modified kernel with a slightly different algorithm
for sum reduction. Instead of adding neighbor elements in the first round,
it adds elements that are half a section away from each other. It does so
by initializing the stride to be half the size of the section. All of the pairs
added during the first round are half the section size away from each other.
After the first iteration, all the pair-wise sums are stored in the first half of
the array. The loop divides the stride by 2 before entering the next iteration.
This is done by shifting the stride value to the right by 1 bit, a less expen-
sive way to implement “divide by 2” than by a real integer division.
Thus, for the second iteration, the stride variable value is a quarter of the
section size; that is, the algorithm adds elements that are a quarter section
away from each other during the second iteration.
Note that the kernel in Figure 6.4 still has an if statement (Line 7) in the
loop. The number of threads that execute Line 8 remains the same as in Fig-
ure 6.2. So, why should there be a performance difference between the two
kernels? The answer lies in the positions of threads that execute Line 8 rel-
ative to those that do not.
Figure 6.5 illustrates the execution of the revised kernel. During the first
iteration, all threads whose threadIdx.x values are less than half of the
size of the section execute Line 8. For a section of 512 elements, threads
0 through 255 execute the add statement during the first iteration, while
FIGURE 6.4
A kernel with less thread divergence.
102
CHAPTER 6 Performance Considerations


threads 256 through 511 do not. The pair-wise sums are stored in elements
0 through 255 after the first iteration. Because a warp consists of 32 threads
with consecutive threadIdx.x values, all threads in warps 0 through 7
execute the add statement, whereas warps 8 through 15 all skip the add
statement. Because all of the threads in each warp take the same path, there
is no thread divergence!
The kernel in Figure 6.4 does not completely eliminate the divergence
due to the if statement. The reader should verify that, starting with the
5th iteration, the number of threads that execute Line 8 will fall below
32. That is, the final 5 iterations will have only 16, 8, 4, 2, and 1 threads
performing the addition. This means that the code will still have divergence
in these iterations.
6.2 GLOBAL MEMORY BANDWIDTH
One of the most important dimensions of CUDA kernel performance is
accessing data in the global memory. CUDA applications exploit massive
data parallelism; that is, CUDA applications typically process a massive
amount of data from the global memory within a short period of time.
In Chapter 5, we discussed tiling techniques that utilize shared memories
to reduce the total amount of data that must be accessed by a collection
of threads in the thread block. In this chapter, we will further discuss mem-
ory coalescing techniques that can more effectively move data from the
Thread 0 Thread 1 Thread 2
Thread 14 Thread 15
0
1
2
3
…
253
255
254
258
257
256
…
0+256
255+511
1
2
3
FIGURE 6.5
Execution of the revised algorithm.
103
6.2 Global Memory Bandwidth


global memory into shared memories and registers. Memory coalescing
techniques are often used in conjunction with tiling techniques to allow
CUDA devices to reach their performance potential by more efficiently
utilizing the global memory bandwidth.3
Global memory in a CUDA system is typically implemented with
dynamic random access memories (DRAMs). Data bits are stored in
DRAM cells, which are very weak capacitors, where the presence or
absence of a tiny amount of electrical charge distinguishes between 0 and
1. Reading data from a DRAM cell that contains a 1 requires the weak
capacitor to share its tiny amount of charge to a sensor and set off a detec-
tion mechanism that determines whether a sufficient amount of charge is
present in the capacitor. Because this is a very slow process, modern
DRAMs use a parallel process to increase their rate of data access. Each
time a location is accessed, many consecutive locations that includes the
requested location are accessed. Many sensors are provided in each DRAM
chip and they work in parallel, each sensing the content of a bit within these
consecutive locations. Once detected by the sensors, the data from all of
these consecutive locations can be transferred at very high speed to the pro-
cessor. If an application can make use of data from multiple, consecutive
locations before moving on to other locations, the DRAMs can supply the
data at a much higher rate than if a truly random sequence of locations
was accessed. To achieve anywhere close to the advertised peak global
memory bandwidth, a kernel must arrange its data accesses so that each
request to the DRAMs is for a large number of consecutive DRAM
locations.
Recognizing the organization of modern DRAMs, the G80/GT200
designs employ a technique that allows the programmers to achieve high
global memory access efficiency by organizing memory accesses of threads
into favorable patterns. This technique takes advantage of the fact that
threads in a warp execute the same instruction at any given point in time.
When all threads in a warp execute a load instruction, the hardware detects
whether the threads access consecutive global memory locations. That is,
3As we will discuss in Chapter 12, future CUDA devices will likely have a large on-chip
cache for global memory data. Such a cache will automatically coalesce more of the ker-
nel access patterns and reduce the need for programmers to manually rearrange their
access patterns; however, with more than 100 million current and previous-generation
CUDA devices in use, application programmers will still find coalescing techniques
useful in the foreseeable future.
104
CHAPTER 6 Performance Considerations


the most favorable access pattern is achieved when the same instruction for
all threads in a warp accesses consecutive global memory locations. In this
case, the hardware combines, or coalesces, all of these accesses into a con-
solidated access to consecutive DRAM locations. For example, for a given
load instruction of a warp, if thread 0 accesses global memory location N,4
thread 1 accesses location N þ 1, thread 2 accesses location N þ 2, etc.,
then all of these accesses will be coalesced, or combined into a single
request for all consecutive locations when accessing the DRAMs. Such coa-
lesced access allows the DRAMs to deliver data at a rate close to the peak
global memory bandwidth.
Figure 6.6 illustrates the favorable versus unfavorable CUDA program
matrix data access patterns for memory coalescing. Figure 6.6A illustrates
the data access pattern of a loop where each thread reads a row of matrix
Md. Assume that threads in a warp read adjacent rows; that is, during iter-
ation 0, threads in a warp read element 0 of rows 0 through 31. During iter-
ation 1, these same threads read element 1 of rows 0 through 31. None of
the accesses will be coalesced. A more favorable access pattern is shown
in Figure 6.6B, where each thread reads a column of Nd. During iteration
0, threads in warp 0 reads element 0 of columns 0 through 31. All of these
accesses will be coalesced. In order to understand why the pattern in
Figure 6.6B is more favorable than that in Figure 6.6A, we need to under-
stand how these matrix elements are placed into the global memory.
Nd
Not coalesced
Thread 1
A
B
WIDTH
Thread 2
Coalesced
Md
WIDTH
FIGURE 6.6
Memory access patterns for coalescing.
4N is also required to be aligned to 16-word boundaries; that is, the lower 6 bits of N
should all be 0 bits. We will discuss techniques that address this alignment requirement
in Chapter 9.
105
6.2 Global Memory Bandwidth


All locations in the global memory form a single, consecutive address
space such that every location in the global memory has a unique address.
This is analogous to a very long street where every house has a unique
address. For example, if the global memory contains 1024 locations, these
locations will be accessed by address 0 through 1023. The GT200 can have
up to 4 GB (232) locations; the addresses range from 0 to 232 – 1. All vari-
ables of a CUDA program are placed into this linear address space and will
be assigned an address.
As we showed in Chapter 3 (Figure 3.5), matrix elements in C and
CUDA are placed into the linearly addressed locations according to the
row major convention. That is, the elements of row 0 of a matrix are first
placed in order into consecutive locations. They are followed by the ele-
ments of row 1 of the matrix, and so on. In other words, all elements in a
row are placed into consecutive locations and entire rows are placed one
after another. The term row major refers to the fact that the placement of
data preserves the structure of rows; all adjacent elements in a row are
placed into consecutive locations in the address space. The row major con-
vention is illustrated in Figure 6.7 (same as Figure 3.5), where the 16 ele-
ments of 44 matrix M are placed into linearly addressed locations.
The four elements of row 0 are first placed in their order of appearance in
the row. Elements in row 1 are then placed, followed by elements of row 2,
followed by elements of row 3. It should be clear that M0,0 and M0,1,
M2,0
M1,0
M0,0
M0,1 M1,1
M0,2 M1,2
M0,3 M1,3
M
M
M0,0 M1,0 M2,0
Linearized order in increasing address
M3,0
M2,1 M3,1
M2,2 M3,2
M2,3 M3,3
M3,0 M0,1 M1,1 M2,1 M3,1 M0,2 M1,2 M2,2 M3,2 M0,3 M1,3 M2,3 M3,3
FIGURE 6.7
Placing matrix elements into linear order.
106
CHAPTER 6 Performance Considerations


although they appear to be consecutive in the 2D matrix, are placed four
locations away in the linearly addressed memory.
Now that we have reviewed the placement of matrix elements into
global memory, we are ready to discuss more about the favorable versus
unfavorable matrix data access patterns in Figure 6.6. Figure 6.8 shows a
small example of the favorable access pattern in accessing a 44 matrix.
The arrow in the top portion of Figure 6.8 shows the access pattern of the
kernel code for one thread. The accesses are generated by a loop where
threads in a warp access the 0th elements of the columns in the first itera-
tion. As shown in the bottom portion of Figure 6.8, these 0th elements
are in consecutive locations in the global memory. The bottom portion
also shows that these consecutive locations are accessed by the threads
T(0) through T(3). The hardware detects that these accesses are to consecu-
tive locations in the global memory and coalesces these accesses into a
consolidated access. This allows the DRAMs to supply data at a high rate.
Figure 6.9 shows an example of a matrix data access pattern that is not
coalesced. The arrow in the top portion of the figure shows that the kernel
code for each thread accesses elements of a row in sequence. The accesses
are generated by a loop where threads (T(0), T(1), T(2), T(3)) in the same
warp access the 0th elements (M0,0, M0,1, M0,2, M0,3) of the four rows dur-
ing the first iteration. As shown in the bottom portion of Figure 6.9, these
elements are in locations that are four elements away from each other.
M2,0
M1,1
M1,0
M0,0
M0,1
M3,0
M2,1 M3,1
M1,2
M0,2
M2,2 M3,2
M1,3
M0,3
M2,3 M3,3
Load iteration 1
Load iteration 2
…
M
T(0) T(1) T(2) T(3) T(0) T(1) T(0) T(3)
M2,0
M1,0
M0,0
M3,0
M1,1
M0,1
M2,1 M3,1
M1,2
M0,2
M2,2 M3,2
M1,3
M0,3
M2,3 M3,3
Access
direction in
kernel code
FIGURE 6.8
A coalesced access pattern.
107
6.2 Global Memory Bandwidth


The “Load iteration 1” box in the bottom portion shows how the threads
access these nonconsecutive locations in the first iteration. The hardware
will determine that accesses to these elements cannot be coalesced. As a
result, when a kernel loop iterates through a row, the accesses to global
memory are much less efficient than the case where a kernel iterates
through a column.
If the algorithm intrinsically requires a kernel code to iterate through
data within rows, one can use the shared memory to enable memory coa-
lescing. The technique is illustrated in Figure 6.10 for matrix multiplica-
tion. Each thread reads a row from Md, a pattern that cannot be
coalesced. Fortunately, a tiled algorithm can be used to enable coalescing.
As we discussed in Chapter 5, threads of a block can first cooperatively
load the tiles into the shared memory. Care can be taken to ensure that these
tiles are loaded in a coalesced pattern. Once the data are in shared memory,
they can be accessed on either a row basis or a column basis without any
performance penalty because the shared memories are implemented as
intrinsically high-speed, on-chip memory that does not require coalescing
to achieve high data access rate.
M2,0
M1,1
M1,0
M0,0
M0,1
M3,0
M2,1 M3,1
M1,2
M0,2
M2,2 M3,2
M1,3
M0,3
M2,3 M3,3
Load iteration 2
…
M
Load iteration 1
M2,0
M1,0
M0,0
M3,0
M1,1
M0,1
M2,1 M3,1
M1,2
M0,2
M2,2 M3,2
M1,3
M0,3
M2,3 M3,3
Access
direction in
kernel code 
T(0)
T(0)
T(1)
T(1)
T(2)
T(2)
T(3)
T(3)
FIGURE 6.9
An uncoalesced access pattern.
108
CHAPTER 6 Performance Considerations


We replicate Figure 5.7 here as Figure 6.11, where the matrix multipli-
cation kernel loads two tiles of matrices Md and Nd into the shared mem-
ory. Note that each thread in a thread block is responsible for loading one
Md element and one Nd element into Mds and Nds in each phase as
defined by the for loop in Line 8. Recall that there are TILE_WIDTH2
threads involved in each tile. The threads use
threadIdx.y and
threadIdx.y to determine the element of each matrix to load.
The Md elements are loaded in Line 9, where the index calculation for
each thread uses m to locate the left end of the tile. Each row of the tile is
then loaded by TILE_WIDTH threads whose threadIdx values differ in the
x dimension. Because these threads have consecutive threadIdx.x values,
they are in the same warp. Also, the index calculation Md[row * Width þ
m*TILE_WIDTH þ tx] makes these threads access elements in the same
row. The question is whether adjacent threads in the warp indeed access
adjacent elements in the row. Because all terms of the index m*TILE_WIDTH
þ tx are identical for all threads except for tx and all threads in a warp
have adjacent tx values. The hardware detects that these threads in the
Md
Md
Original
access
pattern
WIDTH
WIDTH
Copy into
scratchpad
memory
Tiled
access
pattern
Perform
multiplication
with scratchpad
values
Nd
Nd
FIGURE 6.10
Using shared memory to enable coalescing.
109
6.2 Global Memory Bandwidth


same warp access consecutive locations in the global memory and com-
bines them into a coalesced access.
In the case of Nd, all terms of the index (m*TILE_WIDTH þ ty)*Width þ
Col have the same value for all threads in the same warp except for the tx
term in Col. Note that all threads in the same warp have adjacent tx
values; therefore, adjacent threads in a warp access adjacent elements in a
row. The hardware detects that these threads in the same warp access con-
secutive location in the global memory and combine them into a coalesced
access.
The reader will find it useful to draw a picture based on the kernel code
in Figure 6.11 and identify the threadIdx.y and threadIdx.x values of
the threads that load each element of the tile. Lines 5, 6, 9, 10 in Figure 6.11
form a frequently used programming pattern for loading matrix elements
into shared memory in tiled algorithms. We would also like to encourage
the reader to analyze the data access pattern by the dot-product loop in
Lines 12 and 13. Note that the threads in a warp do not access consecutive
FIGURE 6.11
Tiled matrix multiplication kernel using shared memories.
110
CHAPTER 6 Performance Considerations


location of Mds. This is not a problem, as Mds is in shared memory, which
does not require coalescing to achieve high-speed data access.
6.3 DYNAMIC PARTITIONING OF SM RESOURCES
The execution resources in a streaming multiprocessor (SM) include regis-
ters, thread block slots, and thread slots. These resources are dynamically
partitioned and assigned to threads to support their execution. In Chapter
4, we have seen that each GT200 SM has 1024 thread slots, each of which
can accommodate one thread. These thread slots are partitioned and
assigned to thread blocks during runtime. If each thread block consists of
256 threads, the 1024 threads slots are partitioned and assigned to four
blocks. In this case, each SM can accommodate up to 4 thread blocks due
to limitations on thread slots. If each thread block contains 128 threads,
the 1024 thread slots are partitioned and assigned to 8 thread blocks.
The ability to dynamically partition the thread slots among thread blocks
makes the streaming multiprocessors versatile. They can either execute
many thread blocks, each of which consists of few threads, or execute a
few thread blocks, each of which consists of many threads. This is in con-
trast to a fixed partitioning method where each block receives a fixed
amount of resource regardless of their real needs. Fixed partitioning results
in wasted thread slots when a block has few threads and fails to support
blocks that require more thread slots than the fixed partition allows.
Dynamic partitioning of resources can result in subtle interactions
between resource limitations, which in turn can cause underutilization of
resources. Such interactions can occur between block slots and thread slots.
If each block has 64 threads, the 1024 thread slots can be partitioned and
assigned to 16 blocks; however, because there are only 8 block slots in each
SM, only 8 blocks will be allowed. This means that only 512 of the thread
slots will be utilized. To fully utilize both the block slots and thread slots,
one needs at least 128 threads in each block.
The register file is another dynamically partitioned resource. The num-
ber of registers in each CUDA device is not specified in the programming
model and varies across implementations. In the G80, there is an 8192-
entry register file in each SM. These registers are used to hold frequently
used programmer and compiler-generated variables to reduce their access
latency and to conserve memory bandwidth. As we mentioned in Chapter
5, the automatic variables declared in a CUDA kernel are placed into reg-
isters. Some kernels may use lots of automatic variables and others may
111
6.3 Dynamic Partitioning of SM Resources


use few of them. Thus, one should expect that some kernels require many
registers and some require fewer. By dynamically partitioning the registers
among blocks, the SM can accommodate more blocks if they require few
registers and fewer blocks if they require more registers. One does, how-
ever, need to be aware of potential interactions between register limitations
and other resource limitations.
In the matrix multiplication example, assume that the kernel code uses
10 registers per thread. If we have 1616 thread blocks, how many threads
can run on each SM? We can answer this question by first calculating the
number of registers needed for each block, which is 10  16  16 ¼
2560. The number of registers required by three blocks is 7680, which is
under the 8192 limit. Adding another block would require 10,240 registers,
which exceeds the limit; therefore, as shown in Figure 6.12A, the register
limitation allows 3 blocks that altogether have 768 threads to run on each
SM, which also fits within the limit of 8 block slots and 768 thread slots.
Now assume that the programmer declares another automatic variable in
the kernel and bumps the number of registers used by each thread to 11.
Assuming the same 1616 blocks, each block now requires 11  16 
16 ¼ 2816 registers. The number of registers required by 3 blocks is now
8448, which exceeds the register limitation. As shown in Figure 6.12B,
the SM deals with this situation by reducing the number of blocks by 1, thus
reducing the number of registered required to 5632. This, however, reduces
the number of threads running on an SM from 768 to 512; that is,
Thread contexts
Thread contexts
SP0
SP7
TB0
TB1
TB2
SP0
SP7
Insufficient
registers to allocate
3 blocks
32KB register file
Pre-“optimization”
A
B
Post-“optimization”
16KB shared memory
32KB register file
16KB shared memory
FIGURE 6.12
Interaction of resource limitations.
112
CHAPTER 6 Performance Considerations


by using 1 extra automatic variable, the program saw a 1/3 reduction in the
warp parallelism in G80 execution! This is sometimes referred to as a per-
formance cliff, where a slight increase in resource usage can result in
a dramatic reduction in parallelism and performance achieved. The reader
is referred to the CUDA Occupancy Calculator [NVIDIA 2009], which is
a downloadable Excel sheet that calculates the actual number of threads
running on each SM for a particular device implementation given the usage
of resources by a kernel.
In some cases, adding an automatic variable may allow the programmer
to improve the execution speed of individual threads by initiating time con-
suming memory accesses early, as we will explain in more detail in Section
6.4. The improvement within each thread may be sufficient to overcome the
loss of thread-level parallelism. For example, assume that in the original
kernel, there are four independent instructions between a global memory
load and its use. In the G80, each instruction takes 4 clock cycles to pro-
cess, so the 4 independent instructions give a 16-cycle slack for the memory
access. With a 200-cycle global memory latency, we need to have at least
200/(4  4) ¼ 14 warps available for zero-overhead scheduling to keep
the execution units fully utilized.
Assume that the additional register allows the programmer or the com-
piler to use a program transformation technique to increase the number of
independent instructions from 4 to 8. These independent instructions give
a 32-cycle slack for the memory access. With the same 200-cycle global
memory latency, we now need to have only 200/(4  8) ¼ 7 warps avail-
able for zero-overhead scheduling to keep the execution units fully utilized.
Even though we just reduced the number of blocks from 3 to 2, and thus the
number of warps from 24 to 16, we may have enough warps to fully utilize
the execution units in each SM. Thus, the performance may actually
increase! A programmer typically needs to experiment with each alternative
and choose the best performing code. This can be a labor-intensive, tedious
process. Ryoo et al. [Ryoo 2008] have proposed a methodology for automat-
ing the experimentation process to reduce the programming efforts required
to reach an optimal arrangement for each variety of CUDA hardware.
6.4 DATA PREFETCHING
One of the most important resource limitations for parallel computing in
general is that global memory has limited bandwidth in serving data
accesses, and these accesses take a long time to complete. The tiling
113
6.4 Data Prefetching


techniques for using shared memory address the problem of limited global
memory bandwidth. The CUDA threading model tolerates long memory
access latency by allowing some warps to make progress while others wait
for their memory access results. This is a very powerful mechanism, but it
may not be sufficient in some cases where all threads are waiting for their
memory access results. Such a situation can arise if all threads have a very
small number of independent instructions between memory access instruc-
tions and the consumer of the data accessed.
A useful, complementary solution to the problem is to prefetch the next
data elements while consuming the current data elements, which increases
the number of independent instructions between the memory accesses and
the consumers of the data accessed. Prefetch techniques are often combined
with tiling to simultaneously address the problems of limited bandwidth
and long latency. We show such a combined approach in Figure 6.13.
The algorithm in Figure 6.13A corresponds to the tiled matrix multipli-
cation kernel in Figure 6.10. Lines 9 and 10 in Figure 6.11 correspond to
“Load current tile to shared memory” in Figure 6.13A. This is the part that
loads data from global memory into shared memory. The statement in
Line 9 actually has two parts. The first part loads an Md element from
a global memory location into a register. The second part stores the regis-
ter content into a shared memory location. Note that there are no indepen-
dent instructions between these two parts. The warps that load their
Load first tile from global memory into
       registers
Loop {
Deposit tile from registers to shared
       memory
__syncthreads()
Load next tile from global memory into
       registers
Compute current tile
syncthreads()
__
}
Loop {
Load current tile to shared
    memory
__syncthreads()
Compute current tile
syncthreads()
__syncthreads()
}
Without prefetching
A
B
With prefetching
FIGURE 6.13
Data prefetching.
114
CHAPTER 6 Performance Considerations


current tiles will likely need to wait for a long time before they can com-
pute the current tile; therefore, we will likely need a lot of warps to keep
the floating-point units busy.
Figure 6.13B shows a prefetch version of a matrix multiplication kernel.
Before we enter the while loop, we load the first tile into registers. Once we
enter the loop, we move the loaded data into shared memory. Because this is
a consumer of the loaded data, the threads will likely remain inactive, wait-
ing for their loaded data while other threads make progress. As data arrive,
warps are selected for execution, and they deposit the tile data from their reg-
isters to the shared memory. When all threads of a block complete depositing
their data, they pass the barrier synchronization point and begin to load the
next tile into their registers. The key is that the next tile data loaded are not
immediately consumed; rather, the current block is processed from the
shared memory by the dot-product loop of Lines 12 and 13 in Figure 6.11.
When the loop iterates, the “next tile” in the current iteration becomes
the “current tile” of the next iteration. Thus, the deposit of the “current tile”
into the shared memory corresponds to the “next tile” loaded in the previ-
ous iteration. The execution of the dot-product loop provides many inde-
pendent instructions between the two parts. This reduces the amount of
time the threads will have to wait for their global memory access data.
We would like to encourage the reader to revise the kernel in Figure 6.11
to use prefetch. In addition to using twice the amount of shared memory,
data prefetch also uses two additional automatic variables (registers).
As we discussed in Section 6.3, using additional registers can reduce the
number of blocks that can run on an SM; however, this technique can still
win if it significantly reduces the amount of time each thread waits for its
global memory load data.
6.5 INSTRUCTION MIX
In current-generation CUDA graphics processing units (GPUs), each pro-
cessor core has limited instruction processing bandwidth. Every instruction
consumes instruction processing bandwidth, whether it is a floating-
point calculation instruction, a load instruction, or a branch instruction.
Figure 6.14A shows the dot-product loop of the matrix multiplication
kernel. The loop incurs extra instructions to update loop counter k and per-
forms conditional branch at the end of each iteration. Furthermore, the use
of loop counter k to index the Ms and Ns matrices incurs address arithmetic
instructions. These instructions compete against floating-point calculation
115
6.5 Instruction Mix


instructions for the limited instruction processing bandwidth. For example,
the kernel loop in Figure 6.14A executes two floating-point arith-
metic instructions, one loop branch instruction, two address arithmetic
instructions, and one loop counter increment instruction. That is, only 1/3
of the instructions executed are floating-point calculation instructions. With
limited instruction processing bandwidth, this instruction mixture limits the
achievable performance to no more than 1/3 of the peak bandwidth.
A commonly used method to improve the instruction mix is to unroll the
loop, as shown in Figure 6.14B. Given a tile size, one can simply unroll all
the iterations and express the dot-product computation as one long multi-
ply–add expression. This eliminates the branch instruction and the loop
counter update. Furthermore, because the indices are constants rather than
k, the compiler can use the addressing mode offsets of the load instructions
to eliminate address arithmetic instructions. As a result, the long expression
can execute at close to peak performance!
Ideally, loop unrolling should be automatically done by the compiler.
This is one of the areas where compiler technology will likely be improved
rapidly in the near future. Until the tools mature, many programmers will
still unroll loops in their source code to achieve high performance.
6.6 THREAD GRANULARITY
An important algorithmic decision in performance tuning is the granularity
of threads. It is often advantageous to put more work into each thread and
use fewer threads. Such advantage arises when some redundant work exists
between threads. Figure 6.15 illustrates such an opportunity in matrix mul-
tiplication. The tiled algorithm in Figure 6.11 uses one thread to compute
FIGURE 6.14
Instruction mix considerations.
116
CHAPTER 6 Performance Considerations


one element of the output Pd matrix. This requires a dot product between
one row of Md and one column of Nd.
The opportunity for thread granularity adjustment comes from the fact
that multiple blocks redundantly load each Md tile. As shown in Figure 6.15,
the calculation of two Pd elements in adjacent tiles uses the same Md
row. With the original tiled algorithm, the same Md row is redundantly
loaded by the two blocks assigned to generate these two Pd tiles. One
can eliminate this redundancy by merging the two thread blocks into
one. Each thread in the new thread block now calculates two Pd elements.
This is done by revising the kernel so each two dot products are computed
by the kernel. Both dot products use the same Mds row but different Nds
bx
tx
0
1
2
Nd
01
TILE_WIDTH-1
2
E_WIDTH
E
ILE_WIDTH
WIDTH
TI
Md
0
0
TILE_WIDTH
TILE_WIDTH
TILE_WIDTH
by
2
1
TILE_WIDTH-1
1
15
WIDTH
WIDTH
2
Pd
Pdsub
Pdsub
ty
FIGURE 6.15
Increased thread granularity with rectangular tiles.
117
6.6 Thread Granularity


columns. This reduces the global memory access by 1/4. It also increases
the number of independent instructions in the case of a prefetch algorithm
in Figure 6.14, as there are two dot products calculated between the loading
of the tiles into registers and depositing these tiles into shared memories.
The reader is encouraged to write the new kernel.
The potential downside is that the new kernel now uses even more reg-
isters and shared memory. Thus, the number of blocks that can be running
on each SM may decrease. It also reduces the total number of thread blocks
by half, which may result in insufficient amount of parallelism for matrices
of smaller dimensions. For the G80/GT200, we found that combining four
adjacent horizontal blocks to compute for adjacent horizontal tiles gives
the best performance for a 20482048 matrix multiplication.
6.7 MEASURED PERFORMANCE AND SUMMARY
The combined effects of various performance-enhancement techniques on
the matrix multiplication kernel are shown in Figure 6.16. The techniques
covered are tiling, loop unrolling, data prefetching, and thread granularity.
The left side of the graph shows 88 tiling and the right side 1616. For
each tile size, we show the base code, the code after merging two blocks,
140
120
80
100
unroll 1
unroll 2
40
20
60
unroll 4
complete
unroll
0
normal
normal
normal
normal
normal
normal
Cannot run
prefetch
prefetch
prefetch
prefetch
prefetch
prefetch
Optimizations
GFLOPS
11
12
14
11
12
14
88 tiles
1616 tiles
FIGURE 6.16
Measured performance with various techniques.
118
CHAPTER 6 Performance Considerations


and the code after merging four blocks in granularity adjustment.
Within each granularity, we show unrolling effects and prefetching effects.
We can make at least four observations.
First, the tile size plays a major role in performance. Until the tile size
reaches 1616, neither loop unrolling nor data prefetch helps. This is
reflected by the fact that all eight bars in each granularity bracket are of
the same height. For small tile sizes such as 88, the saturated global
memory bandwidth so severely limits the execution performance that
transformations such as loop unrolling and data prefetching simply do
not matter. On the other hand, because granularity adjustment can reduce
global memory accesses, one should expect that it should improve per-
formance. That is, 12 rectangular tiling reduces the global memory
access by 1/4 and resulted and 14 tiling by 3/8. Note that 18 would
have reduced the global traffic by only 7/16, a diminishing return that
makes it much less attractive than using a larger tile size. The reductions
in global memory accesses indeed help improve the performance shown in
Figure 6.16.
Second, when the tile size becomes sufficiently large (1616, in this
case) to alleviate the saturation of global memory bandwidth, loop unrolling
and data prefetching become much more important. In most cases,
completely unrolling the loop can result in more than 20% performance
improvement.
The third observation is that, although data prefetching is very beneficial
for 11 tiling, it does not help much for 12 rectangular tiling. In fact, for
14 rectangular tiling, the register usage by one 1616 block of the data
prefetching kernel exceeds the total number of registers in the SM. This
makes the code not executable in the G80! This is a good illustration of
the fact that, as one applies multiple techniques to a kernel, these techni-
ques will likely interact by reducing the resources available to other
techniques.
Finally, the appropriate combinations of performance tuning techni-
ques can make a tremendous difference in the performance achieved by
the matrix multiplication kernel. In Figure 6.16, the speed of the kernel
executing on the G80 increased from 18 gigaflops to 120 GFLOPS; how-
ever, the programming efforts required to search through these combina-
tions is currently quite large. See Ryoo et al. [RRB2008] for a more
extensive study of performance enhancement effects. Much work is being
done in both academia and industry to reduce the amount of programming
efforts needed to achieve these performance improvements with automa-
tion tools.
119
6.7 Measured Performance and Summary


6.8 EXERCISES
6.1
The kernels in Figure 6.2 and 6.4 are wasteful in their use of threads;
half of the threads in each block never execute. Modify the kernels to
eliminate such waste. Give the relevant execute configuration
parameter values at the kernel launch. Is there a cost in terms of extra
arithmetic operation needed? Which resource limitation can be
potentially addressed with such modification? Hints: Line 2 and/or
Line 4 can be adjusted in each case, and the number of elements in the
section may increase.
6.2
Compare the modified kernels you wrote for Exercise 6.1. Which
modification introduced fewer additional arithmetic operations?
6.3
Write a complete kernel based on Exercise 6.1 by: (1) adding the
statements that load a section of the input array from global memory
to shared memory, (2) using blockIdx.x to allow multiple blocks to
work on different sections of the input array, and (3) writing the
reduction value for the section to a location according to the
blockIdx.x so all blocks will deposit their section reduction value to
the lower part of the input array in global memory.
6.4
Design a reduction program based on the kernel you wrote for
Exercise 6.3. The host code should: (1) transfer a large input array
to the global memory, and (2) use a loop to repeatedly invoke the
kernel you wrote for Exercise 6.3 with adjusted execution
configuration parameter values so the reduction result for the input
array will eventually be produced.
6.5
For the matrix multiplication kernel in Figure 6.11, draw the access
patterns of threads in a warp of Lines 9 and 10 for a small 1616
matrix size. Calculate the tx values and ty values for each thread in a
warp and use these values in the Md and Nd index calculations in
Lines 9 and 10. Show that the threads indeed access consecutive Md
and Nd locations in global memory during each iteration.
6.6
Write a matrix multiplication kernel function that corresponds to the
design illustrated in Figure 6.15.
6.7
The following scalar product code tests your understanding of the
basic CUDA model. The following code computes 1024 dot
products, each of which is calculated from a pair of 256-element
120
CHAPTER 6 Performance Considerations


vectors. Assume that the code is executed on the G80. Use the code to
answer the questions that follow.
1
#define VECTOR_N 1024
2
#define ELEMENT_N 256
3
const int DATA_N
¼ VECTOR_N * ELEMENT_N;
4
const int DATA_SZ
¼ DATA_N * sizeof(float);
5
const int RESULT_SZ
¼ VECTOR_N * sizeof(float);
. . .
6
float *d_A, *d_B, *d_C;
. . .
7
cudaMalloc((void **)&d_A, DATA_SZ);
8
cudaMalloc((void **)&d_B, DATA_SZ);
9
cudaMalloc((void **)&d_C, RESULT_SZ);
. . .
10
scalarProd<<<VECTOR_N, ELEMENT_N>>>(d_C, d_A, d_B, ELEMENT_N);
11
12
__global__ void
13
scalarProd(float *d_C, float *d_A, float *d_B, int ElementN)
14
{
15
__shared__ float accumResult[ELEMENT_N];
16
//Current vectors bases
17
float *A ¼ d_A þ ElementN * blockIdx.x;
18
float *B ¼ d_B þ ElementN * blockIdx.x;
19
int tx ¼ threadIdx.x;
20
21
accumResult[tx] ¼ A[tx] * B[tx];
22
23
for(int stride ¼ ElementN /2; stride > 0; stride >>¼ 1)
24
{
25
__syncthreads();
26
if(tx < stride)
27
accumResult[tx] þ¼ accumResult[stride þ tx];
28
}
30
d_C[blockIdx.x] ¼ accumResult[0];
31
}
a.
How many threads are there in total?
b.
How many threads are there in a warp?
c.
How many threads are there in a block?
d.
How many global memory loads and stores are done for each
thread?
121
6.8 Exercises


e.
How many accesses to shared memory are done for each block? (4
pts.)
f.
List the source code lines, if any, that cause shared memory bank
conflicts. (2 pts.)
g.
How many iterations of the for loop (Line 23) will have branch
divergence? Show your derivation.
h.
Identify an opportunity to significantly reduce the bandwidth
requirement on the global memory. How would you achieve this?
How many accesses can you eliminate?
6.8
In Exercise 4.2, out of the possible range of values for BLOCK_SIZE,
for what values of BLOCK_SIZE will the kernel completely avoid
uncoalesced accesses to global memory?
6.9
In an attempt to improve performance, a bright young engineer
changed the CUDA code in Exercise 6.8 into the code below.
__shared__ float partialSum[];
unsigned int tid ¼ threadIdx.x;
for (unsigned int stride ¼ n>>1; stride >¼ 32; stride >>¼ 1) {
__syncthreads();
if (tid < stride)
shared[tid] þ¼ shared[tid þ stride];
}
__syncthreads();
if (tid < 32) { // unroll last 5 predicated steps
shared[tid] þ¼ shared[tid þ 16];
shared[tid] þ¼ shared[tid þ 8];
shared[tid] þ¼ shared[tid þ 4];
shared[tid] þ¼ shared[tid þ 2];
shared[tid] þ¼ shared[tid þ 1];
}
a.
Do you believe that the performance will improve on the G80?
Why or why not?
b.
Should the engineer receive a reward or a lecture? Why?
References and Further Reading
CUDA occupancy calculator. Santa Clara, CA: NVIDIA Corp. (http://news.
developer.nvidia.com/2007/03/cuda_occupancy_.html).
122
CHAPTER 6 Performance Considerations


Ryoo, S., Rodrigues, C. I., Baghsorkhi, S. S., & Stone, S. S. (2008). Optimization
principles and application performance evaluation of a multithreaded GPU
using CUDA. In Proceedings of the 13th ACM SIGPLAN Symposium on Prin-
ciples and Practice of Parallel Programming (pp. 73–82). Salt Lake City, UT.
Ryoo, S., Rodrigues, C. I., Stone, S. S., Baghsorkhi, S. S., Ueng, S. Z.,
Stratton, J. A., et al. (2008). Program pruning for a multithreaded GPU. In Code
generation and optimization: Proceedings of the Sixth Annual IEEE/ACM
International Symposium on code generation and optimization (pp. 195–204).
Boston, MA.
123
References and Further Reading


This page intentionally left blank
