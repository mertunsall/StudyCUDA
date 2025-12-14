# Chapter 10: Parallel Programming and Computational Thinking

CHAPTER
Parallel Programming and
Computational Thinking 10
CHAPTER CONTENTS
10.1 Goals of Parallel Programming........................................................................ 192
10.2 Problem Decomposition .................................................................................. 193
10.3 Algorithm Selection........................................................................................ 196
10.4 Computational Thinking.................................................................................. 202
10.5 Exercises....................................................................................................... 204
References and Further Reading ........................................................................... 204
INTRODUCTION
We have so far concentrated on the practical experience of parallel pro-
gramming, which consists of the CUDA programming model features,
performance and numerical considerations, and systematic case studies.
We will now switch gears to more abstract concepts. We will first general-
ize parallel programming into a process of decomposing a domain problem
into well-defined, coordinated work units that can each be realized with
efficient numerical methods and well-known algorithms. A programmer
with strong computational thinking skills not only analyzes but also trans-
forms the structure of a domain problem by determining which parts are
inherently serial, which parts are amenable to high-performance parallel
execution, and the tradeoffs involved in moving parts from the first cate-
gory to the second. With good problem decomposition, the programmer
has to select and implement algorithms that achieve an appropriate com-
promise among parallelism, computational efficiency, and memory band-
width consumption. A strong combination of domain knowledge and
computational thinking skills is often needed for creating successful
computational solutions to challenging domain problems. This chapter will
give the reader more insight into parallel programming and computational
thinking in general.
191


10.1 GOALS OF PARALLEL PROGRAMMING
Before we discuss the fundamental concepts of parallel programming, it is
important for us to first review the three main reasons why people adopt
parallel computing. The first goal is to solve a given problem in less time.
An investment firm, for example, may need to run a financial portfolio sce-
nario risk analysis package on all of its portfolios during after-trading
hours. Such an analysis may require 200 hours on a sequential computer;
however, the portfolio management process may require that analysis be
completed in 4 hours in order to make timely decisions based on the infor-
mation. Using parallel computing may speed up the analysis and allow it to
complete within the required time window.
The second goal of using parallel computing is to solve bigger problems
within a given amount of time. In our financial portfolio analysis example,
the investment firm may be able to run the portfolio scenario risk analysis
on its current portfolio within an acceptable time window using sequential
computing, but suppose the firm is planning on expanding the number of
holdings in its portfolio. The enlarged problem size would cause the run-
time of analysis under sequential computation to exceed the time window.
Parallel computing that reduces the runtime of the bigger problem size can
help accommodate the planned expansion to the portfolio.
The third goal of using parallel computing is to achieve better solutions for a
given problem and a given amount of time. The investment firm may have been
using an approximate model in its portfolio scenario risk analysis. Using a more
accurate model may increase the computational complexity and increase the
runtime based on sequential computing beyond the allowed window. A more
accurate model may require consideration of interactions between more types
of risk factors using a more numerically complex formula. Parallel computing
that reduces the runtime of the more accurate model may complete the analysis
within the allowed time window. In practice, the use of parallel computing may
be driven by a combination of these three goals.
It should be clear from our discussion that parallel computing is primar-
ily motivated by increased speed. The first goal is achieved by increased
speed in running the existing model on the current problem size. The sec-
ond goal is achieved by increased speed in running the existing model on
a larger problem size. The third goal is achieved by increased speed in run-
ning a more complex model on the current problem size. Obviously, the
increased speed through parallel computing can be used to achieve a com-
bination of these goals; for example, parallel computing can reduce the run-
time of a more complex model on a larger problem size.
192
CHAPTER 10 Parallel Programming and Computational Thinking


It should also be clear from our discussion that applications that are good
candidates for parallel computing typically involve large problem sizes and
high modeling complexity. That is, these applications typically process a large
amount of data, perform many iterations on the data, or both. For such a problem
to be solved with parallel computing, the problem must be formulated in such a
way that it can be decomposed into subproblems that can be safely solved at the
same time. Under such formulation and decomposition, the programmer writes
the code and organized data to solve these subproblems concurrently.
In Chapter 8, we presented a problem that is a good candidate for
parallel computing. The magnetic resonance imaging (MRI) reconstruction
problem involves a large amount of k-space sample data. Each k-space
sample datum is also used many times for calculating its contributions to
the reconstructed voxel data. For a reasonably high-resolution reconstruc-
tion, the sample data are used a very large number of times. We showed
that a good decomposition of the F
HD problem in MRI reconstruction is
to form subproblems that calculate the value of an F
HD element. All of
these subproblems can be solved in parallel with each other, and we use a
massive number of CUDA threads to solve them.
In Chapter 9, we presented another problem that is a good candidate for
parallel computing. Figure 9.11 further showed that the electrostatic potential
calculation problem should be solved with a massively parallel CUDA device
only if there are 400 or more atoms. A realistic molecular dynamic system
model typically involves at least hundreds of thousands of atoms and millions
of energy grid points. The electrostatic charge information of each atom is
used many times in calculating its contributions to the energy grid points.
We showed that a good decomposition of the electrostatic potential calculation
problem is to form subproblems to calculate the energy value of each grid
point. Once again, all of these subproblems can be solved in parallel with each
other, and we use a massive number of CUDA threads to solve them.
The process of parallel programming can typically be divided into four
steps: problem decomposition, algorithm selection, implementation in a
language, and performance tuning. The last two steps were the focus of
previous chapters. In the next two sections, we will discuss the first two
steps both generally and in depth.
10.2 PROBLEM DECOMPOSITION
Finding parallelism in large computational problems is often conceptually
simple but can turn out to be challenging in practice. The key is to identify
the work to be performed by each unit of parallel execution (a thread in CUDA)
193
10.2 Problem Decomposition


so the inherent parallelism of the problem is well utilized. For example,
in the electrostatic potential map calculation problem, it is clear that all atoms
can be processed in parallel and all energy grid points can be calculated in
parallel; however, one must take care when decomposing the calculation
work into units of parallel execution, which will be referred to as threading
arrangement. As we discussed in Section 9.2, the decomposition of the elec-
trostatic potential map calculation problem can be atom centric or grid
centric. In an atom-centric threading arrangement, each thread is responsible
for calculating the effect of one atom on all grid points. In contrast, a grid-
centric threading arrangement uses each thread to calculate the effect of all
atoms on a grid point.
Both threading arrangements lead to similar levels of parallel execution
and the same execution results, but they can exhibit very different perfor-
mance in a given hardware system. The grid-centric arrangement has a
memory access behavior called gather, where each thread gathers or col-
lects the effect of input atoms into a grid point. This is a desirable arrange-
ment in CUDA devices because the threads can accumulate their results in
their private registers. Also, multiple threads share input atom values and
can effectively use constant memory caching or shared memory to conserve
global memory bandwidth.
The atom-centric arrangement, on the other hand, exhibits a memory
access behavior called scatter, where each thread scatters, or distributes,
the effect of an atom into grid points. This is an undesirable arrangement
in CUDA devices, because the multiple threads can write into the same grid
point at the same time. The grid points must be stored in a memory that can
be written by all the threads involved. Atomic operations must be used to
prevent race conditions and loss of value during simultaneous writes to a
grid point by multiple threads. These atomic operations are much slower
than the register accesses used in the grid-centric arrangement.
A real application often consists of multiple modules that work together.
The electrostatic potential map calculation is one such module in molecular
dynamics applications. Figure 10.1 shows an overview of major modules of a
molecular dynamics application. For each atom in the system, the application
needs to calculate the various forms of forces—vibrational, rotational, and non-
bonded—that are exerted on the atom. Each form of force is calculated by a dif-
ferent method. At the high level, a programmer needs to decide how the work is
organized. Note that the amount of work can vary dramatically between these
modules. The nonbonded force calculation typically involves interactions
among many atoms and incurs much more calculation than the vibrational
and rotational forces; therefore, these modules tend to be realized as separate
194
CHAPTER 10 Parallel Programming and Computational Thinking


passes over the force data structure. The programmer needs to decide if each
pass is worth implementing in a CUDA device. For example, the programmer
may decide that the vibrational and rotational force calculations do not involve
a sufficient amount of work to warrant execution on a device. Such a decision
would lead to a CUDA program that launches a kernel that calculates nonbond-
ing forces for all the grid points while continuing to calculate the vibrational
and rotational forces for the grid points on the host. The module that updates
atomic positions and velocities may also run on the host. It first combines the
vibrational and rotational forces from the host and the nonbonding forces
from the device. It then uses the combined forces to calculate the new atomic
positions and velocities.
The portion of work done by the device will ultimately decide the appli-
cation-level speedup achieved by parallelization. Assume, for example, that
the nonbonding force calculation accounts for 95% of the original sequen-
tial execution time, and it is accelerated by 100 using a CUDA device.
Further assume that the rest of the application remains on the host and
receives no speedup. The application-level speedup is 1/[5% þ (95%/
100)] ¼ 1/(5% þ 0.95%) ¼ 1/(5.95%) ¼ 17. This is a demonstration of
Amdahl’s law: The application speedup due to parallel computing is limited
by the sequential portion of the application. In this case, even though the
sequential portion of the application is quite small (5%), it limits the appli-
cation level speedup to 17 even though the nonbonding force calculation
has a speedup of 100. This example illustrates a major challenge in
decomposing large applications, in that the accumulated execution time of
small activities that are not worth parallel execution on a CUDA device
can become a limiting factor in the speedup seen by the end users.
Neighbor list
Vibrational and
rotational forces
Nonbonded force
Next time step
Update atomic positions and velocities
FIGURE 10.1
Major tasks of a molecular dynamics application.
195
10.2 Problem Decomposition


Amdahl’s law often motivates task-level parallelization. Although some
of these smaller activities do not warrant fine-grained massive parallel exe-
cution, it may be desirable to execute some of these activities in parallel
with each other when the dataset is large enough. This could be achieved
by using a multicore host and executing each such task in parallel. This is
a illustration of Gustafson’s Law, which states that any sufficiently large
problem can be effectively parallelized. When the data set is large enough
and the more demanding calculation has been parallelized, one can effec-
tively parallelize the less demanding calculation. Alternatively, we could
try to simultaneously execute multiple small kernels, each corresponding
to one task. The current CUDA devices do not support such parallelism,
but the next-generation devices will.
An alternative approach to reducing the effect of sequential tasks is to
exploit data parallelism in a hierarchical manner. In a typical Message Pass-
ing Interface (MPI) implementation, a molecular dynamics application
would typically distribute large chunks of the spatial grids and their asso-
ciated atoms to nodes of a networked computing cluster. By using the host
of each node to calculate the vibrational and rotational force for its chunk
of atoms, we can achieve speedup for these lesser modules. Each node
can use a CUDA device to calculate the nonbonding force at higher-level
of speedup. The nodes will need to exchange data to accommodate forces
that go across chunks and atoms that move across chunk boundaries.
Details of MPI programming is beyond the scope of this book. The main
point here is that MPI and CUDA can be used in a complementary way
in applications to achieve a higher level of speed with large datasets.
10.3 ALGORITHM SELECTION
An algorithm is a step-by-step procedure where each step is precisely stated
and can be carried out by a computer. An algorithm must exhibit three
essential properties: definiteness, effective computability, and finiteness.
Definiteness refers to the notion that each step is precisely stated; there is
no room for ambiguity as to what is to be done. Effective computability
refers to the fact that each step can be carried out by a computer. Finiteness
means that the algorithm must be guaranteed to terminate.
Given a problem, we can typically come up with multiple algorithms to
solve the problem. Some require fewer steps to compute than others; some
allow higher degrees of parallel execution than others; and some consume
less memory bandwidth than others. Unfortunately, there is often not a single
196
CHAPTER 10 Parallel Programming and Computational Thinking


algorithm that is better than others in all three aspects. Given a problem and a
decomposition strategy, a parallel programmer often needs to select an algo-
rithm that achieves the best compromise for a given hardware system.
In our matrix multiplication example, we decided to decompose the
matrix–matrix multiplication problem by having each thread compute the
dot product for an output element. Given this decomposition, we presented
two different algorithms. The algorithm in Section 3.5 is a straightforward
algorithm where every thread simply performs an entire dot product.
Although the algorithm fully utilizes the parallelism available in the decom-
position, it consumes too much global memory bandwidth. In Section 5.3,
we introduced tiling, an important algorithm strategy for conserving mem-
ory bandwidth. Note that the tiled algorithm partitions the dot products into
phases. All threads involved in a tile must synchronize with each other so
they can collaboratively load the tile of input data into the shared memory
and collectively utilize the loaded data before they move on to the next
phase. As we showed in Figure 5.7, the tiled algorithm requires each thread
to execute more statements and incur more overhead in indexing the input
arrays than the original algorithm; however, it runs much faster because it
consumes much less global memory bandwidth. In general, tiling is one
of the most important algorithm strategies for matrix applications to
achieve high performance.
As we demonstrated in Sections 6.6 and 9.3, we can systematically
merge threads to achieve higher levels of instruction and memory access
efficiency. In Section 6.6, threads that handle in the same columns of neigh-
boring tiles are combined into a new thread. This allows the new thread to
access each Md element once in calculating multiple dot products, thus
reducing the number of address calculation and memory load instructions
executed. It also further reduces the consumption of global memory band-
width. The same technique, when applied to the DCS kernel, further
reduces the number of distance calculations while achieving a similar
reduction in address calculations and memory load instructions.
One can often come up with even more aggressive algorithm strategies.
An important algorithm strategy known as cutoff binning can significantly
improve the execution efficiency of grid algorithms by sacrificing a small
amount of accuracy. This is based on the observation that many grid calcu-
lation problems are based on physical laws where numerical contributions
from particles or samples that are far away from a grid point can be
negligible. This is illustrated for the electrostatic potential calculation in
Figure 10.2. Figure 10.2(a) shows the direct summation algorithms dis-
cussed in Chapter 9. Each grid point receives contributions from all atoms.
197
10.3 Algorithm Selection


Whereas this is a very parallel approach and achieves excellent speedup
over CPU-only execution for moderate-sized energy grid systems, it does
not scale well for very large energy-grid systems where the number of
atoms increases proportional to the volume of the system. The amount of
computation increases with the square of the volume. For large-volume
systems, such an increase makes the computation excessively long even
for massively parallel devices.
In practice, we know that each grid point needs to receive contributions
from atoms that are close to it. The atoms that are far away from a grid
point will have negligible contribution to the energy value at the grid point
because the contribution is inversely proportional to the distance. Fig-
ure 10.2(b) illustrates this observation with a circle drawn around a grid
point. The contributions to the grid point energy from atoms outside the
large shaded circle are negligible. If we can devise an algorithm where each
grid point only receives contributions from atoms within a fixed radius of
its coordinate (1), the computational complexity of the algorithm would be
reduced to linearly proportional to the volume of the system. This would
Direct summation
At each grid point, sum the
electrostatic potential from
all charges
Cutoff summation
Electrostatic potential from
nearby charges summed;
spatially sort charges first
Cutoff summation using
direct summation kernel
Spatially sort charges into
bins; adapt direct
summation to process a bin
A
B
C
FIGURE 10.2
Cutoff summation algorithm.
198
CHAPTER 10 Parallel Programming and Computational Thinking


make the computation time of algorithm linearly proportional to the volume
of the system. Such algorithms have been used extensively in sequential
computation.
In sequential computing, a cutoff algorithm handles one atom at a time.
For each atom, the algorithm iterates through the grid points that fall within
a radius of the atom’s coordinate. This is a straightforward procedure, as the
grid points are in an array that can be easily indexed as a function of their
coordinates; however, this simple procedure does not carry easily to parallel
execution. The reason is what we discussed in Section 10.2: The atom-
centric decomposition does not work well due to it scatter memory access
behavior.
We need to find a cutoff binning algorithm based on the grid-centric
decomposition, where each thread calculates the energy value at one grid
point. Fortunately, there is a well-known approach to adapting a direct
summation algorithm, such as the one in Figure 9.5, into a cutoff binning
algorithm. Rodrigues et al. [Rodrigues 2008] presented such an algorithm
for the electrostatic potential problem.
The key idea of the algorithm is to first sort the input atoms into bins
according to their coordinates. Each bin corresponds to a box in the grid
space, and it contains all atoms whose coordinates fall into the box. We
define a neighborhood of bins for a grid point to be the collection of bins
that contain all the atoms that can contribute to the energy value of a grid
point. If we have an efficient way to manage neighborhood bins for all grid
points, we can calculate the energy value for a grid point by examining the
neighborhood bins for the grid point. This is illustrated in Figure 10.2(c).
Although Figure 10.2 shows only one layer of bins that immediately sur-
round the bin containing a grid point as its neighborhood, a real algorithm
will typically have multiple layers of bins in a grid’s neighborhood. In this
algorithm, all threads iterate through their own neighborhoods. They use
their block and thread indices to identify the appropriate bins. Note that
some of the atoms in the surrounding bins may not fall into the radius;
therefore, when processing an atom, all threads need to check if the atom
falls into its radius. This can cause some control divergence among threads
in a warp.
The main source of improvement in computational efficiency comes
from the fact that each thread now examines a much smaller set of atoms
in a large grid system. This, however, makes constant memory much less
attractive for holding the atom information. Because all thread blocks will
be accessing different neighborhoods, it is not likely that the limited-size
constant memory will be able to hold all the atoms that are needed by all
199
10.3 Algorithm Selection


active thread blocks. This motivates the use of global memory to hold a
much larger set of atoms. To mitigate the bandwidth consumption, threads
in a block collaborate in loading the atom information in the common
neighborhood into the shared memory. All threads then examine the atoms
out of shared memory. The reader is referred to Rodrigues et al. [Rodrigues
2008] for more details of this algorithm.
One subtle issue with binning is that bins may end up with different
numbers of atoms. Because the atoms are statistically distributed in the grid
system, some bins may have lots of atoms and some bins may end up with
no atom at all. In order to guarantee memory coalescing, it is important that
all bins are of the same size and aligned at appropriate coalescing bound-
aries. To accommodate the bins with the largest number of atoms, we
would need to make the size of all other bins the same size. This would
require us to fill many bins with dummy atoms whose electrical charge is
0, which causes two negative effects. First, the dummy atoms still occupy
global memory and shared memory storage, and they consume data-transfer
bandwidth to the device. Second, the dummy atoms extend the execution
time of the thread blocks whose bins have few real atoms.
A well-known solution is to set the bin size at a reasonable level, typi-
cally much smaller than the largest possible number of atoms in a bin.
The binning process maintains an overflow list. When processing an atom,
if the atom’s home bin is full, the atom is added to the overflow list instead.
After the device completes a kernel, the result grid point energy values are
transferred back to the host. The host executes a sequential cutoff algorithm
on the atoms in the overflow list to complete the missing contributions from
these overflow atoms. As long as the overflow atoms account for a small
percentage of the atoms, the additional sequential processing of the over-
flow atoms is typically negligible. One can also design the kernel so each
kernel invocation calculates the energy values for a subvolume of grid
points. After each kernel completes, the host launches the next kernel and
processes the overflow atoms for the completed kernel. Thus, the host will
be processing the overflow atoms while the device executes the next kernel.
This approach can hide most if not all of the delays in processing overflow
atoms, as it is done in parallel with the execution of the next kernel.
Figure 10.3 shows a comparison of scalability and performance of the
various electrostatic potential map algorithms. Note that the CPU-SSE3
curve is based on a sequential cutoff algorithm. For a map with small
volumes (around 1000 A˚ 3), the host (CPU with SSE) executes faster than
the direct summation kernel shown in Figure 9.9. For moderate volumes
(between 2000 and 500,000 A˚ 3), the DCS kernel performs significantly
200
CHAPTER 10 Parallel Programming and Computational Thinking


better than the host due to its massive execution. As we anticipated, the
DCS
kernel
scales
poorly
when
the
volume
size
reaches
about
1,000,000 A˚ 3 and runs longer than the sequential algorithm on the CPU.
Figure 10.3 also shows the runtime of three binned cutoff algorithms.
The LargeBin algorithm is a straightforward adaptation of the DCS kernel
for cutoff. The kernel is designed to process a subvolume of the grid points.
Before each kernel launch, the CPU transfers all atoms that are in the com-
bined neighborhood of all the grid points in the subvolume. These atoms
are still stored in the constant memory. All threads examine all atoms in
the joint neighborhood. The advantage of the kernel is its simplicity. It is
essentially the same as the DCS kernel with a preselected neighborhood
of atoms. Note that the LargeBin approach performs reasonably well for
moderate volumes and scales well for large volumes.
The SmallBin algorithm allows the threads running the same kernel to
process different neighborhoods of atoms. This is the algorithm that uses
global memory and shared memory for storing atoms. The algorithm
achieves higher efficiency than the LargeBin algorithm because each thread
needs to examine a smaller number of atoms. For moderate volumes (e.g.,
around 8000 A˚ 3), the LargeBin algorithm slightly outperforms SmallBin.
The reason is that the SmallBin algorithm does incur more instruction
1000
100
10
1
0.1
0.01
1000
Execution time (s)
8000
Volume of potential map (Å3)
64,000
8106
1106
0.001
Same scalability
among all cutoff
implementations
CPU-SSE3
LargeBin
SmallBin
SmallBin-Overlap
DirectSum
FIGURE 10.3
Scalability and performance of various algorithms for calculating electrostatic
potential map.
201
10.3 Algorithm Selection


overhead for loading atoms from global memory into shared memory. For a
moderate volume, the entire system has a limited number of atoms. The
ability to examine a smaller number of atoms does not provide sufficient
advantage to overcome the additional instruction overhead; however, the
difference is so small at 8000 A˚ 3 that the SmallBin algorithm is still a clear
winner across all volume sizes. The SmallBin-Overlap algorithm overlaps
the sequential overflow atom processing with the next kernel execution. It
provides a slight but noticeable improvement in runtime over SmallBin.
The SmallBin-Overlap algorithm achieves a 17 speedup for an efficiently
implemented sequential CPU-SSE cutoff algorithm and maintains the same
scalability for large volumes.
In summary, we have discussed the main dimensions of algorithm selec-
tion. The key lesson is that, given a problem decomposition decision, the
programmer will typically have to select from a variety of algorithms.
Some of these algorithms achieve different tradeoffs while maintaining
the same numerical accuracy. Others involve sacrificing some level of
accuracy to achieve much more scalable runtimes. The cutoff strategy is
perhaps the most popular of such strategies. Even though we introduced
cutoff in the context of electrostatic potential map calculation, it is used
in many domains, including ray tracing in graphics and collision detection
in games.
10.4 COMPUTATIONAL THINKING
Computational thinking is arguably the most important aspect of parallel
application development [Wing 2006]. We define computational thinking
as the thought process of formulating domain problems in terms of compu-
tation steps and algorithms. Like any other thought processes and problem-
solving skills, computational thinking is an art. As we mentioned in the
Introduction in Chapter 1, we believe that computational thinking is best
taught with an iterative approach, where students bounce back and forth
between practical experience and abstract concepts.
The electrostatic potential map example used in Chapters 9 and 10
serves as a good example of computational thinking. In order to develop
an efficient parallel application that solves the electrostatic potential map
problem, one must come up with a good high-level decomposition of the
problem. As we showed in Sections 8.3, 9.2, and 10.2, one must have a
clear understanding of the desirable (gather in CUDA) and undesirable
(scatter in CUDA) memory access behaviors to make a wise decision.
202
CHAPTER 10 Parallel Programming and Computational Thinking


Given a problem decomposition, the parallel programmer faces a poten-
tially overwhelming task of designing algorithms to overcome major
challenges in parallelism, execution efficiency, and memory bandwidth
consumption. There is a very large volume of literature on a wide range of
algorithm techniques that can be difficult to understand. It is beyond the scope
of this book to provide comprehensive coverage of the available techniques,
but we did discuss a substantial set of techniques that have broad applicabil-
ity. Although these techniques are based on CUDA, they help the readers
build up the foundation for computational thinking in general. We believe that
humans understand best when we learn from the bottom up. That is, we must
first learn the concepts in the context of a particular programming model,
which provides us with solid footing, before we generalize our knowledge
to other programming models. An in-depth experience with the CUDA model
also enables us to gain maturity, which will help us learn concepts that may
not even be pertinent to the CUDA model.
Myriad skills are needed for a parallel programmer to be an effective
computational thinker. We summarize these foundational skills as follows:
•
Computer architecture—Memory organization; caching and locality;
memory bandwidth; single-instruction, multiple-thread (SIMT) versus
single-program, multiple-data (SPMD) versus single-instruction, multiple-
data (SIMD) execution; and floating-point precision versus accuracy. These
concepts are critical in understanding the tradeoffs between algorithms.
•
Programming models and compilers—Parallel execution models, types
of available memories, array data layout and loop transformations, all
concepts necessary for thinking through the arrangements of data struc-
tures and loop structures to achieve better performance.
•
Algorithm techniques—Tiling, cutoff, binning, and other techniques that
form the toolbox for designing superior parallel algorithms; understand-
ing of the scalability, efficiency, and memory bandwidth implications of
these techniques is essential in computational thinking.
•
Domain knowledge—Numerical methods, models, accuracy require-
ments, and mathematical properties; an understanding of these ground
rules allows a developer to be much more creative in applying algorithm
techniques.
We believe that this book provides a solid foundation for all four areas.
Readers should continue to broaden their knowledge in these areas after
finishing this book. Most importantly, the best way to build up more
computational thinking skills is to keep solving challenging problems with
excellent computational solutions.
203
10.4 Computational Thinking


10.5 EXERCISES
10.1
Write a host function to perform binning of atoms. Determine the
representation of the bins as arrays. Think about coalescing
requirements. Make sure that every thread can easily find the bins
it needs to process.
10.2
Write the part of the cutoff kernel function that determines if an atom
is in the neighborhood of a grid point based on the coordinates of
the atoms and the grid points.
References and Further Reading
Mattson, T. G., Sanders, B. A., & Massingill, B. L. (2004). Patterns of parallel
programming. Upper Saddle River, NJ: Addison-Wesley Professional.
Message Passing Interface Forum. (2009). MPI: A message-passing interface
standard, Version 2.2. http://www.mpi-forum.org/docs/mpi-2.2/mpi22-report.pdf
Rodrigues, C. I., Stone, J., Hardy, D., & Hwu, W. W. (2008). GPU acceleration of
cutoff-based potential summation. In Proceedings of the ACM international
conference on computing frontiers (computing frontiers 2008),
Ischia, Italy,
May 5–7.
Wing, J. (2006). Computational thinking. Communications of the ACM, 49(3),
33–35.
204
CHAPTER 10 Parallel Programming and Computational Thinking
