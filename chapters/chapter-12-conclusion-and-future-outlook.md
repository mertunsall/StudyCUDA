# Chapter 12: Conclusion and Future Outlook

CHAPTER
Conclusion and Future
Outlook
12
CHAPTER CONTENTS
12.1 Goals Revisited .............................................................................................. 221
12.2 Memory Architecture Evolution ....................................................................... 223
12.2.1 Large Virtual and Physical Address Spaces...................................223
12.2.2 Unified Device Memory Space.....................................................224
12.2.3 Configurable Caching and Scratch Pad.........................................225
12.2.4 Enhanced Atomic Operations.......................................................226
12.2.5 Enhanced Global Memory Access.................................................226
12.3 Kernel Execution Control Evolution.................................................................. 227
12.3.1 Function Calls within Kernel Functions ........................................227
12.3.2 Exception Handling in Kernel Functions.......................................227
12.3.3 Simultaneous Execution of Multiple Kernels.................................228
12.3.4 Interruptible Kernels...................................................................228
12.4 Core Performance .......................................................................................... 229
12.4.1 Double-Precision Speed ..............................................................229
12.4.2 Better Control Flow Efficiency .....................................................229
12.5 Programming Environment .............................................................................. 230
12.6 A Bright Outlook............................................................................................. 230
References and Further Reading ........................................................................... 231
INTRODUCTION
You made it! We have arrived at the finishing line. In this final chapter, we
will briefly review the goals that we have achieved through this book.
Instead of drawing a conclusion, we will offer our vision for the future
evolution of massively parallel processor architectures and how the
advancements will impact parallel application development.
12.1 GOALS REVISITED
As we stated in the Chapter 1, our primary goal is to teach you, the reader,
how to program massively parallel processors to achieve high performance.
We promised that it would become easy once you develop the right insight
221


and go about it the right way. In particular, we promised to focus on compu-
tational thinking skills that would enable you to think about problems in
ways that are amenable to parallel computing.
We delivered on these promises through an introduction to perfor-
mance considerations for CUDA (Chapter 6), two detailed case studies
(Chapters 8 and 9), and a chapter dedicated to computational thinking
skills (Chapter 10). Through this process, we introduced the pertinent
computer architecture knowledge needed to understand the hardware
limitations that must be addressed in high-performance parallel pro-
gramming. In particular, we focused on the memory bandwidth limita-
tions that will remain as the primary performance limiting factor in
massively parallel computing systems (Chapters 4–6 and 8–10). We also
introduced the concepts of floating-point precision and accuracy and
how they relate to parallel execution (Chapter 7). With these insights,
high-performance parallel programming becomes a manageable process
rather than a black art.
We stated that our second goal was to teach high-performance parallel pro-
gramming styles that naturally avoid subtle correctness issues. To deliver on
this promise, we showed that the simple data parallelism CUDA program-
ming model (Chapters 3 and 4) based on barrier synchronization can be used
to develop very high-performance applications. This disciplined approach to
parallel programming naturally avoids the subtle race conditions that plague
many other parallel programming systems (Chapter 4).
We promised to teach parallel programming styles that transparently scale
across future hardware generations, which will be more and more parallel.
With the CUDA threading model (Chapter 4), massive numbers of thread
blocks can be executed in any order relative to each other. Your application
will benefit from more parallel hardware coming in the future. We also
presented algorithm techniques, such as tiling and cutoff, that allow your
application scale naturally to very large datasets (Chapter 10).
Now that we have reviewed our promises, we would like to share our
view of the coming evolution of the massively parallel processor archi-
tectures and how the advancements will likely impact application deve-
lopment. We hope that these outlooks will help you to peek into
the future of parallel programming. Our comments reflect the new
features in graphics processing units (GPUs) based on the NVIDIA
Fermi compute architecture that arrived at the market when this book
went into press.
222
CHAPTER 12 Conclusion and Future Outlook


12.2 MEMORY ARCHITECTURE EVOLUTION
12.2.1 Large Virtual and Physical Address Spaces
Graphics processing units have traditionally used only a physical address
space with up to 32 address bits, which limited the GPU dynamic random
access memory (DRAM) to 4 gigabytes or less. This is because graphics
applications have not demanded more than a few hundred megabytes of
frame buffer and texture memory. This is in contrast to the 64-bit virtual
space and 40þ bits of physical space that central processing unit (CPU)
programmers have been taking for granted for many years.
Fermi adopts a CPU-style virtual memory architecture with a 64-bit
virtual address space and a physical address space of at least 40 bits. The
obvious benefit is that Fermi GPUs can incorporate more than 4 gigabytes
of DRAM and that CUDA kernels can now operate on very large datasets,
whether hosted entirely in onboard GPU DRAM or by accessing mapped
host memory.
The Fermi virtual memory architecture also lays the foundation for a
potentially profound enhancement to the programming model. The CPU
system physical memory and the GPU physical memory can now be
mapped within a single, shared virtual address space [Gelado 2009].
A shared global address space allows all variables in an application to have
unique addresses. Such a memory architecture, when exposed by the pro-
gramming tools and runtime system to applications, can result in several
major benefits.
First, new runtime systems can be designed to allow CPUs and GPUs to
access the entire volume of application data under traditional protection
models. Such a capability would allow applications to use a single pointer
system to access application variables, thus removing a confusing aspect
of the current CUDA programming model where developers must not
deference a pointer to the device memory in host functions.
These variables can reside in the CPU physical memory, the GPU physical
memory, or even in both. The runtime can implement data migration and
coherence support like the GPU Memory Access (GMAC) system [Gelado
2009]. If a CPU function dereferences a pointer and accesses a variable
mapped to the GPU physical memory, the data access would still be serviced
but perhaps at a longer latency. Such capability would allow the CUDA pro-
grams to more easily call legacy libraries that have not been ported to GPUs.
In the current CUDA memory architecture, the developer must manually
transfer data from the device memory to the host memory in order to use
223
12.2 Memory Architecture Evolution


legacy library functions to process them on the CPU. GMAC is built on
the current CUDA runtime application programming interface (API) and
gives the developer the option to either rely on the runtime system to ser-
vice such accesses or manually transfer data as a performance optimiza-
tion. However, the GMAC system currently does not have a clean
mechanism for supporting multiple GPUs. The new virtual memory capa-
bility would enable a much more elegant implementation.
Ultimately, the virtual memory capability will also enable a mechanism
similar to the zero copy feature in CUDA 2.2 to allow the GPU to directly
access very large physical CPU system memories. In some application
areas such as computer-aided design (CAD), the CPU physical memory
system may have hundreds of gigabytes of capacity. These physical mem-
ory systems are needed because the applications require the entire dataset
to be “in core.” It is not currently feasible for such applications to take
advantage of GPU computing. With the ability to directly access very large
CPU physical memories, it becomes feasible for GPUs to accelerate these
applications.
The second potential benefit is that the shared global address space
enables peer-to-peer direct data transfer between GPUs in a multi-GPU sys-
tem. In current CUDA systems, GPUs must first transfer data to the CPU
physical memory before delivering them to a peer GPU. A shared global
address space enables the implementation of a runtime system to provide
an API to directly transfer data from one GPU memory to another GPU
memory. Ultimately, a runtime system can be designed to automate such
transfers when GPUs reference data in each other’s memory but which still
allow the use of explicit data-transfer APIs as a performance optimization.
The third benefit is that one can implement I/O-related memory transfers
directly in and out of the GPU physical memory. In current CUDA systems,
the I/O data must first be transferred into the CPU physical memory before
they can be copied into the GPU physical memory. The ability to directly
transfer data in and out of the GPU physical memory can significantly
reduce the copying cost and enhance the performance of applications that
process large datasets.
12.2.2 Unified Device Memory Space
In the current CUDA memory model, constant memory, shared, memory,
local memory, and global memory form their own separate address spaces.
The developer can use pointers into the global memory but not others. In
the Fermi architecture, these memories are now all parts of a unified
224
CHAPTER 12 Conclusion and Future Outlook


address space. This makes it easier to abstract which memory contains a
particular operand, allowing the programmer to deal with this only during
allocation and making it simpler to pass CUDA data objects into other
procedures and functions, irrespective of which memory area they come
from. It makes CUDA code modules much more composable; that is, a
CUDA device function can now accept a pointer that may point to any of
these memories. The code would run faster if a function argument pointer
points to a shared memory location and slower if it points to a global
memory location. The programmer can still perform manual data placement
and transfers as a performance optimization. This capability will signifi-
cantly reduce the cost of building production-quality CUDA libraries.
12.2.3 Configurable Caching and Scratch Pad
The shared memory in previous CUDA systems served as programmer-
managed scratch memory and increased the speed of applications where
key data structures had localized, predictable access patterns. In Fermi,
the shared memory has been enhanced to a larger on-chip memory that
can be configured to be partially cache memory and partially shared
memory, thus allowing coverage of both predictable and less predictable
access patterns to benefit from on-chip memory. This configurability allows
programmers to apportion the resources according to the best fit for their
application.
Applications in an early design stage that are ported directly from CPU
code will benefit greatly from enabling caching as the dominant part of the
on-chip memory. This would further smooth the performance-tuning pro-
cess by increasing the level of “easy performance” when a developer ports
a CPU application to GPU.
Existing CUDA applications and those that have predictable access
patterns will have the ability to increase their use of fast shared memory
by a factor of 3 while retaining the same GPU “occupancy” they had on
previous-generation devices. For CUDA applications whose performance
or capabilities are limited by the size of the shared memory, the three times
increase in size will be a welcome improvement. For example, in stencil
computation, such as finite volume methods for computational fluid
dynamics, the state loaded into the shared memory also includes “halo”
cells from neighboring areas.
The relative portion of halo decreases as the size of the stencil
increases. In three-dimensional simulation models, the halo cells can be
comparable in data size to the main data for current shared memory sizes.
225
12.2 Memory Architecture Evolution


This can significantly reduce the effectiveness of the shared memory due
to the significant portion of the memory bandwidth spent on loading of
halo cells. For example, if the shared memory allows a thread block to
load a 83 (¼512)-cell stencil into the shared memory, with one layer of
halo cells on every surface, then only 63 (¼216) cells, or fewer than half
of the loaded cells, are the main data. The bandwidth spent on loading the
halo cells is actually bigger than that spent on the main data. A three times
increase in shared memory size allows some of these applications to have
a more favorable stencil size where the halo accounts for a much smaller
portion of the data in shared memory. In our example, the increased size
would allow an 113 (¼1331)-cell stencil to be loaded by each thread
block. With one layer of halo cells on each surface, a total of 93 (¼729)
cells, or more than half of the loaded cells, are the main data. This signifi-
cantly improves the memory bandwidth efficiency and the performance of
the application.
12.2.4 Enhanced Atomic Operations
The atomic operations in Fermi are much faster than those in previous
CUDA systems. Atomic operations are frequently used in random scatter
computation patterns such as histograms. Faster atomic operations reduce
the need for complex algorithm transformations such as prefix scanning
[Sengupta 2007] and sorting [Satish 2009] for implementing such random
scattering computations in GPUs. These transformations tend to increase
the number of kernel invocations needed to perform the target computation.
Faster atomic operations can also reduce the need to involve the host CPU
in algorithms that do collective operations or where multiple CUDA thread
blocks update shared data structures, thus reducing the data transfer
pressure between the CPU and GPU.
12.2.5 Enhanced Global Memory Access
The speed of random memory access is much faster in the Fermi architec-
ture than previous CUDA systems. Programmers can be less concerned
about memory coalescing. This allows more CPU algorithms to be directly
used in the GPU as an acceptable base, further smoothing the path of
porting applications that access a diversity of data structures such as ray
tracing, and other applications that are heavily object oriented and may
be difficult to convert into perfectly tiled arrays.
226
CHAPTER 12 Conclusion and Future Outlook


12.3 KERNEL EXECUTION CONTROL EVOLUTION
12.3.1 Function Calls within Kernel Functions
Previous CUDA versions did not allow function calls in kernel code.
Although the source code of kernel functions can appear to have function
calls, the compiler must be able to inline all function bodies into the kernel
object so there are no function calls in the kernel function at runtime.
Although this model works reasonably well for the performance-critical
portions of many applications, it does not support the software engineering
practices in more sophisticated applications. In particular, it does not
support system calls, dynamically linked library calls, recursive function
calls, and virtual functions in object-oriented languages such as Cþþ.
Fermi supports function calls in kernel functions at runtime. The com-
piler is no longer required to inline the function bodies. It can still do so
as a performance optimization. This capability is partly achieved by a
cached, much faster local memory implementation that underlies a fast
implementation of massively parallel call frame stacks for CUDA threads.
It improves the composability of CUDA device code by allowing different
authors to write different CUDA kernel components and assemble them all
together without heavy redesign costs. In particular, it allows modern
object-oriented techniques such as virtual function calls and software engi-
neering practices such as dynamically linked libraries.
Support for function calls at runtime allows recursion and will signifi-
cantly ease the burden on programmers as they transition from legacy
CPU-oriented algorithms toward GPU-tuned approaches for divide-and-
conquer types of computation. This also allows easier implementation of
graph algorithms where data structure traversal often naturally involves
recursion. In many cases, developers will be able to “cut and paste” CPU
algorithms into a CUDA kernel and obtain a reasonably performing kernel,
although continued performance tuning would still be needed.
12.3.2 Exception Handling in Kernel Functions
Previous CUDA systems did not support exception handling in kernel code.
This was not a significant limitation for performance-critical portions of
many high-performance applications, but it often incurs software engineering
costs in production-quality applications that rely on exceptions to detect
and handle rare conditions without executing code to explicitly test for such
conditions. Also, it does not allow kernel functions to utilize operating
227
12.3 Kernel Execution Control Evolution


system services, which is typically avoided in performance-critical portions
of the applications, except during debugging situations.
With the availability of exception handling and function call support in
Fermi, kernels can now call standard library functions such as printf() and
malloc(), which can lead to system call traps. In our experience, the ability
to call printf() in a kernel provides a subtle but important aid in debugging
and supporting kernels in production software. Many end users are not techni-
cal and cannot be easily trained to run debuggers to provide developers with
more details on what happened before a crash. The ability to execute printf
() in the kernel allows the developers to add a mode to the application to
dump the internal state so end users can submit meaningful bug reports.
12.3.3 Simultaneous Execution of Multiple Kernels
Previous CUDA systems allow only one kernel to execute on each GPU
device at any point in time. Multiple kernel functions can be submitted
for execution; however, they are buffered in a queue that releases the next
kernel after the current one completes execution. Fermi allows multiple
kernels from the same application to be executed simultaneously, which
provides at least two user-level benefits.
First, multiple kernel execution reduces the pressure for the application
developer to batch multiple kernel invocations into the launch of a larger
kernel in order to more fully utilize the GPU. Second, parallel cluster appli-
cations often segment work into local and remote partitions, where remote
work is involved in interactions with other nodes and resides on the critical
path of global progress. In previous CUDA systems, kernels had to be large
to keep the machine running efficiently, and one had to be careful not to
launch local work such that global work could be blocked. Previously, this
meant choosing between leaving the GPU idle while waiting for remote
work to arrive or eagerly starting on local work to keep the GPU productive
at the cost of increased latency for the completion of remote work units. With
multiple kernel execution on Fermi, the application can use much smaller
kernel sizes for launching work; as a result, when high-priority remote work
arrives, it can start running with low latency instead of being stuck behind a
large kernel of local computation.
12.3.4 Interruptible Kernels
Fermi allows running kernels to be canceled, thus easing the creation of
CUDA-accelerated applications that allow the user to abort a long-running
228
CHAPTER 12 Conclusion and Future Outlook


calculation at any time, without requiring significant design effort on the
part of the programmer. When software support is available, this will
enable implementation of user-level task scheduling systems that can better
perform load balance between GPU nodes of a computing system and allow
more graceful handling of cases where one GPU is heavily loaded and may
be running slower than its peers [Stone 2009a].
12.4 CORE PERFORMANCE
12.4.1 Double-Precision Speed
The GPUs based on the NVIDIA GT200 architecture perform double-preci-
sion floating arithmetic in hardware but with significant speed reduction
(around eight times slower) compared to single precision. The Fermi archi-
tecture’s floating-point arithmetic units have been significantly strength-
ened to perform double-precision arithmetic at about half the speed of
single precision. Applications that are intensive in double-precision, float-
ing-point arithmetic will benefit tremendously. Other applications that use
double precision carefully and sparingly will incur little or no noticeable
performance cost.
In practice, the most significant benefit will likely be obtained by devel-
opers who are porting CPU-based numerical applications to GPUs. With
the improved double-precision speed, they will have little incentive to
spend the effort to evaluate whether their applications or portions of their
applications can fit into single precision. This can significantly reduce the
development cost for porting CPU applications to GPUs and addresses a
major criticism of GPUs by the high-performance computing community.
12.4.2 Better Control Flow Efficiency
Fermi adopts a general compiler-driven predication technique [Mahlke
1995] that can more effectively handle control flow than previous CUDA
systems. This technique was moderately successful in Very Long Instruc-
tion Word (VLIW) systems, but it can provide more dramatic speed
improvements in GPU warp-style, single-instruction, multiple-data (SIMD)
execution systems. This capability can potentially broaden the range of
applications that can take advantage of GPUs. In particular, major perfor-
mance benefits can potentially be realized for applications that are very
data driven, such as ray tracing, quantum chemistry visualization, and cel-
lular automata simulation.
229
12.4 Core Performance


12.5 PROGRAMMING ENVIRONMENT
The CUDA 3.0 software development kit (SDK) compiler generates
standard object file formats used by standard CPU integrated development
environments (IDEs). This enables integration of CUDA application debug-
ging and profiling into standard IDEs such as Microsoft Visual Studio.
Developers no longer need to leave the IDE in order to run the CUDA
debugger or profiler. Also, through driver enhancements, when program-
mers are debugging on the graphics card the GPU will no longer crash or
interfere with the host operating system or the windowing system.
Future CUDA compilers will include enhanced support for Cþþ
templates and virtual function calls in kernel functions. Although hardware
enhancements, such as runtime function calling capability, are in place,
enhanced Cþþ language support in the compiler will take more time.
The Cþþ try/catch features will also likely be fully supported in kernel
functions in the near future. With these enhancements, future CUDA com-
pilers will support most mainstream Cþþ features. The remaining features
in kernel functions such as new, delete, constructors, and destructors will
likely be available in later compiler releases.
12.6 A BRIGHT OUTLOOK
The new CUDA 3.0 SDK and the new GPUs based on the Fermi architec-
ture mark the beginning of the third generation of GPU computing that
places real emphasis on support for developer productivity and modern
software engineering practices. With the new capabilities, the range of
applications that will offer reasonable performance at minimal development
costs will expand significantly. We expect that developers will immediately
notice the reduction in application development, porting, and maintenance
costs compared to previous CUDA systems. The existing applications
developed with PyCUDA and similar high-level tools that automatically
generate CUDA code will also likely get an immediate boost in their
performance. Although the benefit of hardware enhancements in memory
architecture, kernel execution control, and compute core performance will
be visible in the associated SDK release, the true potential of these
enhancements may take years to be fully exploited in the SDKs and run-
times. For example, the true potential of the hardware virtual memory capa-
bility will likely be fully achieved only when a shared global address space
runtime that supports direct GPU I/O and peer-to-peer data transfer for
230
CHAPTER 12 Conclusion and Future Outlook


multiple-GPU systems becomes widely available. We predict an exciting
time for innovations from both industry and academia in programming
tools and runtime environments for GPU computing in the next few years.
Enjoy the ride!
References and Further Reading
Gelado, I., Navarro, N., Stone, J., Patel, S., & Hwu, W. W. (2009). An asymmetric
distributed
shared
memory
model
for
heterogeneous
parallel
systems
(Technical Report). Urbana–Champaign: IMPACT Group, University of Illinois.
Mahlke, S. A., Hank, R. E., McCormick, J. E., August, D. I., & Hwu, W. W. (1995). A
comparison of full and partial predicated execution support for ILP processors. In
Proceedings of the 22nd annual international symposium on computer architec-
ture (ISCA 095), Santa Margherita Ligure, Italy, June 22–24 (pp. 138–150). Pis-
cataway, NJ: Institute of Electrical and Electronics Engineers.
Phillips, J. C., & Stone, J. E. (2009). Probing biomolecular machines with graphics
processors. Communications of ACM, 52(10), 34–41.
Roberts, E., Stone, J. E., Sepulveda, L., Hwu, W. W., & Luthey-Schulten, Z.
(2009). Long time-scale simulations of in vivo diffusion using GPU hardware.
In Proceedings of the 2009 IEEE international symposium on parallel &
distributed processing (IPDPS 009) (pp. 1–8). New York: IEEE Computer
Society.
Rodrigues, C. I., Stone, J., Hardy, D., & Hwu, W. W. (2008). GPU acceleration of
cutoff-based potential summation. In Proceedings of the 2008 ACM interna-
tional conference on computing frontiers (computing frontiers 2008), Ischia,
Italy, May 5–7.
Satish, N., Harris, M., & Garland, M. (2009). Designing efficient sorting algo-
rithms for manycore GPUs. In Proceedings of the 2009 IEEE international
symposium on parallel & distributed processing (IPDPS 009) (pp. 1–10). New
York: IEEE Computer Society.
Sengupta, S., Harris, M., Zhang, Y., & Owens, J. D. (2007). Scan primitives for
GPU computing. In Proceedings of the 22nd ACM SIGGRAPH/EURO-
GRAPHICS symposium on graphics hardware (pp. 97–106). Aire-la-Ville,
Switzerland: Eurographics Association.
Stone, J. E., & Hwu, W. W. (2009a). WorkForce: A lightweight framework for
managing multi-GPU computations (Technical Report). Urbana–Champaign:
IMPACT Group, University of Illinois.
Stone, J. E., Saam, J., Hardy, D. J., Vandivort, K. L., Hwu, W. W., & Schulten, K.
(2009b). High-performance computation and interactive display of molecular
orbitals on GPUs and multicore CPUs. In Proceedings of the 2nd workshop on
general-purpose processing on graphics processing units, ACM International
Conference Proceedings Series 383 (pp. 9–18). New York: ACM Press.
231
References and Further Reading


This page intentionally left blank
