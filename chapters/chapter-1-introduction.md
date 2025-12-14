# Chapter 1: Introduction

CHAPTER
Introduction
1
CHAPTER CONTENTS
1.1 GPUs as Parallel Computers ................................................................................. 2
1.2 Architecture of a Modern GPU .............................................................................. 8
1.3 Why More Speed or Parallelism?........................................................................ 10
1.4 Parallel Programming Languages and Models...................................................... 13
1.5 Overarching Goals.............................................................................................. 15
1.6 Organization of the Book .................................................................................... 16
References and Further Reading ............................................................................. 18
INTRODUCTION
Microprocessors based on a single central processing unit (CPU), such as
those in the Intel Pentium family and the AMD Opteron family,
drove rapid performance increases and cost reductions in computer applica-
tions for more than two decades. These microprocessors brought giga (bil-
lion) floating-point operations per second (GFLOPS) to the desktop and
hundreds of GFLOPS to cluster servers. This relentless drive of perfor-
mance improvement has allowed application software to provide more
functionality, have better user interfaces, and generate more useful results.
The users, in turn, demand even more improvements once they become
accustomed to these improvements, creating a positive cycle for the
computer industry.
During the drive, most software developers have relied on the advances
in hardware to increase the speed of their applications under the hood; the
same software simply runs faster as each new generation of processors
is introduced. This drive, however, has slowed since 2003 due to energy-
consumption and heat-dissipation issues that have limited the increase of
the clock frequency and the level of productive activities that can be
performed in each clock period within a single CPU. Virtually all micro-
processor vendors have switched to models where multiple processing
units, referred to as processor cores, are used in each chip to increase the
1


processing power. This switch has exerted a tremendous impact on the
software developer community [Sutter 2005].
Traditionally, the vast majority of software applications are written as
sequential programs, as described by von Neumann [1945] in his seminal
report. The execution of these programs can be understood by a human
sequentially stepping through the code. Historically, computer users have
become accustomed to the expectation that these programs run faster with
each new generation of microprocessors. Such expectation is no longer
strictly valid from this day onward. A sequential program will only run on
one of the processor cores, which will not become significantly faster than
those in use today. Without performance improvement, application develo-
pers will no longer be able to introduce new features and capabilities into
their software as new microprocessors are introduced, thus reducing the
growth opportunities of the entire computer industry.
Rather, the applications software that will continue to enjoy perfor-
mance improvement with each new generation of microprocessors will be
parallel programs, in which multiple threads of execution cooperate to com-
plete the work faster. This new, dramatically escalated incentive for parallel
program development has been referred to as the concurrency revolution
[Sutter 2005]. The practice of parallel programming is by no means new.
The high-performance computing community has been developing parallel
programs for decades. These programs run on large-scale, expensive com-
puters. Only a few elite applications can justify the use of these expensive
computers, thus limiting the practice of parallel programming to a small
number of application developers. Now that all new microprocessors are
parallel computers, the number of applications that must be developed
as parallel programs has increased dramatically. There is now a great need
for software developers to learn about parallel programming, which is the
focus of this book.
1.1 GPUs AS PARALLEL COMPUTERS
Since 2003, the semiconductor industry has settled on two main trajectories
for designing microprocessor [Hwu 2008]. The multicore trajectory seeks to
maintain the execution speed of sequential programs while moving into
multiple cores. The multicores began as two-core processors, with the
number of cores approximately doubling with each semiconductor process
generation. A current exemplar is the recent Intel Core i7 microprocessor,
2
CHAPTER 1 Introduction


which has four processor cores, each of which is an out-of-order, multiple-
instruction issue processor implementing the full x86 instruction set; the
microprocessor supports hyperthreading with two hardware threads and is
designed to maximize the execution speed of sequential programs.
In contrast, the many-core trajectory focuses more on the execution
throughput of parallel applications. The many-cores began as a large num-
ber of much smaller cores, and, once again, the number of cores doubles
with each generation. A current exemplar is the NVIDIA GeForce
GTX 280 graphics processing unit (GPU) with 240 cores, each of which
is a heavily multithreaded, in-order, single-instruction issue processor that
shares its control and instruction cache with seven other cores. Many-core
processors, especially the GPUs, have led the race of floating-point perfor-
mance since 2003. This phenomenon is illustrated in Figure 1.1. While the
performance improvement of general-purpose microprocessors has slowed
significantly, the GPUs have continued to improve relentlessly. As of
2009, the ratio between many-core GPUs and multicore CPUs for peak
floating-point calculation throughput is about 10 to 1. These are not neces-
sarily achievable application speeds but are merely the raw speed that the
execution resources can potentially support in these chips: 1 teraflops
(1000 gigaflops) versus 100 gigaflops in 2009.
1200
1000
800
600
GFLOPS
AMD (GPU)
NVIDIA (GPU)
Intel (CPU)
400
200
0
2001
2002
2003
2004
2005
Year
2006
2007
Quad-core
Dual-core
Many-core GPU
Multicore CPU
Courtesy: John Owens
2008
2009
FIGURE 1.1
Enlarging performance gap between GPUs and CPUs.
3
1.1 GPUs as Parallel Computers


Such a large performance gap between parallel and sequential execution
has amounted to a significant “electrical potential” buildup, and at some
point something will have to give. We have reached that point now. To
date, this large performance gap has already motivated many applications
developers to move the computationally intensive parts of their software
to GPUs for execution. Not surprisingly, these computationally intensive
parts are also the prime target of parallel programming—when there is
more work to do, there is more opportunity to divide the work among coop-
erating parallel workers.
One might ask why there is such a large performance gap between
many-core GPUs and general-purpose multicore CPUs. The answer lies in
the differences in the fundamental design philosophies between the two
types of processors, as illustrated in Figure 1.2. The design of a CPU is
optimized for sequential code performance. It makes use of sophisticated
control logic to allow instructions from a single thread of execution to exe-
cute in parallel or even out of their sequential order while maintaining the
appearance of sequential execution. More importantly, large cache mem-
ories are provided to reduce the instruction and data access latencies of
large complex applications. Neither control logic nor cache memories con-
tribute to the peak calculation speed. As of 2009, the new general-purpose,
multicore microprocessors typically have four large processor cores
designed to deliver strong sequential code performance.
Memory bandwidth is another important issue. Graphics chips have been
operating at approximately 10 times the bandwidth of contemporaneously
available CPU chips. In late 2006, the GeForce 8800 GTX, or simply
Control
Cache
CPU
GPU
DRAM
DRAM
ALU
ALU
ALU
ALU
FIGURE 1.2
CPUs and GPUs have fundamentally different design philosophies.
4
CHAPTER 1 Introduction


G80, was capable of moving data at about 85 gigabytes per second (GB/s)
in and out of its main dynamic random access memory (DRAM). Because
of frame buffer requirements and the relaxed memory model—the way
various system software, applications, and input/output (I/O) devices expect
their memory accesses to work—general-purpose processors have to satisfy
requirements from legacy operating systems, applications, and I/O devices
that make memory bandwidth more difficult to increase. In contrast, with
simpler memory models and fewer legacy constraints, the GPU designers
can more easily achieve higher memory bandwidth. The more recent
NVIDIA GT200 chip supports about 150 GB/s. Microprocessor system
memory bandwidth will probably not grow beyond 50 GB/s for about
3 years, so CPUs will continue to be at a disadvantage in terms of memory
bandwidth for some time.
The design philosophy of the GPUs is shaped by the fast growing video
game industry, which exerts tremendous economic pressure for the ability
to perform a massive number of floating-point calculations per video frame
in advanced games. This demand motivates the GPU vendors to look for
ways to maximize the chip area and power budget dedicated to floating-
point calculations. The prevailing solution to date is to optimize for the exe-
cution throughput of massive numbers of threads. The hardware takes
advantage of a large number of execution threads to find work to do when
some of them are waiting for long-latency memory accesses, thus minimiz-
ing the control logic required for each execution thread. Small cache mem-
ories are provided to help control the bandwidth requirements of these
applications so multiple threads that access the same memory data do not
need to all go to the DRAM. As a result, much more chip area is dedicated
to the floating-point calculations.
It should be clear now that GPUs are designed as numeric computing
engines, and they will not perform well on some tasks on which CPUs
are designed to perform well; therefore, one should expect that most appli-
cations will use both CPUs and GPUs, executing the sequential parts on the
CPU and numerically intensive parts on the GPUs. This is why the
CUDA (Compute Unified Device Architecture) programming model,
introduced by NVIDIA in 2007, is designed to support joint CPU/GPU exe-
cution of an application.1
1See Chapter 2 for more background on the evolution of GPU computing and the creation
of CUDA.
5
1.1 GPUs as Parallel Computers


It is also important to note that performance is not the only decision
factor when application developers choose the processors for running their
applications. Several other factors can be even more important. First and
foremost, the processors of choice must have a very large presence in the
marketplace, referred to as the installation base of the processor. The reason
is very simple. The cost of software development is best justified by a very
large customer population. Applications that run on a processor with a
small market presence will not have a large customer base. This has been
a major problem with traditional parallel computing systems that have neg-
ligible market presence compared to general-purpose microprocessors.
Only a few elite applications funded by government and large corporations
have been successfully developed on these traditional parallel computing
systems. This has changed with the advent of many-core GPUs. Due to
their popularity in the PC market, hundreds of millions of GPUs have been
sold. Virtually all PCs have GPUs in them. The G80 processors and their
successors have shipped more than 200 million units to date. This is the
first time that massively parallel computing has been feasible with a
mass-market product. Such a large market presence has made these GPUs
economically attractive for application developers.
Other important decision factors are practical form factors and easy
accessibility. Until 2006, parallel software applications usually ran on
data-center servers or departmental clusters, but such execution environ-
ments tend to limit the use of these applications. For example, in an appli-
cation such as medical imaging, it is fine to publish a paper based on a
64-node cluster machine, but actual clinical applications on magnetic reso-
nance imaging (MRI) machines are all based on some combination of a PC
and special hardware accelerators. The simple reason is that manufacturers
such as GE and Siemens cannot sell MRIs with racks of clusters to clinical
settings, but this is common in academic departmental settings. In fact, the
National Institutes of Health (NIH) refused to fund parallel programming
projects for some time; they felt that the impact of parallel software would
be limited because huge cluster-based machines would not work in the
clinical setting. Today, GE ships MRI products with GPUs, and NIH funds
research using GPU computing.
Yet another important consideration in selecting a processor for exe-
cuting numeric computing applications is the support for the Institute of
Electrical and Electronics Engineers (IEEE) floating-point standard. The
standard makes it possible to have predictable results across processors
from different vendors. While support for the IEEE floating-point standard
6
CHAPTER 1 Introduction


was not strong in early GPUs, this has also changed for new generations of
GPUs since the introduction of the G80. As we will discuss in Chapter 7,
GPU support for the IEEE floating-point standard has become comparable
to that of the CPUs. As a result, one can expect that more numerical appli-
cations will be ported to GPUs and yield comparable values as the CPUs.
Today, a major remaining issue is that the floating-point arithmetic units
of the GPUs are primarily single precision. Applications that truly require
double-precision floating point were not suitable for GPU execution;
however, this has changed with the recent GPUs, whose double-precision
execution speed approaches about half that of single precision, a level that
high-end CPU cores achieve. This makes the GPUs suitable for even more
numerical applications.
Until 2006, graphics chips were very difficult to use because programmers
had to use the equivalent of graphic application programming interface
(API) functions to access the processor cores, meaning that OpenGL or
Direct3D techniques were needed to program these chips. This technique
was called GPGPU, short for general-purpose programming using a graphics
processing unit. Even with a higher level programming environment, the
underlying code is still limited by the APIs. These APIs limit the kinds
of applications that one can actually write for these chips. That’s why only
a few people could master the skills necessary to use these chips to achieve
performance for a limited number of applications; consequently, it did not
become a widespread programming phenomenon. Nonetheless, this technol-
ogy was sufficiently exciting to inspire some heroic efforts and excellent
results.
Everything changed in 2007 with the release of CUDA [NVIDIA 2007].
NVIDIA actually devoted silicon area to facilitate the ease of parallel pro-
gramming, so this did not represent a change in software alone; additional
hardware was added to the chip. In the G80 and its successor chips for par-
allel computing, CUDA programs no longer go through the graphics inter-
face at all. Instead, a new general-purpose parallel programming interface
on the silicon chip serves the requests of CUDA programs. Moreover, all
of the other software layers were redone, as well, so the programmers can
use the familiar C/Cþþ programming tools. Some of our students tried to
do their lab assignments using the old OpenGL-based programming inter-
face, and their experience helped them to greatly appreciate the improve-
ments that eliminated the need for using the graphics APIs for computing
applications.
7
1.1 GPUs as Parallel Computers


1.2 ARCHITECTURE OF A MODERN GPU
Figure 1.3 shows the architecture of a typical CUDA-capable GPU. It is
organized into an array of highly threaded streaming multiprocessors
(SMs). In Figure 1.3, two SMs form a building block; however, the number
of SMs in a building block can vary from one generation of CUDA GPUs
to another generation. Also, each SM in Figure 1.3 has a number of stream-
ing processors (SPs) that share control logic and instruction cache. Each
GPU currently comes with up to 4 gigabytes of graphics double data rate
(GDDR) DRAM, referred to as global memory in Figure 1.3. These GDDR
DRAMs differ from the system DRAMs on the CPU motherboard in that
they are essentially the frame buffer memory that is used for graphics.
For graphics applications, they hold video images, and texture information
for three-dimensional (3D) rendering, but for computing they function
as very-high-bandwidth, off-chip memory, though with somewhat more
latency than typical system memory. For massively parallel applications,
the higher bandwidth makes up for the longer latency.
The G80 that introduced the CUDA architecture had 86.4 GB/s of mem-
ory bandwidth, plus an 8-GB/s communication bandwidth with the CPU.
A CUDA application can transfer data from the system memory at 4 GB/s
and at the same time upload data back to the system memory at 4 GB/s.
Altogether, there is a combined total of 8 GB/s. The communication band-
width is much lower than the memory bandwidth and may seem like
a limitation; however, the PCI Express bandwidth is comparable to the
CPU front-side bus bandwidth to the system memory, so it’s really not the
limitation it would seem at first. The communication bandwidth is also
expected to grow as the CPU bus bandwidth of the system memory grows
in the future.
The massively parallel G80 chip has 128 SPs (16 SMs, each with 8 SPs).
Each SP has a multiply–add (MAD) unit and an additional multiply unit.
With 128 SPs, that’s a total of over 500 gigaflops. In addition, special-
function units perform floating-point functions such as square root (SQRT),
as well as transcendental functions. With 240 SPs, the GT200 exceeds 1 ter-
flops. Because each SP is massively threaded, it can run thousands of
threads per application. A good application typically runs 5000–12,000
threads simultaneously on this chip. For those who are used to simultaneous
multithreading, note that Intel CPUs support 2 or 4 threads, depending on
the machine model, per core. The G80 chip supports up to 768 threads
per SM, which sums up to about 12,000 threads for this chip. The more
recent GT200 supports 1024 threads per SM and up to about 30,000 threads
8
CHAPTER 1 Introduction


Input assembler
Host
Thread execution manager
Parallel data
cache
Parallel data
cache
Parallel data
cache
Parallel data
cache
Parallel data
cache
Parallel data
cache
Parallel data
cache
Parallel data
cache
Texture
Texture
Texture
Texture
Texture
Texture
Texture
Texture
Load/store
Global memory
Load/store
Load/store
Load/store
Load/store
Load/store
FIGURE 1.3
Architecture of a CUDA-capable GPU.
9
1.2 Architecture of a Modern GPU


for the chip. Thus, the level of parallelism supported by GPU hardware is
increasing quickly. It is very important to strive for such levels of parallelism
when developing GPU parallel computing applications.
1.3 WHY MORE SPEED OR PARALLELISM?
As we stated in Section 1.1, the main motivation for massively parallel pro-
gramming is for applications to enjoy a continued increase in speed in
future hardware generations. One might ask why applications will continue
to demand increased speed. Many applications that we have today seem to
be running quite fast enough. As we will discuss in the case study chapters,
when an application is suitable for parallel execution, a good implementa-
tion on a GPU can achieve more than 100 times (100) speedup over
sequential execution. If the application includes what we call data parallel-
ism, it is often a simple task to achieve a 10 speedup with just a few hours
of work. For anything beyond that, we invite you to keep reading!
Despite the myriad computing applications in today’s world, many
exciting mass-market applications of the future will be what we currently
consider to be supercomputing applications, or superapplications. For
example, the biology research community is moving more and more into
the molecular level. Microscopes, arguably the most important instrument
in molecular biology, used to rely on optics or electronic instrumentation,
but there are limitations to the molecular-level observations that we can
make with these instruments. These limitations can be effectively addressed
by incorporating a computational model to simulate the underlying molec-
ular activities with boundary conditions set by traditional instrumentation.
From the simulation we can measure even more details and test more
hypotheses than can ever be imagined with traditional instrumentation
alone. These simulations will continue to benefit from the increasing com-
puting speed in the foreseeable future in terms of the size of the biological
system that can be modeled and the length of reaction time that can be
simulated within a tolerable response time. These enhancements will have
tremendous implications with regard to science and medicine.
For applications such as video and audio coding and manipulation, con-
sider our satisfaction with digital high-definition television (HDTV) versus
older National Television System Committee (NTSC) television. Once we
experience the level of details offered by HDTV, it is very hard to go back
to older technology. But, consider all the processing that is necessary
for that HDTV. It is a very parallel process, as are 3D imaging and
10
CHAPTER 1 Introduction


visualization. In the future, new functionalities such as view synthesis and
high-resolution display of low-resolution videos will demand that televisions
have more computing power.
Among the benefits offered by greater computing speed are much better
user interfaces. Consider the Apple iPhone interfaces; the user enjoys
a much more natural interface with the touch screen compared to other
cell phone devices, even though the iPhone has a limited-size window.
Undoubtedly, future versions of these devices will incorporate higher defi-
nition, three-dimensional perspectives, voice and computer vision based
interfaces, requiring even more computing speed.
Similar developments are underway in consumer electronic gaming.
Imagine driving a car in a game today; the game is, in fact, simply a prear-
ranged set of scenes. If your car bumps into an obstacle, the course of your
vehicle does not change; only the game score changes. Your wheels are not
bent or damaged, and it is no more difficult to drive, regardless of whether
you bumped your wheels or even lost a wheel. With increased computing
speed, the games can be based on dynamic simulation rather than prear-
ranged scenes. We can expect to see more of these realistic effects in the
future—accidents will damage your wheels, and your online driving expe-
rience will be much more realistic. Realistic modeling and simulation of
physics effects are known to demand large amounts of computing power.
All of the new applications that we mentioned involve simulating a con-
current world in different ways and at different levels, with tremendous
amounts of data being processed. And, with this huge quantity of data,
much of the computation can be done on different parts of the data in par-
allel, although they will have to be reconciled at some point. Techniques for
doing so are well known to those who work with such applications on a
regular basis. Thus, various granularities of parallelism do exist, but the
programming model must not hinder parallel implementation, and the data
delivery must be properly managed. CUDA includes such a programming
model along with hardware support that facilitates parallel implementation.
We aim to teach application developers the fundamental techniques for
managing parallel execution and delivering data.
How many times speedup can be expected from parallelizing these super-
application? It depends on the portion of the application that can be paral-
lelized. If the percentage of time spent in the part that can be parallelized is
30%, a 100 speedup of the parallel portion will reduce the execution time
by 29.7%. The speedup for the entire application will be only 1.4. In fact,
even an infinite amount of speedup in the parallel portion can only slash
less 30% off execution time, achieving no more than 1.43 speedup.
11
1.3 Why More Speed or Parallelism?


On the other hand, if 99% of the execution time is in the parallel portion,
a 100 speedup will reduce the application execution to 1.99% of the
original time. This gives the entire application a 50 speedup; therefore,
it is very important that an application has the vast majority of its execution
in the parallel portion for a massively parallel processor to effectively
speedup its execution.
Researchers have achieved speedups of more than 100 for some appli-
cations; however, this is typically achieved only after extensive optimiza-
tion and tuning after the algorithms have been enhanced so more than
99.9% of the application execution time is in parallel execution. In general,
straightforward parallelization of applications often saturates the memory
(DRAM) bandwidth, resulting in only about a 10 speedup. The trick is
to figure out how to get around memory bandwidth limitations, which
involves doing one of many transformations to utilize specialized GPU
on-chip memories to drastically reduce the number of accesses to the
DRAM. One must, however, further optimize the code to get around limita-
tions such as limited on-chip memory capacity. An important goal of this
book is to help you to fully understand these optimizations and become
skilled in them.
Keep in mind that the level of speedup achieved over CPU execution
can also reflect the suitability of the CPU to the application. In some appli-
cations, CPUs perform very well, making it more difficult to speed up per-
formance using a GPU. Most applications have portions that can be much
better executed by the CPU. Thus, one must give the CPU a fair chance
to perform and make sure that code is written in such a way that GPUs
complement CPU execution, thus properly exploiting the heterogeneous
parallel computing capabilities of the combined CPU/GPU system. This is
precisely what the CUDA programming model promotes, as we will further
explain in the book.
Figure 1.4 illustrates the key parts of a typical application. Much of the
code of a real application tends to be sequential. These portions are consid-
ered to be the pit area of the peach; trying to apply parallel computing tech-
niques to these portions is like biting into the peach pit—not a good feeling!
These portions are very difficult to parallelize. CPUs tend to do a very good
job on these portions. The good news is that these portions, although they
can take up a large portion of the code, tend to account for only a small por-
tion of the execution time of superapplications.
Then come the meat portions of the peach. These portions are easy to
parallelize, as are some early graphics applications. For example, most of
today’s medical imaging applications are still running on combinations of
12
CHAPTER 1 Introduction


microprocessor clusters and special-purpose hardware. The cost and size
benefit of the GPUs can drastically improve the quality of these applica-
tions. As illustrated in Figure 1.4, early GPGPUs cover only a small portion
of the meat section, which is analogous to a small portion of the most excit-
ing applications coming in the next 10 years. As we will see, the CUDA
programming model is designed to cover a much larger section of the peach
meat portions of exciting applications.
1.4 PARALLEL PROGRAMMING LANGUAGES AND MODELS
Many parallel programming languages and models have been proposed in
the past several decades [Mattson 2004]. The ones that are the most widely
used are the Message Passing Interface (MPI) for scalable cluster com-
puting and OpenMP for shared-memory multiprocessor systems. MPI is
a model where computing nodes in a cluster do not share memory
[MPI 2009]; all data sharing and interaction must be done through explicit
message passing. MPI has been successful in the high-performance scien-
tific computing domain. Applications written in MPI have been known to
run successfully on cluster computing systems with more than 100,000
nodes. The amount of effort required to port an application into MPI,
Sequential portions
Data parallel portions
Traditional CPU coverage
GPGPU coverage
Obstacles
FIGURE 1.4
Coverage of sequential and parallel application portions.
13
1.4 Parallel Programming Languages and Models


however, can be extremely high due to lack of shared memory across com-
puting nodes. CUDA, on the other hand, provides shared memory for par-
allel execution in the GPU to address this difficulty. As for CPU and
GPU communication, CUDA currently provides very limited shared mem-
ory capability between the CPU and the GPU. Programmers need to man-
age the data transfer between the CPU and GPU in a manner similar to
“one-sided” message passing, a capability whose absence in MPI has been
historically considered as a major weakness of MPI.
OpenMP supports shared memory, so it offers the same advantage as
CUDA in programming efforts; however, it has not been able to scale
beyond a couple hundred computing nodes due to thread management over-
heads and cache coherence hardware requirements. CUDA achieves much
higher scalability with simple, low-overhead thread management and no
cache coherence hardware requirements. As we will see, however, CUDA
does not support as wide a range of applications as OpenMP due to these
scalability tradeoffs. On the other hand, many superapplications fit well
into the simple thread management model of CUDA and thus enjoy the
scalability and performance.
Aspects of CUDA are similar to both MPI and OpenMP in that the pro-
grammer manages the parallel code constructs, although OpenMP compi-
lers do more of the automation in managing parallel execution. Several
ongoing research efforts aim at adding more automation of parallelism
management and performance optimization to the CUDA tool chain. Devel-
opers who are experienced with MPI and OpenMP will find CUDA easy to
learn. Especially, many of the performance optimization techniques are
common among these models.
More recently, several major industry players, including Apple, Intel,
AMD/ATI, and NVIDIA, have jointly developed a standardized program-
ming model called OpenCL [Khronos 2009]. Similar to CUDA, the
OpenCL programming model defines language extensions and runtime
APIs to allow programmers to manage parallelism and data delivery in
massively parallel processors. OpenCL is a standardized programming
model in that applications developed in OpenCL can run without modi-
fication on all processors that support the OpenCL language extensions
and API.
The reader might ask why the book is not based on OpenCL. The main
reason is that OpenCL was still in its infancy when this book was written.
The level of programming constructs in OpenCL is still at a lower level
than CUDA and much more tedious to use. Also, the speed achieved in
an application expressed in OpenCL is still much lower than in CUDA on
14
CHAPTER 1 Introduction


the platforms that support both. Because programming massively parallel
processors is motivated by speed, we expect that most who program mas-
sively parallel processors will continue to use CUDA for the foreseeable
future. Finally, those who are familiar with both OpenCL and CUDA
know that there is a remarkable similarity between the key features of
OpenCL and CUDA; that is, a CUDA programmer should be able to
learn OpenCL programming with minimal effort. We will give a more
detailed analysis of these similarities later in the book.
1.5 OVERARCHING GOALS
Our primary goal is to teach you, the reader, how to program massively par-
allel processors to achieve high performance, and our approach will not
require a great deal of hardware expertise. Someone once said that if you
don’t care about performance parallel programming is very easy. You can
literally write a parallel program in an hour. But, we’re going to dedicate
many pages to materials on how to do high-performance parallel program-
ming, and we believe that it will become easy once you develop the right
insight and go about it the right way. In particular, we will focus on compu-
tational thinking techniques that will enable you to think about problems in
ways that are amenable to high-performance parallel computing.
Note that hardware architecture features have constraints. High-
performance parallel programming on most of the chips will require some
knowledge of how the hardware actually works. It will probably take
10 more years before we can build tools and machines so most program-
mers can work without this knowledge. We will not be teaching computer
architecture as a separate topic; instead, we will teach the essential
computer architecture knowledge as part of our discussions on high-
performance parallel programming techniques.
Our second goal is to teach parallel programming for correct functionality
and reliability, which constitute a subtle issue in parallel computing.
Those who have worked on parallel systems in the past know that achieving ini-
tial performance is not enough. The challenge is to achieve it in such a way that
you can debug the code and support the users. We will show that with the
CUDA programming model that focuses on data parallelism, one can achieve
both high performance and high reliability in their applications.
Our third goal is achieving scalability across future hardware generations
by exploring approaches to parallel programming such that future machines,
which will be more and more parallel, can run your code faster than today’s
15
1.5 Overarching Goals


machines. We want to help you to master parallel programming so your
programs can scale up to the level of performance of new generations of
machines.
Much technical knowledge will be required to achieve these goals, so we
will cover quite a few principles and patterns of parallel programming in
this book. We cannot guarantee that we will cover all of them, however,
so we have selected several of the most useful and well-proven techniques
to cover in detail. To complement your knowledge and expertise, we
include a list of recommended literature. We are now ready to give you a
quick overview of the rest of the book.
1.6 ORGANIZATION OF THE BOOK
Chapter 2 reviews the history of GPU computing. It begins with a brief
summary of the evolution of graphics hardware toward greater programma-
bility and then discusses the historical GPGPU movement. Many of the cur-
rent features and limitations of CUDA GPUs have their roots in these
historic developments. A good understanding of these historic develop-
ments will help the reader to better understand the current state and the
future trends of hardware evolution that will continue to impact the types
of applications that will benefit from CUDA.
Chapter 3 introduces CUDA programming. This chapter relies on the
fact that students have had previous experience with C programming. It
first introduces CUDA as a simple, small extension to C that supports het-
erogeneous CPU/GPU joint computing and the widely used single-program,
multiple-data (SPMD) parallel programming model. It then covers the
thought processes involved in: (1) identifying the part of application pro-
grams to be parallelized, (2) isolating the data to be used by the parallelized
code by using an API function to allocate memory on the parallel comput-
ing device, (3) using an API function to transfer data to the parallel com-
puting device, (4) developing a kernel function that will be executed by
individual threads in the parallelized part, (5) launching a kernel function
for execution by parallel threads, and (6) eventually transferring the data
back to the host processor with an API function call. Although the objective
of Chapter 3 is to teach enough concepts of the CUDA programming model
so the readers can write a simple parallel CUDA program, it actually covers
several basic skills needed to develop a parallel application based on any
parallel programming model. We use a running example of matrix–matrix
multiplication to make this chapter concrete.
16
CHAPTER 1 Introduction


Chapters 4 through 7 are designed to give the readers more in-depth
understanding of the CUDA programming model. Chapter 4 covers the
thread organization and execution model required to fully understand the
execution behavior of threads and basic performance concepts. Chapter 5
is dedicated to the special memories that can be used to hold CUDA vari-
ables for improved program execution speed. Chapter 6 introduces the
major factors that contribute to the performance of a CUDA kernel func-
tion. Chapter 7 introduces the floating-point representation and concepts
such as precision and accuracy. Although these chapters are based on
CUDA, they help the readers build a foundation for parallel programming
in general. We believe that humans understand best when we learn from
the bottom up; that is, we must first learn the concepts in the context of a
particular programming model, which provides us with a solid footing to
generalize our knowledge to other programming models. As we do so, we
can draw on our concrete experience from the CUDA model. An in-depth
experience with the CUDA model also enables us to gain maturity, which
will help us learn concepts that may not even be pertinent to the CUDA
model.
Chapters 8 and 9 are case studies of two real applications, which take the
readers through the thought processes of parallelizing and optimizing their
applications for significant speedups. For each application, we begin by
identifying alternative ways of formulating the basic structure of the paral-
lel execution and follow up with reasoning about the advantages and disad-
vantages of each alternative. We then go through the steps of code
transformation necessary to achieve high performance. These two chapters
help the readers put all the materials from the previous chapters together
and prepare for their own application development projects.
Chapter 10 generalizes the parallel programming techniques into prob-
lem decomposition principles, algorithm strategies, and computational
thinking. It does so by covering the concept of organizing the computation
tasks of a program so they can be done in parallel. We begin by discussing
the translational process of organizing abstract scientific concepts into
computational tasks, an important first step in producing quality application
software, serial or parallel. The chapter then addresses parallel algorithm
structures and their effects on application performance, which is grounded
in the performance tuning experience with CUDA. The chapter concludes
with a treatment of parallel programming styles and models, allowing the
readers to place their knowledge in a wider context. With this chapter,
the readers can begin to generalize from the SPMD programming style to
other styles of parallel programming, such as loop parallelism in OpenMP
17
1.6 Organization of the Book


and fork–join in p-thread programming. Although we do not go into
these alternative parallel programming styles, we expect that the readers
will be able to learn to program in any of them with the foundation gained
in this book.
Chapter 11 introduces the OpenCL programming model from a CUDA
programmer’s perspective. The reader will find OpenCL to be extremely
similar to CUDA. The most important difference arises from OpenCL’s
use of API functions to implement functionalities such as kernel launching
and thread identification. The use of API functions makes OpenCL more
tedious to use; nevertheless, a CUDA programmer has all the knowledge
and skills necessary to understand and write OpenCL programs. In fact, we
believe that the best way to teach OpenCL programming is to teach CUDA
first. We demonstrate this with a chapter that relates all major OpenCL
features to their corresponding CUDA features. We also illustrate the use of
these features by adapting our simple CUDA examples into OpenCL.
Chapter 12 offers some concluding remarks and an outlook for the
future of massively parallel programming. We revisit our goals and summa-
rize how the chapters fit together to help achieve the goals. We then present
a brief survey of the major trends in the architecture of massively parallel
processors and how these trends will likely impact parallel programming
in the future. We conclude with a prediction that these fast advances in
massively parallel computing will make it one of the most exciting areas
in the coming decade.
References and Further Reading
Hwu, W. W., Keutzer, K., & Mattson, T. (2008). The concurrency challenge. IEEE
Design and Test of Computers, July/August, 312–320.
Khronos Group. (2009). The OpenCL Specification Version 1.0. Beaverton, OR:
Khronos Group. (http://www.khronos.org/registry/cl/specs/opencl-1.0.29.pdf).
Mattson, T. G., Sanders, B. A., & Massingill, B. L. (2004). Patterns of parallel
programming. Upper Saddle River, NJ: Addison-Wesley.
Message Passing Interface Forum. (2009). MPI: A Message-Passing Interface
Standard, Version 2.2. Knoxville: University of Tennessee. (http://www.mpi-
forum.org/docs/mpi-2.2/mpi22-report.pdf).
NVIDIA. (2007). CUDA programming guide. Santa Clara, CA: NVIDIA Corp.
OpenMP Architecture Review Board. (2005). OpenMP Application Program Inter-
face. (http://www.openmp.org/mp-documents/spec25.pdf).
Sutter, H., & Larus, J. (2005). Software and the concurrency revolution. ACM
Queue, 3(7), 54–62.
18
CHAPTER 1 Introduction


von Neumann, J. (1945). First draft of a report on the EDVAC. Contract No.
W-670-ORD-4926, U.S. Army Ordnance Department and University of Penn-
sylvania (reproduced in Goldstine H. H. (Ed.), (1972). The computer: From
Pascal to von Neumann. Princeton, NJ: Princeton University Press).
Wing, J. (2006). Computational thinking. Communications of the ACM, 49(3),
33–35.
19
References and Further Reading


This page intentionally left blank
