# Chapter 8: Application Case Study: Advanced MRI Reconstruction

CHAPTER
Application Case Study:
Advanced MRI
Reconstruction
8
CHAPTER CONTENTS
8.1 Application Background.................................................................................... 142
8.2 Iterative Reconstruction.................................................................................... 144
8.3 Computing FHd................................................................................................. 148
Step 1. Determine the Kernel Parallelism Structure ...................................149
Step 2. Getting Around the Memory Bandwidth Limitation..........................156
Step 3. Using Hardware Trigonometry Functions ........................................163
Step 4. Experimental Performance Tuning.................................................166
8.4 Final Evaluation ............................................................................................... 167
8.5 Exercises......................................................................................................... 170
References and Further Reading ........................................................................... 171
INTRODUCTION
Application case studies teach computational thinking and practical pro-
gramming techniques in a concrete manner. They also help demonstrate
how the individual techniques fit into a top-to-bottom development pro-
cess. Most importantly, they help us to visualize the practical use of these
techniques in solving problems. In this chapter, we begin with the back-
ground and problem formulation of a relatively simple application. We
show that parallel execution not only speeds up the existing approaches
but also allows applications experts to pursue approaches that are known
to provide benefit but were previously ignored due to their excessive
computational requirements. We then use an example algorithm and
its implementation source code from such an approach to illustrate how
a developer can systematically determine the kernel parallelism structure,
assign variables into CUDA memories, steer around limitations of
the hardware, validate results, and assess the impact of performance
improvements.
141


8.1 APPLICATION BACKGROUND
Magnetic resonance imaging (MRI) is commonly used by the medical com-
munity to safely and noninvasively probe the structure and function of
biological tissues in all regions of the body. Images that are generated using
MRI have had a profound impact in both clinical and research settings.
MRI consists of two phases: acquisition (scan) and reconstruction. During
the acquisition phase, the scanner samples data in the k-space domain
(i.e., the spatial–frequency domain or Fourier transform domain) along a
predefined trajectory. These samples are then transformed into the desired
image during the reconstruction phase.
The application of MRI is often limited by high noise levels, significant
imaging artifacts, and long data acquisition times. In clinical settings, short
scan times not only increase scanner throughput but also reduce patient dis-
comfort, which tends to mitigate motion-related artifacts. High image reso-
lution and fidelity are important because they enable earlier detection of
pathology, leading to improved prognoses for patients; however, the goals
of short scan time, high resolution, and high signal-to-noise ratio (SNR)
often conflict—improvements in one metric tend to come at the expense
of one or both of the others. One needs new, disruptive technological break-
throughs to be able to simultaneously improve on all three dimensions. This
study presents a case where massively parallel computing provides such a
disruptive breakthrough.
The reader is referred to MRI textbooks such as Liang and Lauterbur
[Liang 1999] for the physics principles behind MRI. For this case study,
we will focus on the computational complexity in the reconstruction phase
and how the complexity is affected by the k-space sampling trajectory. The
k-space sampling trajectory used by the MRI scanner can significantly
affect the quality of the reconstructed image, the time complexity of the
reconstruction algorithm, and the time required for the scanner to acquire
the samples. Equation (1) below shows a formulation that relates the
k-space samples to the reconstructed image for a class of reconstruction
methods.
^mðrÞ ¼
X
j
W kj
 
s kj
 
ei2pkj  r
(1)
In Equation (1), m^(r) is the reconstructed image, s(k) is the measured
k-space data, and W(k) is the weighting function that accounts for nonuni-
form sampling; that is, W(k) decreases the influence of data from k-space
regions with a higher density of sample points. For this class reconstructions,
142
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


W(k) can also serve as an apodization function that reduces the influence of
noise and reduces artifacts due to finite sampling.
If data are acquired at uniformly spaced Cartesian grid points in the
k-space under ideal conditions, then the W(k) weighting function is a con-
stant and can thus be factored out of the summation in Equation (1). As a
result, the reconstruction of m(r) becomes an inverse fast Fourier transform
(FFT) on s(k), an extremely efficient computation method. A collection of
data measured at such uniformly spaced Cartesian grid points is referred
as a Cartesian scan trajectory. Figure 8.1A depicts a Cartesian scan
trajectory. In practice, Cartesian scan trajectories allow straightforward
implementation on scanners and are widely used in clinical settings.
Although the inverse FFT reconstruction of Cartesian scan data is
computationally efficient, non-Cartesian scan trajectories often offer the
advantages of reduced sensitivity to patient motion, better ability to provide
self-calibrating field inhomogeneity information, and reduced requirements
on scanner hardware performance. As a result, non-Cartesian scan tra-
jectories such as spirals (shown in Figure 8.1C), radial lines (projection
imaging), and rosettes have been proposed to reduce motion-related
artifacts and address scanner hardware performance limitations.
Image reconstruction from non-Cartesian trajectory data presents both
challenges and opportunities. The main challenge arises from the fact that
Cartesian scan data
ky
kx
ky
ky
kx
kx
Gridding1
A
B
C
Spiral scan data
FFT
LS
FIGURE 8.1
Scanner k-space trajectories and their associated reconstruction strategies: (A)
Cartesian trajectory with FFT reconstruction, (B) spiral (or non-Cartesian trajectory
in general) followed by gridding to enable FFT reconstruction, and (C) spiral
(non-Cartesian) trajectory with linear-solver-based reconstruction.
143
8.1 Application Background


the exponential terms are no longer uniformly spaced; the summation does
not have the form of an FFT anymore. Therefore, one can no longer
perform reconstruction by directly applying an inverse FFT to the k-space
samples. In a commonly used approach called gridding, the samples are
first interpolated onto a uniform Cartesian grid and then reconstructed using
the FFT (see Figure 8.1B). For example, a convolution approach to gridding
takes a k-space data point, convolves it with a gridding kernel, and accumu-
lates the results on a Cartesian grid. Convolution is quite computationally
intensive. Accelerating gridding computation on many-core processors
facilitates the application of the current FFT approach to non-Cartesian tra-
jectory data. Because we will be examining a convolution-style computa-
tion in Chapter 9, we will not cover it here.
In this chapter, we will cover an iterative, statistically optimal image
reconstruction method that can accurately model imaging physics and
bound the noise error in each image pixel value. This allows the recon-
structed image pixel values to be used for measuring subtle phenomena
such as tissue chemical anomalies before they become anatomical pathol-
ogy. Figure 8.2 shows such a measurement that generates a map of sodium,
a heavily regulated substance in normal human tissues. Because sodium is
much less abundant than water molecules in human tissues, a reliable
measure of sodium levels requires a higher SNR. An iterative, statistically
optimal reconstruction method can be used to achieve the required level
of SNR; however, such iterative reconstructions have been impractical for
large-scale, three-dimensional (3D) problems due to their excessive compu-
tational requirements compared to gridding. Recently, these reconstructions
have become viable in clinical settings when accelerated on graphics pro-
cessing units (GPUs). In particular, we will show that an iterative recon-
struction algorithm that used to take hours using a high-end sequential
central processing unit (CPU) now takes only minutes using the NVIDIA
G80 to produce an image of moderate resolution, a delay acceptable in
clinical settings.
8.2 ITERATIVE RECONSTRUCTION
Haldar and Liang proposed a linear-solver-based iterative reconstruction
algorithm for non-Cartesian scan data, as shown in Figure 8.1C. The algo-
rithm allows for explicit modeling and compensation for the physics of
the scanner data acquisition process and can thus reduce the artifacts
in the reconstructed image. It is, however, computation intensive.
144
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


FIGURE 8.2
The use of non-Cartesian k-space sample trajectory and accurate linear-solver-based reconstruction has resulted in new MRI
modalities with exciting medical applications. The improved SNR allows reliable collection of in vivo concentration data on
such chemical substances as sodium in human tissues. The variation or shifting of sodium concentration is an early sign of
disease development or tissue death; for example, the sodium map of a human brain can provide an early indication of brain
tumor tissue responsiveness to chemotherapy protocols, thus enabling individualized medicine.
145
8.2 Iterative Reconstruction


The reconstruction time on high-end sequential CPUs has been hours for
moderate-resolution images; thus, this approach is impractical for clinical
use. We use this as an example of innovative methods that have required
too much computation time to be considered practical. We will show that
massive parallelism in GPUs can reduce the reconstruction time to the order
of a minute, so one can begin to deploy the new MRI modalities such as
sodium imaging in clinical settings.
Figure 8.3 shows a solution of the quasi-Bayesian estimation problem
formulation of the iterative linear-solver-based reconstruction approach,
where r is a vector containing voxel values for the reconstructed image,
F is a matrix that models the physics of the imaging process, d is a vector
of data samples from the scanner, and W is a matrix that can incorporate
prior information such as anatomical constraints. In clinical settings, the
anatomical constraints represented in W are derived from one or more
high-resolution, high-SNR water molecule scans of the patient. These water
molecule scans reveal features such as the location of anatomical structures.
The matrix W is derived from these reference images. The problem is to
solve for r given all the other matrices and vectors.
On the surface, the computational solution to the problem formulation in
Figure 8.3 should be very straightforward. It involves matrix–matrix multi-
plications and addition (FHF þ lWHW), matrix–vector multiplication
(FHd), matrix inversion (FHF þ lWHW)1, and finally matrix–matrix mul-
tiplication [(FHF þ lWHW)1FHd]. However, the sizes of the matrices
make this straightforward approach extremely time consuming. FH and F
Compute FHF + lWHW
Acquire Data
Compute FHd
Find r
(FHF +lWHW)r = FHd
FIGURE 8.3
An iterative linear-solver-based approach to reconstruction of non-Cartesian
k-space sample data.
146
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


are 3D matrices whose dimensions are determined by the resolution of the
reconstructed image r. Even in a modest-resolution, 1283-voxel reconstruc-
tion, there are 1283 columns in F with N elements in each column, where N
is the number of k-space samples used. Obviously, F is extremely large.
The sizes of the matrices involved are so large that the matrix operations
required for a direct solution of the equation in Figure 8.3 is practically
intractable. An iterative method for matrix inversion, such as the conjugate
gradient (CG) algorithm, is therefore preferred. The conjugate gradient
algorithm reconstructs the image by iteratively solving the equation in Fig-
ure 8.3 for r. During each iteration, the CG algorithm updates the current
image estimate r to improve the value of the quasi-Bayesian cost function.
The computational efficiency of the CG technique is largely determined by
the efficiency of matrix–vector multiplication operations involving FHF þ
lWHW and r, as these operations are required during each iteration of
the CG algorithm.
Fortunately, matrix W often has a sparse structure that permits efficient
multiplication WHW, and matrix FHF is a Toeplitz matrix that enables effi-
cient matrix–vector multiplication via the FFT. Stone et al. [Stone 2008]
presented a GPU accelerated method for calculating Q, a data structure that
allows us to quickly calculate matrix–vector multiplication involving FHF
without actually calculating FHF itself. The calculation of Q can take days
on a high-end CPU core. It only has to be done once for a given trajectory
and can be used for multiple scans.
The matrix–vector multiply to calculate FHd takes about one order of
magnitude less time than Q but can still require about 3 hours for a 1283-
voxel reconstruction on a high-end sequential CPU. Because FHd needs
to be computed for every image acquisition, it is desirable to reduce the
computation time of FHd to minutes. We will show the details of this pro-
cess. As it turns out, the core computational structure of Q is identical to
that of FHd. As a result, the same methodology can be used to accelerate
the computation of both.
The “find r” step in Figure 8.3 performs the actual CG based on FHd.
As we explained earlier, precalculation of Q makes this step much less
computationally intensive than FHd and accounts for less than 1% of
the execution of the reconstruction of each image on a sequential CPU.
As a result, we will leave it out of the parallelization scope and focus
on FHd in this chapter. We will, however, revisit its status at the end of
the chapter.
147
8.2 Iterative Reconstruction


8.3 COMPUTING FHd
Figure 8.4A shows a sequential C implementation of the computations for
computing Q, and Figure 8.4B shows that for FHd. It should be clear from
a quick glance at Figure 8.4A and Figure 8.4B that Q and FHd have identi-
cal structure. Both computations start with an outer loop, which encloses an
inner loop. The only differences are the particular calculation done in each
loop body and the fact that Q involves a much larger m, as it implements a
matrix–matrix multiplication as opposed to a matrix–vector multiplication,
thus requiring a much longer execution time. It suffices to discuss one of
them here, and we will focus on FHd, as this is the one that will have to
be run for each image being reconstructed.
A quick glance at Figure 8.4B shows that the C implementation of FHd
is an excellent candidate for acceleration on the GPU because it exhibits
substantial data parallelism. The algorithm first computes the real and
imaginary components of Mu (rMu and iMu) at each sample point in the
k-space, then computes the real and imaginary components of FHd at each
voxel in the image space. The value of FHd at any voxel depends on the
values of all k-space sample points, but no voxel elements of FHd depend
FIGURE 8.4
Computation of Q and FHd.
148
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


on any other elements of FHd; therefore, all elements of FHd can be
computed in parallel. Specifically, all iterations of the outer loop can be
done in parallel and all iterations of the inner loop can be done in parallel.
The calculations of the inner loop, however, have a dependence on the
calculation done by the preceding statements in the same iteration of the
outer loop.
Despite the algorithm’s abundant inherent parallelism, potential perfor-
mance bottlenecks are evident. First, in the loop that computes the elements
of FHd, the ratio of floating-point operations to memory accesses is at best
3:1 and at worst 1:1. The best case assumes that the sin and cos trigonome-
try operations are computed using 5-element Taylor series that require 13
and 12 floating-point operations, respectively. The worst case assumes that
each trigonometric operation is computed as a single operation in hardware.
As we have seen in Chapter 5, a floating-point to memory access ratio of
16:1 or more is necessary for the kernel not to be limited by memory band-
width. Thus, the memory accesses will clearly limit the performance of the
kernel unless the ratio is drastically increased.
Second, the ratio of floating-point arithmetic to floating-point trigonom-
etry functions is only 13:2; thus, GPU-based implementation must tolerate
or avoid stalls due to long-latency sin and cos operations. Without a good
way to reduce the cost of trigonometry functions, the performance will
likely be dominated by the time spent in these functions.
We are now ready to take the steps to convert FHd from sequential C
code to CUDA kernel.
Step 1. Determine the Kernel Parallelism Structure
The conversion of a loop into a CUDA kernel is conceptually straightfor-
ward. Because all iterations of the outer loop of Figure 8.4B can be exe-
cuted in parallel, we can simply convert the outer loop into a CUDA
kernel by mapping its iterations to CUDA threads. Figure 8.5 shows a ker-
nel from such a straightforward conversion. Each thread implements an
iteration of the original outer loop; that is, we use each thread to calculate
the contribution of one k-space sample to all FHd elements. The original
outer loop has M iterations, and M can be in the millions. We obviously
need to have multiple thread blocks to generate enough threads to imple-
ment all of these iterations.
To make performance tuning easy, we declare a constant, FHd_THREADS_
PER_BLOCK, which defines the number of threads in each thread block when
we invoke the cmpFHd kernel. Thus, we will use M/FHd_THREADS_PER_BLOCK
149
8.3 Computing FHd


for the grid size (in terms of number of blocks) and FHd_THREADS_PER_BLOCK
for block size (in terms of number of threads) for kernel invocation. Within the
kernel, each thread calculates the original iteration of the outer loop that it is
assigned to cover using the formula blockIdx.x*FHd_THREADS_PER_BLOCK
þ threadIdx.x. For example, assume that there are 65,536 k-space samples
and we decided to use 512 threads per block. The grid size at kernel innovation
would be 65,536/512 ¼ 128 blocks. The block size would be 512. The calcula-
tion of m for each thread would be equivalent to blockIdx.x*512 þ
threadIdx.x.
Although the kernel of Figure 8.5 exploits ample parallelism, it suffers
from a major problem: All threads write into all rFHd and iFHd voxel ele-
ments. This means that the kernel must use atomic operations in the global
memory in the inner loop in order to keep threads from trashing each
other’s contributions to the voxel value. This can seriously affect the
performance of a kernel. Note that, as is, the code will not even execute
correctly because no atomic operation is used. We need to explore other
options.
The other option is to use each thread to calculate one FHd value from all
k-space samples. In order to do so, we need to first swap the inner loop and
the outer loop so that each of the new outer-loop iterations processes one
FHd element; that is, each of the new outer-loop iterations will execute
FIGURE 8.5
First version of the FHd kernel. The kernel will not execute correctly due to conflicts
between threads writing into rFHd and iFHd arrays. All arguments except N are of
type float and the keyword float is omitted for most of them for brevity.
150
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


the new inner loop that accumulates the contribution of all k-space samples
to the FHd element handled by the outer-loop iteration. This transformation
to the loop structure is called loop interchange. It requires a perfectly
nested loop, meaning that there is no statement between the outer for loop
statement and the inner for loop statement. This is, however, not true for
the FHd code in Figure 8.4B. We need to find a way to move the calculation
of rMu and iMu elements out of the way.
From a quick inspection of Figure 8.6A, which replicates Figure 8.4B,
we see that the FHd calculation can be split into two separate loops, as
shown in Figure 8.6B, using a technique called loop fission or loop
splitting. This transformation takes the body of a loop and splits it into
two loops. In the case of FHd, the outer loop consists of two parts: the state-
ments before the inner loop and the inner loop. As shown in Figure 8.6B,
we can perform loop fission on the outer loop by placing the statements
before the inner loop into a loop and the inner loop into a second loop.
The transformation changes the relative execution order of the two parts
of the original outer loop. In the original outer loop, both parts of the first
FIGURE 8.6
Loop fission on the FHd computation.
151
8.3 Computing FHd


iteration execute before the second iteration. After fission, the first part of
all iterations will execute; they are then followed by the second part of
all iterations. The reader should be able to verify that this change of execu-
tion order does not affect the execution results for FHd. This is because the
execution of the first part of each iteration does not depend on the result of
the second part of any preceding iterations of the original outer loop. Loop
fission is a transformation often done by advanced compilers that are capa-
ble of analyzing the (lack of) dependence between statements across loop
iterations.
With loop fission, the FHd computation is now done in two steps. The
first step is a single-level loop that calculates the rMu and iMu elements
for use in the second loop. The second step corresponds to the loop that cal-
culates the FHd elements based on the rMu and iMu elements calculated in
the first step. Each step can now be converted into a CUDA kernel. The two
CUDA kernels will execute sequentially with respect to each other.
Because the second loop needs to use the results from the first loop, separ-
ating these two loops into two kernels that execute in sequence does not
sacrifice any parallelism.
The cmpMu() kernel in Figure 8.7 implements the first loop. The conver-
sion of the first loop from sequential C code to a CUDA kernel is straight-
forward; each thread implements one iteration of the original C code.
Because the M value can be very big, reflecting the large number of k-space
samples, such a mapping can result in a large number of threads, and,
because each thread block can have only up to 512 threads, we will need
to use multiple blocks to allow the large number of threads. This can be
accomplished by having a number of threads in each block, specified by
MU_THREADS_PER_BLOCK in Figure 8.7, and by employing M/MU_THREADS_
PER_BLOCK blocks to cover all M iterations of the original loop. For example,
if there are 65,536 k-space samples, the kernel could be invoked with a config-
uration of 512 threads per block and 65,536/512 ¼ 128 blocks. This is done by
FIGURE 8.7
cmpMu kernel.
152
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


assigning 512 to MU_THREADS_PER_BLOCK and using MU_THREADS_PER_BLOCK
as the block size and M/MU_THREADS_PER_BLOCK as the grid size during kernel
innovation.
Within the kernel, each thread can identify the iteration assigned to it
using its blockIdx and threadIdx values. Because the threading structure
is one dimensional, only blockIdx.x and threadIdx.x need to be used.
Each block covers a section of the original iterations, so the iteration
covered by a thread is blockIdx.x*MU_THREADS_PER_BLOCK þ threadIdx.
Assume, for example, that MU_THREADS_PER_BLOCK ¼ 512. The thread with
blockIdx.x ¼ 0 and threadIdx.x ¼ 37 covers the 37th iteration of the
original loop, whereas the thread with blockIdx.x ¼ 5 and threadIdx.x
¼ 2 covers the 2562nd (5*512 þ 2) iteration of the original loop. Using this
iteration number to access the Mu, Phi, and D arrays ensures that the arrays
are covered by the threads in the same way they were covered by the
iterations of the original loop. Because every thread writes into its own
Mu element, there is no potential conflict between any of these threads.
Determining the structure of the second kernel requires a little more
work. An inspection of the second loop in Figure 8.6B shows that we have
at least three options when designing the second kernel. In the first option,
each thread corresponds to one iteration of the inner loop. This option
creates the most number of threads and thus exploits the greatest amount
of parallelism; however, the number of threads would be N*M, with N in
the range of millions and M in the range of hundreds of thousands. Their
product would result in too many threads in the grid.
A second option is to use each thread to implement an iteration of the
outer loop. This option employs fewer threads than the first option. Instead
of generating N*M threads, this option generates M threads. Because M cor-
responds to the number of k-space samples and a large number of samples
(on the order of 100,000) is typically used to calculate FHd, this option still
exploits a large amount of parallelism. However, this kernel suffers the
same problem as the kernel in Figure 8.5; that is, each thread will write into
all rFHd and iFHd elements, thus creating an extremely large number of
conflicts between threads. As is the case of Figure 8.5, the code in
Figure 8.8 will not execute correctly without adding atomic operations
that will significantly slow down the execution, thus this option does not
work well.
A third option is to use each thread to compute one pair of rFHd and
iFHd elements. This option requires us to interchange the inner and outer
loops and then use each thread to implement an iteration of the new outer
loop. The transformation is shown in Figure 8.9. Loop interchange is
153
8.3 Computing FHd


necessary because the loop being implemented by the CUDA threads must
be the outer loop. Loop interchange makes each new outer loop iteration
process a pair of rFHd and iFHd elements. Loop interchange is permissible
here because all iterations of both levels of loops are independent of each
other. They can be executed in any order relative to one another. Loop
interchange, which changes the order of the iterations, is allowed when
these iterations can be executed in any order. This option generates N
threads. Because N corresponds to the number voxels in the reconstructed
FIGURE 8.8
Second option of the FHd kernel.
FIGURE 8.9
Loop interchange of the FHd computation.
154
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


image, the N value can be very large for higher resolution images. For a
1283 image, there are 1283 ¼ 2,097,152 threads, resulting in a large amount
of parallelism. For higher resolutions, such as 5123, we may need to invoke
multiple kernels, with each kernel generating the value of a subset of the
voxels. Note that these threads now all accumulate into their own rFHd
and iFHd elements, as every thread has a unique n value. There is no con-
flict between threads. These threads can run totally in parallel. This makes
the third option the best choice among the three options.
The kernel derived from the interchanged loops is shown in Figure 8.10.
The threads are organized as a two-level structure. The outer loop has been
stripped away; each thread covers an iteration of the outer (n) loop, where n
is equal to blockIdx.x*FHd_THREADS_PER_BLOCK þ threadIdx.x. Once
this iteration (n) value is identified, the thread executes the inner loop based
on that n value. This kernel can be invoked with a number of threads in
each block, specified by a global constant, FHd_THREADS_PER_BLOCK.
Assuming that N is the variable that gives the number of voxels in the
reconstructed image, then N/FHd_THREADS_PER_BLOCK blocks cover all N
iterations of the original loop. For example, if there are 65,536 k-space sam-
ples, the kernel could be invoked with a configuration of 512 threads per
block and 65,536/512 ¼ 128 blocks. This is done by assigning 512 to
FHd_THREADS_PER_BLOCK and using FHd_THREADS_PER_BLOCK as the block
size and
N/FHd_THREADS_PER_BLOCK as the grid size during kernel
innovation.
FIGURE 8.10
Third option of the FHd kernel.
155
8.3 Computing FHd


Step 2. Getting Around the Memory Bandwidth Limitation
The simple cmpFHd kernel in Figure 8.10 will provide limited speedup due
to memory bandwidth limitations. A quick analysis shows that the execu-
tion is limited by the low compute-to-memory access ratio of each thread.
In the original loop, each iteration performs at least 14 memory accesses:
kx[m], ky[m], kz[m], x[n], y[n], z[n], rMu[m] twice, iMu[m] twice,
rFHd[n] read and write, and iFHd[n] read and write. Meanwhile, about
13 floating-point multiply, add, or trigonometry operations are performed
in each iteration; therefore, the compute-to-memory access ratio is
approximately 1, which is too low according to our analysis in Chapter 5.
We can immediately improve the compute-to-memory access ratio by
assigning some of the array elements to automatic variables. As we dis-
cussed in Chapter 5, the automatic variables will reside in registers, thus
converting reads and writes to the global memory into reads and writes to
on-chip registers. A quick review of the kernel in Figure 8.10 shows that
for each thread, the same x[n], y[n], and z[n] elements are used across
all iterations of the for loop. This means that we can load these elements
into automatic variables before the execution enters the loop.1 The kernel
can then use the automatic variables inside the loop, thus converting global
memory accesses to register accesses. Furthermore, the loop repeatedly
reads from and writes into rFHd[n] and iFHd[n]. We can have the itera-
tions read from and write into two automatic variables and only write the
contents of these automatic variables into rFHd[n] and iFHd[n] after the
execution exits the loop. The resulting code is shown in Figure 8.11. By
increasing the number of registers used by 5 for each thread, we have
reduced the memory access done in each iteration from 14 to 7. Thus, we
have increased the compute-to-memory access ratio from 13:14 to 13:7.
This is a very good improvement and a good use of the precious register
resource.
Recall that the register usage can limit the number of blocks that can run
in a streaming multiprocessor (SM). By increasing the register usage by 5
in the kernel code, we increase the register usage of each thread block by
1Note that declaring x[], y[], z[], rFHd[], and iFHd[] as automatic arrays will not
work for our purposes here. Such a declaration would create private copies of all five
arrays in the local memory of every thread! All we want is to have a private copy of
one element of each array in the registers of each thread.
156
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


5*FHd_THREADS_PER_BLOCK. Assuming that we have 128 threads per block,
we just increased the block register usage by 640. Because each SM can
accommodate a combined register usage of 8192 registers among all blocks
assigned to it, we need to be careful, as any further increase of register
usage can begin to limit the number of blocks that can be assigned to an
SM. Fortunately, the register usage is not a limiting factor to parallelism
for the kernel.
We need to further improve the compute-to-memory access ratio to
something closer to 10:1 by eliminating more global memory accesses
in the cmpFHd kernel. The next candidates to consider are the k-space sam-
ples kx[m], ky[m], and kz[m]. These array elements are accessed differ-
ently than the x[n], y[n], and z[n] elements; different elements of kx,
ky, and kz are accessed in each iteration of the loop in Figure 8.11. This
means that we cannot load each k-space element into an automatic
variable register and access that automatic variable off a register through
all the iterations. So, registers will not help here; however, we should
notice that the k-space elements are not modified by the kernel. This
means that we might be able to place the k-space elements into the con-
stant memory. Perhaps the cache for the constant memory can eliminate
most of the memory accesses.
FIGURE 8.11
Using registers to reduce memory accesses in the FHd kernel.
157
8.3 Computing FHd


An analysis of the loop in Figure 8.11 reveals that the k-space elements
are indeed excellent candidates for constant memory. The index used for
accessing kx, ky, and kz is m, which is independent of threadIdx, which
means that all threads in a warp will be accessing the same element of
kx, ky, and kz. This is an ideal access pattern for cached constant memory;
every time an element is brought into the cache, it will be used at least by
all 32 threads in a warp in the G80. This means that for every 32 accesses
to the constant memory, at least 31 of them will be served by the cache.
This allows the cache to effectively eliminate 96% or more of the accesses
to the constant memory. Better yet, each time a constant is accessed from
the cache, it can be broadcast to all the threads in a warp. This means that
no delays are incurred due to any bank conflicts in the access to the cache.
This makes constant memory almost as efficient as registers for accessing
k-space elements.2
There is, however, a technical issue involved in placing the k-space ele-
ments into the constant memory. Recall that constant memory has a capac-
ity of 64 kB, but the size of the k-space samples can be much larger, on the
order of hundreds of thousands or even millions. A typical way of working
around the limitation of constant memory capacity is to break down a large
dataset into chunks or 64 kB or smaller. The developer must reorganize the
kernel so the kernel will be invoked multiple times, with each invocation of
the kernel consuming only a chunk of the large dataset. This turns out to be
quite easy for the cmpFHd kernel.
A careful examination of the loop in Figure 8.11 reveals that all threads
will sequentially march through the k-space arrays. That is, all threads in
the grid access the same k-space element during each iteration. For large
datasets, the loop in the kernel simply iterates more times. This means that
we can divide up the loop into sections, with each section processing a
chunk of the k-space elements that fit into the 64-kB capacity of the con-
stant memory.3 The host code now invokes the kernel multiple times. Each
time the host invokes the kernel, it places a new chunk into the constant
memory
before
calling
the
kernel
function.
This
is
illustrated
in
Figure 8.12.
2The reason why a constant memory access is not exactly as efficient as a register access
is that a memory load instruction is still needed to access the constant memory.
3Note that not all accesses to read-only data are as favorable for constant memory as what
we have here. In Chapter 10, we present a case where threads in different blocks access
different elements in the same iteration. This more diverged access pattern makes it much
more difficult to fit enough of the data into the constant memory for a kernel launch.
158
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


In Figure 8.12, the cmpFHd kernel is called from a loop. The code
assumes that the kx, ky, and kz arrays are in the host memory. The dimen-
sion of kx, ky, and kz is given by M. At each iteration, the host code calls
the cudaMemcpy() function to transfer a chunk of the k-space data into the
device constant memory. The kernel is then invoked to process the chunk.
Note that when M is not a perfect multiple of CHUNK_SIZE, the host code
will need to have an additional round of cudaMemcpy and one more kernel
invocation to finish the remaining k-space data.
Figure 8.13 shows the revised kernel that accesses the k-space data from
constant memory. Note that pointers to kx, ky, and kz are no longer in the
parameter list of the kernel function. Because we cannot use pointers to
access variables in the constant memory, the kx_c, ky_c, and kz_c arrays
are accessed as global variables declared under the __constant__ keyword,
as shown Figure 8.12.4 By accessing these elements from the constant
FIGURE 8.12
Chunking k-space data to fit into constant memory.
4As we will discuss in Chapter 12, future generations of CUDA architectures and pro-
gramming models will likely allow pointers to constant memories. This will allow one
to use the same kernel structure and launch statements for both situations and simplify
the work needed when moving a data structure between global memory and constant
memory.
159
8.3 Computing FHd


cache, the kernel now has effectively only four global memory accesses to
the rMu and iMu arrays. The compiler will typically recognize that the four
array accesses are made to only two locations. It will only perform two
global accesses, one to rMu[m] and one to iMu[m]. The values will be
stored in temporary register variables for use in the other two. This makes
the final number of memory accesses two. The compute-to-memory access
ratio is up to 13:2. This is still not quite the desired 10:1 ratio but is suffi-
ciently high that the memory bandwidth limitation is no longer the only fac-
tor that limits performance. As we will see, we can perform a few other
optimizations that make computation more efficient and further improve
performance.
If we ran the code in Figures 8.12 and 8.13, we would find out that the
performance enhancement was not as high as we expected. As it turns out,
the code shown in these figures does not result in as much memory band-
width reduction as we expected. The reason is because the constant cache
does not perform very well for the code. This has to do with the design
of the constant cache and the memory layout of the k-space data. As shown
in Figure 8.14, each constant cache entry is designed to store multiple con-
secutive words. This design reduces the cost of constant cache hardware
FIGURE 8.13
FHd kernel revised to use constant memory.
160
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


design. If multiple data elements that are used by each thread are not in
consecutive words, as illustrated in Figure 8.14A, they will end up taking
up multiple cache entries. Due to cost constraints, the constant cache has
only a very small number of entries. As shown in Figures 8.12 and 8.13,
the k-space data is stored in three arrays: kx_c, ky_c, and kz_c. During
each iteration of the loop, three entries of the constant cache are needed
to hold the three k-space elements being processed. Because different warps
can be at very different iterations, they may require many entries altogether.
As it turns out, the G80 cache capacity was not sufficient to provide a
sufficient number of entries for all the warps active in an SM.
The problem of inefficient use of cache entries has been well studied in
the literature and can be solved by adjusting the memory layout of the
k-space data. The solution is illustrated in Figure 8.14B and the code
based on this solution in Figures 8.15. Rather than having the x, y, and z
components of the k-space data stored in three separate arrays, the solution
stores these components in an array whose elements as a struct. In the
literature, this style of declaration is often referred to as an array of structs.
The declaration of the array is shown at the top of Figure 8.15. By storing
the x, y, and z components in the three fields of an array element, the devel-
oper forces these components to be stored in consecutive locations of the
constant memory. Therefore, all three components used by an iteration
can now fit into one cache entry, reducing the number of entries needed
to support the execution of all the active warps. Note that, because we have
only one array to hold all k-space data, we can just use one cudaMemcpy
to copy the entire chunk to the device constant memory. The size of the
transfer is adjusted from 4*CHUNK_SIZE to 12*CHUNK_SIZE to reflect the
transfer of all the three components in one cudaMemcpy call.
kx[i] ky[i] kz[i] phi[i]
Scan data
kx
kx[i]
ky[i]
Scan data
kz
phi
ky[i]
phi[i]
Constant memory
Constant memory
k-space data stored in separate arrays.
A
B
k-space data stored in an array
whose elements are structs.
ky
FIGURE 8.14
Effect of k-space data layout on constant cache efficiency.
161
8.3 Computing FHd


With the new data structure layout, we also need to revise the kernel so
the access is done according to the new layout. The new kernel is shown
in Figure 8.16. Note that kx[m] has become k[m].x, ky[m] has become
k[m].y, and so on. As we will see later, this small change to the code
can result in significant enhancement of its execution speed.
FIGURE 8.15
Adjusting k-space data layout to improve cache efficiency.
FIGURE 8.16
Adjusting the k-space data memory layout in the FHd kernel.
162
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


Step 3. Using Hardware Trigonometry Functions
CUDA offers hardware mathematic functions that provide much higher
throughput than their software counter parts. These functions are imple-
mented as hardware instructions executed by the special function units
(SFUs). The procedure for using these functions is quite easy. In the case
of the cmpFHd kernel, we need to change the calls to sin and cos functions
into their hardware versions: __sin and __cos. These are intrinsic functions
that are recognized by the compiler and translated into SFU instructions.
Because these functions are called in a heavily executed loop body, we
expect that the change will result in a very significant performance
improvement. The resulting cmpFHd kernel is shown in Figure 8.17.
We need to be careful about the reduced accuracy when switching from
software functions to hardware functions. As we discussed in Chapter 7,
hardware implementations currently have slightly less accuracy than soft-
ware libraries. In the case of MRI, we need to make sure that the hardware
implementation passes test cases that measure the SNR of the resulting
image, as defined in Figure 8.18. The testing process involves a “perfect”
image (I0). We use a reverse process to generate corresponding “scanned”
k-space data that are synthesized. The synthesized scanned data are
then processed by the proposed reconstruction system to generate a
FIGURE 8.17
Using hardware __sin() and __cos() functions.
163
8.3 Computing FHd


reconstructed image (I). The values of the voxels in the perfect and recon-
structed images are then plugged into the mean square error (MSE), peak
signal-to-noise ratio (PSNR), and SNR formulas in Figure 8.18.
The criteria for passing the test depend on how the image will be applied.
In our case, we worked with the MRI clinical experts to ensure that the SNR
changes due to hardware functions is well within the accepted limits for
their applications. In applications where the images are used by physicians
for injury or disease evaluation, one also needs to have visual inspection of
the image quality. Figure 8.19 shows the visual comparison of the original
“true” image. It also illustrates that the PSNR achieved by both CPU
double-precision and single-precision implementations was 27.6 dB, an
acceptable level for the application. A visual inspection also shows that the
reconstructed image does, indeed, correspond well with the original image.
The advantage of iterative reconstruction compared to a simple bilinear
interpolation gridding/inverse fast Fourier transform (iFFT) is also obvious
in Figure 8.19. The image reconstructed with the simple gridding/iFFT has
a PSNR of only 16.8 dB, substantially lower than the PSNR of 27.6 dB
achieved by the iterative reconstruction method. A visual inspection of
the gridding/iFFT image in Part 2 of Figure 8.19 reveals severe artifacts
that can significantly impact the usability of the image for diagnostic pur-
poses. These artifacts do not occur in the images from the iterative recon-
struction method.
When we moved from double-precision to single-precision arithmetic on
the CPU, there was no measurable degradation of PSNR, which remained at
27.6 dB. When we moved the trigonometric function from the software
library to the hardware units, we observed a negligible degradation of
PSNR, from 27.6 dB to 27.5 dB. The slight loss of PSNR is within an
acceptable range for the application. A visual inspection confirms that the
∑∑ (I(i, j) − I0(i, j))2
i
j
MSE = mn
1
)
max(I0(i, j))
(
MSE
PSNR = 20 log10
∑∑I0(i , j)2
=
As
mn
1
i
j
)
(
MSE
As
SNR = 20 log10
Netravali, A. N., & Haskell, B. G. (1995). Digital pictures: Representation, compression, and
standards (2nd ed.). New York, NY:  Plenum Press.
FIGURE 8.18
Metrics used to validate the accuracy of hardware functions. I0 is the perfect
image; I is the reconstructed image. MSE, mean square error; PSNR, peak signal-
to-noise ratio; SNR, signal-to-noise ratio.
164
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


(1) True
(2) Gridded
41.7% error
PSNR = 16.8 dB
(3) CPU.DP
12.1% error
PSNR = 27.6 dB
(4) CPU.SP
12.0% error
PSNR = 27.6 dB
(5) GPU.Base
12.1% error
PSNR = 27.6 dB
(6) GPU.RegAlloc
12.1% error
PSNR = 27.6 dB
(7) GPU.Coalesce
12.1% error
PSNR = 27.6 dB
(8) GPU.ConstMem
12.1% error
PSNR = 27.6 dB
(9) GPU.FastTrig
12.1% error
PSNR = 27.5 dB
FIGURE 8.19
Validation of floating-point precision and accuracy of the different FHd
implementations.
165
8.3 Computing FHd


reconstructed image does not have significant artifacts compared to the
original image.
Step 4. Experimental Performance Tuning
Up to this point, we have not determined the appropriate values for the con-
figuration parameters for the kernel; for example, we need to determine the
optimal number of threads for each block. On one hand, using a large num-
ber of threads in a block is necessary to fully utilize the thread capacity of
each SM (given that only eight blocks can be assigned to each SM). On the
other hand, having more threads in each block increases the register usage
of each block and can reduce the number of blocks that can fit into an SM.
Some possible values of number of threads per block are 32, 64, 128, 256,
and 512. One could also consider non-power-of-two numbers.
One also needs to determine the number of k-space scan points per grid.
All the scan point data consumed by a grid must fit into the 64-kB constant
memory. This translates to 16 K single-precision floating point numbers.
Because each scan point requires three single-precision, floating-point data,
we can have up to 4 K scan points if we want to use power-of-two scan
points in each grid for convenient loop control. Some possible numbers
are 32, 64, 128, 256, 1024, 2048, and 4096. Intuitively, the larger numbers
should be better because they require fewer kernel innovations.
Another kernel configuration parameter is the number of times one
should unroll the body of the for loop. On one hand, unrolling the loop
can reduce the number of overhead instructions and potentially reduce the
number of clock cycles to process each k-space sample data. On the other
hand, too much unrolling can potentially increase the usage of registers
and reduce the number of blocks that can fit into an SM.
Note that the effects of these configurations are not isolated from each
other. Increasing one parameter value can potentially use the resource that
could be used to increase another parameter value. As a result, one must
evaluate these parameters jointly in an experimental manner; that is, one
may need to change the source code for each joint configuration and mea-
sure the run time. There can be a large number of source code versions to
try. In the case of FHd, the performance improves about 20% by systemati-
cally searching all the combinations and choosing the one with the best
measured runtime, as compared to a heuristic tuning search effort that
explores some promising trends. Ryoo et al. presented a Pareto-optimal-
curve-based method to screen away most of the inferior combinations using
[Ryoo 2008].
166
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


8.4 FINAL EVALUATION
To obtain a reasonable baseline, we implemented two versions of FHd on
the CPU. Version CPU.DP uses double-precision for all floating-point
values and operations, while version CPU.SP uses single-precision. Both
CPU versions are compiled with the Intel Cþþ Compiler (icc, version
10.1) using flags -O3 -msse3 -axT -vec-report3 -fp-model fast ¼ 2,
which (1) vectorizes the algorithm’s dominant loops using instructions
tuned for the Core 2 architecture, and (2) links the trigonometric operations
to fast, approximate functions in the math library. Based on experimental
tuning with a smaller dataset, the inner loops are unrolled by a factor of
four and the scan data are tiled to improve locality in the L1 cache.
Each GPU version of FHd is compiled using the NVIDIA CUDA com-
piler driver nvcc -O3 (version 1.1) and executed on a 1.35-GHz NVIDIA
Quadro FX 5600. The Quadro card is housed in a system with a 2.4-GHz
dual-socket, dual-core AMD Opteron 2216 CPU. Each core has a 1-MB
L2 cache. The CPU versions use p-threads to execute on all four cores of
the 2.66-GHz Intel Core 2 Extreme quad-core CPU, which has peak the-
oretical capacity of 21.2 gigaflops per core and a 4-MB L2 cache. The CPU
versions perform substantially better on the Core 2 Extreme quad-core than
on the dual-socket, dual-core Opteron; therefore, we will use the Core
2 Extreme quad-core results for the CPU.
All reconstructions use the CPU version of the linear solver, which exe-
cutes 60 iterations on the Quadro FX 5600. Two versions of Q were com-
puted on the Core 2 Extreme, one using double-precision and the other
using single-precision. The single-precision Q was used for all GPU-based
reconstructions and for the reconstruction involving CPU.SP, while the dou-
ble-precision Q was used only for the reconstruction involving CPU.DP. As
the computation of Q is not on the reconstruction’s critical path, we give Q
no further consideration.
To facilitate comparison of the iterative reconstruction with a conven-
tional reconstruction, we also evaluated a reconstruction based on bilinear
interpolation gridding and iFFT. Our version of the gridded reconstruction
is not optimized for performance, but it is already quite fast.
All reconstructions were performed on sample data obtained from a
simulated, three-dimensional, non-Cartesian scan of a phantom image.
There were 284,592 sample points in the scan dataset, and the image was
reconstructed at 1283 resolution, for a total of 221 voxels. In the first set
of experiments, the simulated data contained no noise. In the second set of
experiments, we added complex white Gaussian noise to the simulated data.
167
8.4 Final Evaluation


When determining the quality of the reconstructed images, the percent error
and PSNR metrics were used. The percent error is the root-mean-square
(RMS) of the voxel error divided by the RMS voxel value in the true image
(after the true image had been sampled at 1283 resolution).
The data (runtime, gigaflops, and images) were obtained by reconstruct-
ing each image once with each implementation of the FHd algorithm
described above. There are two exceptions to this policy. For GPU.Tune
and GPU.Multi, the time required to compute FHd was so small that run-
time variations in performance became non-negligible; therefore, for these
configurations we computed FHd three times and reported the average
performance.
As shown in Figure 8.20, the total reconstruction time for the test image
using bilinear interpolation gridding followed by iFFT required less than 1
minute on a high-end sequential CPU. This confirms that there is little
value in parallelizing this traditional reconstruction strategy. It is, however,
obvious from Part 2 in Figure 8.19 that the resulting image exhibits an
unacceptable level of artifacts.
The LS (CPU, DP) row in Figure 8.20 shows the execution timing of
reconstructing the test image using double-precision, floating-point arith-
metic on the CPU. The timing shows that the core step (Q) of calculating
FHF þ lWHW. The first observation is that the Q computation for a
moderate-resolution image based on a moderate number of k-space samples
takes un unacceptable amount of time—more than 65 h on the CPU. Note
FHd
Total
Recon.
time (m)
Gridding + FFT
(CPU,DP)
0.39
LS (CPU, DP)
519.59
LS(CPU, SP)
2678.7
0.5
342.3
0.7
1.61
343.91
LS (GPU, Naïve)
42.65
LS (GPU, CMem)
11.37
LS (GPU, CMem, 
SFU, Exp)
3.19
108X
228X
357X
Q
Reconstruction
Run time
(m)
Run
time
(m)
GFLO
P
GFLOP
Linear
solver
(m)
N/A
N/A
N/A
N/A
N/A
4009.0
0.3
518.0
0.4
1.59
260.2
5.1
41.0
5.4
1.65
72.0
18.6
9.8
22.8
1.57
7.5
178.9
1.5
144.5
1.69
FIGURE 8.20
Summary of performance improvements.
168
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


that this time is eventually reduced to 6.5 min on the GPU with all the opti-
mizations described in Section 8.3. The second observation is that the total
reconstruction time of each image requires more than 8 h, with only 1.59
min spent in the linear solver. This validates our decision to focus our paral-
lelization effort on FHd.
The LS (CPU, SP) row shows that we can reduce the execution time
significantly when we convert the computation from double-precision,
floating-point arithmetic to single-precision on the CPU. This is because
the Streaming SIMD Extensions (SSE) instructions have higher throughput;
that is, they calculate more data elements per clock cycle when executing in
single-precision mode. The execution times, however, are still unacceptable
for practical use.
The LS (GPU, Naı¨ve) row shows that a straightforward CUDA imple-
mentation can achieve a speedup of about 10 times for Q and 8 times for
the reconstruction of each image. This is a good speedup, but the resulting
execution times are still unacceptable for practical use.
The LS (GPU, CMem) row shows that significant further speedup is
achieved by using registers and constant cache to get around the global
memory
bandwidth
limitations.
These
enhancements
achieve
about
4 speedup over the naı¨ve CUDA code! This demonstrates the importance
of achieving optimal compute to global memory access (CGMA) ratios
in CUDA kernels. These enhancements give the CUDA code about a
40 speedup over the single-precision CPU code.
The LS (GPU, CMem, SPU, Exp) row illustrates the use of hardware
trigonometry functions and experimental tuning together, which resulted
in a dramatic speedup. A separate experiment, not shown here, shows that
most of the speedup comes from hardware trigonometry functions. The
total speedup over CPU single-precision code is very impressive: 357
for Q and 108 for the reconstruction of each image.
An interesting observation is that in the end, the linear solver actually
takes more time than FHd. This is because we have accelerated FHd dra-
matically (228). What used to be close to 100% of the per-image recon-
struction time now accounts for less than 50%. Any further acceleration
will now require acceleration of the linear solver, a much more difficult
type of computation for massively parallel execution.
169
8.4 Final Evaluation


8.5 EXERCISES
8.1
Loop fission splits a loop into two loops. Use the FHd code in
Figure 8.4B to enumerate the execution order of the two parts of the
outer loop body, the statements before the inner loop, and the inner
loop. (a) List the execution order of these parts from different
iterations of the outer loop before fission. (b) List the execution order
of these parts from the two loops after fission. (c) Determine if the
execution results will be identical. The execution results are identical
if all data required by a part are properly generated and preserved for
their consumption before that part executes and the execution result of
the part is not overwritten by other parts that should come after the
part in the original execution order.
8.2
Loop interchange swaps the inner loop into the outer loop and vice
versa. Use the loops from Figure 8.9 to enumerate the execution
order of the instances of loop body before and after the loop exchange.
(a) List the execution order of the loop body from different iterations
before loop interchange; identify these iterations with the values of m
and n. (b) List the execution order of the loop body from different
iterations after loop interchange. Identify these iterations with the
values of m and n. (c) Determine if the (a) and (b) execution results
will be identical. The execution results are identical if all data
required by a part are properly generated and preserved for their
consumption before that part executes and the execution result of the
part is not overwritten by other parts that should come after the part in
the original execution order.
8.3
In Figure 8.11, identify the difference between the access to x[] and
kx[] in the nature of indices used. Use the difference to explain
why it does not make sense to try to load kx[n] into a register for the
kernel shown in Figure 8.11.
8.4
During a meeting, a new graduate student told his advisor that he
improved his kernel performance by using cudaMalloc() to allocate
constant memory and cudaMemcpy() to transfer read-only data from
the CPU memory to the constant memory. If you were his advisor,
what would be your response?
170
CHAPTER 8 Application Case Study: Advanced MRI Reconstruction


References and Further Reading
Liang, Z. P., & Lauterbur, P. (1999). Principles of magnetic resonance imaging:
A signal processing perspective. New York: Wiley.
Ryoo, S., Rodrigues, C. I., Stone, S. S., Stratton, J. A., Ueng, S. Z.,
Baghsorkhi, S. S., et al. (2008). Program optimization carving for GPU com-
puting. Journal of Parallel and Distributed Computing, 68(10), 1389–1401.
http://www.gigascale.org/pubs/1313.html.
Stone, S. S., Haldar, J. P., Tsao, S. C., Hwu, W. M. W., Sutton, B. P., &
Liang, Z. P. (2008). Accelerating advanced MRI reconstruction on GPUs.
Journal of Parallel and Distributed Computing, 68(10), 1305–1306. http://
doi.acm.org/10.1145/1366230.1366276.
171
References and Further Reading


This page intentionally left blank
