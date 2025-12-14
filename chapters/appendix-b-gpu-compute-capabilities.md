# Appendix B: GPU Compute Capabilities

APPENDIX
GPU Compute Capabilities B
APPENDIX CONTENTS
B.1 GPU Compute Capability Tables ........................................................................ 245
B.2 Memory Coalescing Variations.......................................................................... 246
B.1 GPU COMPUTE CAPABILITY TABLES
As we discussed in Chapters 6–10, maximizing the kernel performance on
a particular graphics processing unit (GPU) requires knowledge of the
resource limitations in the GPU hardware. For this reason, the main hard-
ware resource provisions in each GPU are typically exposed to applications
in a standardized system called compute capability. The general specifica-
tions and features of a compute device depend on its compute capability.
For CUDA, the compute capability starts at Compute 1.0. Each higher
level of compute capability indicates a newer generation of GPU devices
with a higher number of features. In general, a higher level compute capa-
bility defines a superset of features of those at a lower level. Table B.1
shows the main dimensions of compute capability specifications. The table
also gives the numerical value of each dimension for Compute 1.0. Each
higher level of compute capability enhances one more of these dimensions
as follows:
Compute Capability 1.1 adds support for atomic functions operating on
32-bit words in global memory.
Compute Capability 1.2 adds support for atomic functions operating in
shared memory, atomic functions operating on 64-bit words in global
memory, and warp vote functions. The number of registers per multipro-
cessor is increased to 16,384, the maximum number of active warps per
multiprocessor is 32, and the maximum number of active threads per
multiprocessor is 1024. Memory coalescing is improved (see below).
Compute Capability 1.3 adds support for double-precision, floating-
point numbers and operations.
245


Depending on the time of its introduction, each GPU product supports up to
a particular generation of compute capability. The compute capability and
number of multiprocessors of all CUDA-enabled devices are given in
Table B.2.
B.2 MEMORY COALESCING VARIATIONS
Each level of compute capability also specifies a different level of hardware
memory coalescing capability. Knowing the compute capability, one can
determine the number of global memory transactions that a load instruction
Table B.1 Main Dimensions of Compute Capability and the Attributes of
Compute 1.0
Features
Compute 1.0
Number of stream processors per SM
8
Maximum number of threads per block
512
Maximum grid dimension (x, y)
65,535, 65,535
Maximum block dimension (x, y, z)
512, 512, 64
Threads in a warp
32
Registers per SM
8192 (8 K)
Shared memory per SM
16,384 (16 K)
Banks in shared memory
16
Total constant memory
65,536 (64 K)
Cache working set for constants per SM
8192 (8 K)
Local memory per thread
16,384 (16 K)
Cache working set for texture per SM
6 to 8 kB
Maximum number of active blocks per SM
8
Maximum active warps per SM
24
Maximum active threads per SM
768
1D texture bound to CUDA array—maximum width
213
1D texture bound to linear memory–maximum width
227
2D texture bound to linear memory or CUDA array—
maximum dimension (x, y)
216, 215
3D texture bound to a CUDA array—maximum
dimension (x, y, z)
211, 211, 211
Maximum kernel size
2 million microcode
instructions
246
APPENDIX B GPU Compute Capabilities


Table B.2 Many Device-Specific Features and Sizes Can Be Determined
Calling the Runtime CUDA Function cudaGetDeviceProperties() (See
CUDA Programming Guide for Details)
Product Name
Number of
Multiprocessors
Compute
Capability
GeForce
GTX 295
2  30
1.3
GTX 285, GTX 280, GTX275
30
1.3
GTX 260
24
1.3
9800 GX2
2  16
1.1
GTS 250, GTS 150, 9800 GTX, 9800
GTXþ, 8800 GTS 512
16
1.1
8800 Ultra, 8800 GTX
16
1.0
9800 GT, 8800 GT, GTX 280 M, 9800 M
GTX
14
1.1
GT 130, 9600 GSO, 8800 GS, 8800 M
GTX, GTX 260 M, 9800 M GT
12
1.1
8800 GTS
12
1.0
9600 GT, 8800 M GTS, 9800 M GTS
8
1.1
9700 M GT
6
1.1
GT 120, 9500 GT, 8600 GTS, 8600 GT,
9700 M GT, 9650 M GS, 9600 M GT,
9600 M GS, 9500 M GS, 8700 M GT,
8600 M GT, 8600 M GS
4
1.1
G100, 8500 GT, 8400 GS, 8400 M GT
2
1.1
9500 M G, 9300 M G, 8400 M GS,
9400 mGPU, 9300 mGPU, 8300 mGPU,
8200 mGPU, 8100 mGPU, 9300 M GS,
9200 M GS, 9100 M G, 8400 M G
1
1.1
Tesla
S1070
4  30
1.3
C1060
30
1.3
S870
4  16
1.0
D870
2  16
1.0
C870
16
1.0
Quadro
Plex 2200 D2
2  30
1.3
Plex 2100 D4
4  14
1.1
Plex 2100 Model S4
4  16
1.0
(continued)
247
APPENDIX B GPU Compute Capabilities


in a warp will incur. In Compute 1.0 and Compute 1.1, memory transac-
tions are done for memory 64- or 128-byte segments. Coalescing of
accesses in a warp requires that the kth thread in a warp accesses the kth
word in a 64-byte segment when accessing 32-byte words (or the kth word
in two contiguous 128-byte segments when accessing 128-byte words). Not
all threads need to participate for coalescing to work. In the top case in
Figure B.1, one of the threads in a warp did not participate, but the accesses
still coalesced into one transaction.
In particular, all accesses must be in sequence. If one or more of the
accesses are out of sequence, the accesses will no longer be coalesced. In
the middle part of Figure B.1, two of the accesses are out of sequence,
and the accesses are not coalesced; 16 transactions to the global memory
are necessary for the access.
In Compute 1.2 and above, the global memory transactions are issued in
32-, 64-, or 128-byte segments. Having a smaller segment size allows the
hardware to reduce the waste of global memory bandwidth for some less
coherent warp access patterns.
Table B.2 Many Device-Specific Features and Sizes Can Be Determined
Calling the Runtime CUDA Function cudaGetDeviceProperties() (See
CUDA Programming Guide for Details)—cont’d
Product Name
Number of
Multiprocessors
Compute
Capability
Plex 1000 Model IV
2  16
1.0
FX 5800
30
1.3
FX 4800
24
1.3
FX 4700 X2
2  14
1.1
FX 3700 M
16
1.1
FX 5600
16
1.0
FX 3700
14
1.1
FX 3600 M
12
1.1
FX 4600
12
1.0
FX 2700 M
6
1.1
FX 1700, FX 1700 M, FX 570, FX 570 M,
NVS 320 M, FX 1600 M, FX 770 M
4
1.1
FX 370, NVS 290, NVS 140 M, NVS
135 M, FX 360 M
2
1.1
FX 370 M, NVS 130 M
1
1.1
248
APPENDIX B GPU Compute Capabilities


Figure B.2 illustrates improvements in memory coalescing in Compute
1.2. The top part shows that warp accesses within a segment can be out
of sequence and still be fully coalesced into one transaction. The middle
part shows that the access can be nonaligned across a 128-byte boundary.
One extra 32-byte segment transaction will be issued, and the accesses
Coalesces—1 transaction
Out of sequence—16 transactions
Misaligned—16 transactions
FIGURE B1
Memory coalescing in Compute 1.0 and 1.1.
1 transaction—64B segment
2 transactions—64B and 32B segments 
1 transaction—128B segment
2
FIGURE B2
Memory coalescing in Compute 1.2 and above.
249
APPENDIX B GPU Compute Capabilities


are still coalesced. The bottom part shows that, if warp accesses are not
aligned but stay within a 128-byte boundary, a single 128-byte segment
transaction will be used to access all of the words involved. In these two
cases, the global memory bandwidth consumption is much less than that
in Compute 1.0 or 1.1, where 16 transactions of 64-byte segments would
be used.
250
APPENDIX B GPU Compute Capabilities
