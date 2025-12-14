# Chapter 2: History of GPU Computing

CHAPTER
History of GPU Computing 2
CHAPTER CONTENTS
2.1 Evolution of Graphics Pipelines .......................................................................... 21
2.1.1 The Era of Fixed-Function Graphics Pipelines.....................................22
2.1.2 Evolution of Programmable Real-Time Graphics..................................26
2.1.3 Unified Graphics and Computing Processors.......................................29
2.1.4 GPGPU: An Intermediate Step...........................................................31
2.2 GPU Computing .................................................................................................. 32
2.2.1 Scalable GPUs .................................................................................33
2.2.2 Recent Developments .......................................................................34
2.3 Future Trends..................................................................................................... 34
References and Further Reading ............................................................................. 35
INTRODUCTION
To CUDA and OpenCL programmers, graphics processing units (GPUs)
are massively parallel numeric computing processors programmed in C with
extensions. One needs not understand graphics algorithms or terminology in
order to be able to program these processors. However, understanding the
graphics heritage of these processors illuminates the strengths and weak-
nesses of these processors with respect to major computational patterns. In
particular, the history helps to clarify the rationale behind major architectural
design decisions of modern programmable GPUs: massive multithreading,
relatively small cache memories compared to central processing units
(CPUs), and bandwidth-centric memory interface design. Insights into the
historical developments will also likely give the reader the context needed
to project the future evolution of GPUs as computing devices.
2.1 EVOLUTION OF GRAPHICS PIPELINES
Three-dimensional (3D) graphics pipeline hardware evolved from the large
expensive systems of the early 1980s to small workstations and then PC
accelerators in the mid- to late 1990s. During this period, the performance-
21


leading graphics subsystems decreased in price from $50,000 to $200.
During the same period, the performance increased from 50 million pixels
per second to 1 billion pixels per second and from 100,000 vertices per
second to 10 million vertices per second. Although these advancements have
much to do with the relentlessly shrinking feature sizes of semiconductor
devices, they also have resulted from innovations in graphics algorithms
and hardware design that have shaped the native hardware capabilities of
modern GPUs.
The remarkable advancement of graphics hardware performance has
been driven by the market demand for high-quality, real-time graphics in
computer applications. In an electronic gaming application, for example,
one needs to render ever more complex scenes at an ever-increasing resolu-
tion at a rate of 60 frames per second. The net result is that over the last
30 years graphics architecture has evolved from being a simple pipeline
for drawing wire-frame diagrams to a highly parallel design consisting of
several deep parallel pipelines capable of rendering the complex interactive
imagery of 3D scenes. Concurrently, many of the hardware functionalities
involved became far more sophisticated and user programmable.
2.1.1 The Era of Fixed-Function Graphics Pipelines
From the early 1980s to the late 1990s, the leading performance graphics
hardware was fixed-function pipelines that were configurable but not pro-
grammable. In that same era, major graphics application programming
interface (API) libraries became popular. An API is a standardized layer
of software (i.e., a collection of library functions) that allows applications
(such as games) to use software or hardware services and functionality.
An API, for example, can allow a game to send commands to a graphics
processing unit to draw objects on a display. One such API is DirectX,
Microsoft’s proprietary API for media functionality. The Direct3D com-
ponent of DirectX provides interface functions to graphics processors.
The other major API is OpenGL, an open standard API supported by
multiple vendors and popular in professional workstation applications. This
era of fixed-function graphics pipeline roughly corresponds to the first
seven generations of DirectX.
Figure 2.1 shows an example of fixed-function graphics pipeline in early
NVIDIA GeForce GPUs. The host interface receives graphics commands
and data from the CPU. The commands are typically given by application
programs by calling an API function. The host interface typically contains
a specialized direct memory access (DMA) hardware to efficiently transfer
22
CHAPTER 2 History of GPU Computing


bulk data to and from the host system memory to the graphics pipeline.
The host interface also communicates back the status and result data of
executing the commands.
Before we describe the other stages of the pipeline, we should clarify
that the term vertex usually refers to the corner of a polygon. The GeForce
graphics pipeline is designed to render triangles, so the term vertex is typi-
cally used in this case to refer to the corners of a triangle. The surface of
an object is drawn as a collection of triangles. The finer the sizes of the
triangles are, the better the quality of the picture typically becomes. The
vertex control stage in Figure 2.1 receives parameterized triangle data from
the CPU. The vertex control stage then converts the triangle data into a
form that the hardware understands and places the prepared data into the
vertex cache.
The vertex shading, transform, and lighting (VS/T&L) stage in Figure 2.1
transforms vertices and assigns per-vertex values (e.g., colors, normals,
texture coordinates, tangents). The shading is done by the pixel shader hard-
ware. The vertex shader can assign a color to each vertex, but color is not
applied to triangle pixels until later. The triangle setup stage further creates
Host
CPU
GPU
Host interface
Vertex
cache
VS/T & L
Triangle setup
Raster
Shader
Frame
ROP
Frame
buffer
memory
FBI
Vertex control
Texture
cache
FIGURE 2.1
A fixed-function NVIDIA GeForce graphics pipeline.
23
2.1 Evolution of Graphics Pipelines


edge equations that are used to interpolate colors and other per-vertex data
(such as texture coordinates) across the pixels touched by the triangle. The
raster stage determines which pixels are contained in each triangle. For each
of these pixels, the raster stage interpolates per-vertex values necessary for
shading the pixel, including the color, position, and texture position that will
be shaded (painted) on the pixel.
The shader stage in Figure 2.1 determines the final color of each pixel.
This can be generated as a combined effect of many techniques: interpola-
tion of vertex colors, texture mapping, per-pixel lighting mathematics,
reflections, and more. Many effects that make the rendered images more
realistic are incorporated in the shader stage. Figure 2.2 illustrates texture
mapping, one of the shader stage functionalities. It shows an example in
which a world map texture is mapped onto a sphere object. Note that the
sphere object is described as a large collection of triangles. Although
the shader stage must perform only a small number of coordinate transform
Sphere with no texture
Sphere with texture
Texture image
Texture image
Vn
Vp
Ve
u
v
FIGURE 2.2
Texture mapping example: painting a world map texture image onto a globe
object.
24
CHAPTER 2 History of GPU Computing


calculations to identify the exact coordinates of the texture point that will
be painted on a point in one of the triangles that describes the sphere object,
the sheer number of pixels covered by the image requires the shader stage
to perform a very large number of coordinate transforms for each frame.
The raster operation (ROP) stage in Figure 2.2 performs the final raster
operations on the pixels. It performs color raster operations that blend the
color of overlapping/adjacent objects for transparency and antialiasing
effects. It also determines the visible objects for a given viewpoint and
discards the occluded pixels. A pixel becomes occluded when it is blocked
by pixels from other objects according to the given view point.
Figure 2.3 illustrates antialiasing, one of the ROP stage operations.
Notice the three adjacent triangles with a black background. In the aliased
output, each pixel assumes the color of one of the objects or the back-
ground. The limited resolution makes the edges look crooked and the
shapes of the objects distorted. The problem is that many pixels are partly
in one object and partly in another object or the background. Forcing these
pixels to assume the color of one of the objects introduces distortion into
the edges of the objects. The antialiasing operation gives each pixel a color
that is blended, or linearly combined, from the colors of all the objects and
background that partially overlap the pixel. The contribution of each object
to the color of the pixel is the amount of the pixel that the object overlaps.
Finally, the frame buffer interface (FBI) stage in Figure 2.1 manages
memory reads from and writes to the display frame buffer memory. For
high-resolution displays, there is a very high bandwidth requirement in
Triangle geometry
Aliased
Antialiased
FIGURE 2.3
Example of antialiasing operations.
25
2.1 Evolution of Graphics Pipelines


accessing the frame buffer. Such bandwidth is achieved by two strategies.
One is that graphics pipelines typically use special memory designs that
provide higher bandwidth than the system memories. Second, the FBI
simultaneously manages multiple memory channels that connect to multiple
memory banks. The combined bandwidth improvement of multiple chan-
nels and special memory structures gives the frame buffers much higher
bandwidth than their contemporaneous system memories. Such high mem-
ory bandwidth has continued to this day and has become a distinguishing
feature of modern GPU design.
For two decades, each generation of hardware and its corresponding
generation of API brought incremental improvements to the various stages
of the graphics pipeline. Although each generation introduced additional
hardware resources and configurability to the pipeline stages, developers
were growing more sophisticated and asking for more new features than
could be reasonably offered as built-in fixed functions. The obvious next
step was to make some of these graphics pipeline stages into programmable
processors.
2.1.2 Evolution of Programmable Real-Time Graphics
In 2001, the NVIDIA GeForce 3 took the first step toward achieving true
general shader programmability. It exposed the application developer to
what had been the private internal instruction set of the floating-point vertex
engine (VS/T&L stage). This coincided with the release of Microsoft’s
DirectX 8 and OpenGL vertex shader extensions. Later GPUs, at the time
of DirectX 9, extended general programmability and floating-point capa-
bility to the pixel shader stage and made texture accessible from the vertex
shader stage. The ATI Radeon 9700, introduced in 2002, featured a pro-
grammable 24-bit floating-point pixel shader processor programmed with
DirectX 9 and OpenGL. The GeForce FX added 32-bit floating-point pixel
processors. These programmable pixel shader processors were part of a
general trend toward unifying the functionality of the different stages as seen
by the application programmer. The GeForce 6800 and 7800 series were
built with separate processor designs dedicated to vertex and pixel proces-
sing. The XBox 360 introduced an early unified processor GPU in 2005,
allowing vertex and pixel shaders to execute on the same processor.
In graphics pipelines, certain stages do a great deal of floating-point arith-
metic on completely independent data, such as transforming the positions of
triangle vertices or generating pixel colors. This data independence as the
dominating application characteristic is a key difference between the design
26
CHAPTER 2 History of GPU Computing


assumption for GPUs and CPUs. A single frame, rendered in 1/60th of a
second, might have a million triangles and 6 million pixels. The opportunity
to use hardware parallelism to exploit this data independence is tremendous.
The specific functions executed at a few graphics pipeline stages vary
with rendering algorithms. Such variation has motivated the hardware
designers to make those pipeline stages programmable. Two particular
programmable stages stand out: the vertex shader and the pixel shader.
Vertex shader programs map the positions of triangle vertices onto the
screen, altering their position, color, or orientation. Typically, a vertex
shader thread reads a floating-point (x, y, z, w) vertex position and computes
a floating-point (x, y, z) screen position. Geometry shader programs operate
on primitives defined by multiple vertices, changing them or generating
additional primitives. Vertex shader programs and geometry shader pro-
grams execute on the vertex shader (VS/T&L) stage of the graphics pipeline.
A shader program calculates the floating-point red, green, blue, alpha
(RGBA) color contribution to the rendered image at its pixel sample (x, y)
image position. These programs execute on the shader stage of the graphics
pipeline. For all three types of graphics shader programs, program instances
can be run in parallel, because each works on independent data, produces inde-
pendent results, and has no side effects. This property has motivated the design
of the programmable pipeline stages into massively parallel processors.
Figure 2.4 shows an example of a programmable pipeline that employs a
vertex processor and a fragment (pixel) processor. The programmable vertex
processor executes the programs designated to the vertex shader stage, and
the programmable fragment processor executes the programs designated to
the (pixel) shader stage. Between these programmable graphics pipeline
stages are dozens of fixed-function stages that perform well-defined tasks
far more efficiently than a programmable processor could and which would
benefit far less from programmability. For example, between the vertex pro-
cessing stage and the pixel (fragment) processing stage is a rasterizer (raster-
ization and interpolation), a complex state machine that determines exactly
which pixels (and portions thereof) lie within each geometric primitive’s
boundaries. Together, the mix of programmable and fixed-function stages
is engineered to balance extreme performance with user control over the ren-
dering algorithms.
Common rendering algorithms perform a single pass over input primi-
tives and access other memory resources in a highly coherent manner. That
is, these algorithms tend to simultaneously access contiguous memory loca-
tions, such as all triangles or all pixels in a neighborhood. As a result, these
algorithms exhibit excellent efficiency in memory bandwidth utilization
27
2.1 Evolution of Graphics Pipelines


3D application
or game
3D API
Commands
3D API:
OpenGL or
Direct3D
CPU – GPU boundary
CPU
Primitive
assembly
Rasterization and
interpolation
Assembled
polygons,
lines, and
points
GPU
command and 
data stream
Raster
operations
Framebuffer
Pixel
updates
GPU
front
end
Vertex index
stream
Pixel
location
stream
GPU
Transformed
vertices
Rasterized
pretransformed
fragments
Transformed
fragments
Pretransformed
Vertices
Programmable
vertex
processor
Programmable
fragment
processor
FIGURE 2.4
Example of a separate vertex processor and fragment processor in a programmable graphics pipeline.
28
CHAPTER 2 History of GPU Computing


and are largely insensitive to memory latency. Combined with a pixel
shader workload that is usually compute limited, these characteristics have
guided GPUs along a different evolutionary path than CPUs. In particular,
whereas the CPU die area is dominated by cache memories, GPUs are
dominated by floating-point datapath and fixed-function logic. GPU mem-
ory interfaces emphasize bandwidth over latency (as latency can be readily
hidden by massively parallel execution); indeed, bandwidth is typically
many times higher than that for a CPU, exceeding 100 GB/s in more recent
designs.
2.1.3 Unified Graphics and Computing Processors
Introduced in 2006, the GeForce 8800 GPU mapped the separate program-
mable graphics stages to an array of unified processors; the logical graphics
pipeline is physically a recirculating path that visits these processors three
times, with much fixed-function graphics logic between visits. This is illu-
strated in Figure 2.5. The unified processor array allows dynamic partition-
ing of the array to vertex shading, geometry processing, and pixel
processing. Because different rendering algorithms present wildly different
loads among the three programmable stages, this unification allows the
same pool of execution resources to be dynamically allocated to different
pipeline stages and achieve better load balance.
The GeForce 8800 hardware corresponds to the DirectX 10 API genera-
tion. By the DirectX 10 generation, the functionality of vertex and pixel
shaders had been made identical to the programmer, and a new logical stage
was introduced, the geometry shader, to process all the vertices of a primi-
tive rather than vertices in isolation. The GeForce 8800 was designed with
DirectX 10 in mind. Developers were coming up with more sophisticated
shading algorithms, and this motivated a sharp increase in the available
shader operation rate, particularly floating-point operations. NVIDIA pur-
sued a processor design with higher operating clock frequency than what
was allowed by standard-cell methodologies in order to deliver the desired
operation throughput as area efficiently as possible. High-clock-speed
design requires substantially greater engineering effort, thus favoring the
design of one processor array rather than two (or three, given the new
geometry stage). It became worthwhile to take on the engineering chal-
lenges of a unified processor—load balancing and recirculation of a logical
pipeline onto threads of the processor array—while seeking the benefits of
one processor design. Such design paved the way for using the programma-
ble GPU processor array for general numeric computing.
29
2.1 Evolution of Graphics Pipelines


Setup / Rstr / ZCull
Data assembler
Host
SP
c
L1
TF
L1
TF
L1
TF
L1
TF
L1
TF
L1
TF
L1
TF
L1
TF
L2
L2
L2
L2
L2
L2
FB
FB
FB
FB
FB
FB
Vtx thread issue
Geom thread issue
Pixel thread issue
SP
SP
SP
SP
SP
SP
SP
SP
SP
SP
SP
SP
SP
SP
SP
Thread Processor
FIGURE 2.5
Unified programmable processor array of the GeForce 8800 GTX graphics pipeline.
30
CHAPTER 2 History of GPU Computing


2.1.4 GPGPU: An Intermediate Step
While the GPU hardware designs evolved toward more unified processors,
they increasingly resembled high-performance parallel computers. As
DirectX 9-capable GPUs became available, some researchers took notice
of the raw performance growth path of GPUs and began to explore the
use of GPUs to solve compute-intensive science and engineering problems;
however, DirectX 9 GPUs had been designed only to match the features
required by the graphics APIs. To access the computational resources, a
programmer had to cast his or her problem into native graphics operations
so the computation could be launched through OpenGL or DirectX API
calls. To run many simultaneous instances of a compute function, for exam-
ple, the computation had to be written as a pixel shader. The collection of
input data had to be stored in texture images and issued to the GPU by sub-
mitting triangles (with clipping to a rectangle shape if that was what was
desired). The output had to be cast as a set of pixels generated from the ras-
ter operations.
The fact that the GPU processor array and frame buffer memory inter-
face were designed to process graphics data proved too restrictive for gen-
eral numeric applications. In particular, the output data of the shader
programs are single pixels whose memory locations have been predeter-
mined; thus, the graphics processor array is designed with very restricted
memory reading and writing capability. Figure 2.6 illustrates the limited
Input registers
per Thread
per Shader
Fragment Program
Texture
per Context
Constants
Temp registers
Output registers
FB     Memory
FIGURE 2.6
The restricted input and output capabilities of a shader programming model.
31
2.1 Evolution of Graphics Pipelines


memory access capability of early programmable shader processor arrays;
shader programmers needed to use texture to access arbitrary memory loca-
tions for their input data. More importantly, shaders did not have the means
to perform writes with calculated memory addresses, referred to as scatter
operations, to memory. The only way to write a result to memory was to
emit it as a pixel color value, and configure the frame buffer operation stage
to write (or blend, if desired) the result to a two-dimensional frame buffer.
Furthermore, the only way to get a result from one pass of computation to
the next was to write all parallel results to a pixel frame buffer, then use that
frame buffer as a texture map input to the pixel fragment shader of the next
stage of the computation. There was also no user-defined data types; most
data had to be stored in one-, two-, or four-component vector arrays. Mapping
general computations to a GPU in this era was quite awkward. Nevertheless,
intrepid researchers demonstrated a handful of useful applications with
painstaking efforts. This field was called “GPGPU,” for general-purpose
computing on GPUs.
2.2 GPU COMPUTING
While developing the Tesla GPU architecture, NVIDIA realized its
potential usefulness would be much greater if programmers could think of
the GPU like a processor. NVIDIA selected a programming approach in
which programmers would explicitly declare the data-parallel aspects of
their workload.
For the DirectX 10 generation of graphics, NVIDIA had already begun
work on a high-efficiency floating-point and integer processor that could
run a variety of simultaneous workloads to support the logical graphics pipe-
line. The designers of the Tesla GPU architecture took another step. The
shader processors became fully programmable processors with large instruc-
tion memory, instruction cache, and instruction sequencing control logic.
The cost of these additional hardware resources was reduced by having mul-
tiple shader processors to share their instruction cache and instruction
sequencing control logic. This design style works well with graphics applica-
tions because the same shader program needs to be applied to a massive num-
ber of vertices or pixels. NVIDIA added memory load and store instructions
with random byte addressing capability to support the requirements of
compiled C programs. To nongraphics application programmers, the Tesla
GPU architecture introduced a more generic parallel programming model
with a hierarchy of parallel threads, barrier synchronization, and atomic
32
CHAPTER 2 History of GPU Computing


operations to dispatch and manage highly parallel computing work. NVIDIA
also developed the CUDA C/Cþþ compiler, libraries, and runtime software
to enable programmers to readily access the new data-parallel computation
model and develop applications. Programmers no longer need to use the
graphics API to access the GPU parallel computing capabilities. The G80
chip was based on the Tesla architecture and was used in the GeForce
8800 GTX, which was followed later by G92 and GT200.
2.2.1 Scalable GPUs
Scalability has been an attractive feature of graphics systems from the
beginning. In the early days, workstation graphics systems gave customers
a choice in pixel horsepower by varying the number of pixel processor cir-
cuit boards installed. Prior to the mid-1990s, PC graphics scaling was
almost nonexistent. There was one option: the VGA controller. As
3D-capable accelerators began to appear, there was room in the market
for a range of offerings. In 1998, 3dfx introduced multiboard scaling with
their original Scan Line Interleave (SLI) on their Voodoo2, which held
the performance crown for its time. Also in 1998, NVIDIA introduced dis-
tinct products as variants on a single architecture with Riva TNT Ultra
(high-performance) and Vanta (low-cost), first by speed binning and pack-
aging, then with separate chip designs (GeForce 2 GTS and GeForce
2 MX). At present, for a given architecture generation, four or five separate
chip designs are needed to cover the range of desktop PC performance and
price points. In addition, there are separate segments in notebook and work-
station systems. After acquiring 3dfx in 2001, NVIDIA continued the multi-
GPU SLI concept; for example, the GeForce 6800 provides multi-GPU
scalability transparently to both the programmer and the user. Functional
behavior is identical across the scaling range; one application will run
unchanged on any implementation of an architectural family.
By switching to the multicore trajectory, CPUs are scaling to higher
transistor counts by increasing the number of nearly-constant-performance
cores on a die rather than simply increasing the performance of a single
core. At this writing, the industry is transitioning from quad-core to hex-
and oct-core CPUs. Programmers are forced to find four- to eight-fold
parallelism to fully utilize these processors. Many of them resort to coarse-
grained parallelism strategies where different tasks of an application are
performed in parallel. Such applications must be rewritten often to have
more parallel tasks for each successive doubling of core count. In contrast,
the highly multithreaded GPUs encourage the use of massive, fine-grained
33
2.2 GPU Computing


data parallelism in CUDA. Efficient threading support in GPUs allows appli-
cations to expose a much larger amount of parallelism than available hard-
ware execution resources with little or no penalty. Each doubling of GPU
core count provides more hardware execution resources that exploit more
of the exposed parallelism for higher performance; that is, the GPU parallel
programming model for graphics and parallel computing is designed for
transparent and portable scalability. A graphics program or CUDA program
is written once and runs on a GPU with any number of processor cores.
2.2.2 Recent Developments
Academic and industrial work on applications using CUDA has produced
hundreds of examples of successful CUDA programs. Many of these pro-
grams run the application tens or hundreds of times faster than multicore
CPUs are capable of running them. With the introduction of tools such as
MCUDA [Stratton 2008], the parallel threads of a CUDA program can also
run efficiently on a multicore CPU, although at a lower speed than on GPUs
due to lower levels of floating-point execution resources. Examples of these
applications include n-body simulation, molecular modeling, computational
finance, and oil/gas reservoir simulation. Although many of these use sin-
gle-precision floating-point arithmetic, some problems require double pre-
cision. The arrival of double-precision floating point in GPUs enabled an
even broader range of applications to benefit from GPU acceleration.
For an exhaustive list and examples of current developments in applica-
tions that are accelerated by GPUs, visit CUDA Zone at http://www.nvidia.
com/CUDA. For resources in developing research applications, see CUDA
Research at http://www.cuda-research.org.
2.3 FUTURE TRENDS
Naturally, the number of processor cores will continue to increase in propor-
tion to increases in available transistors as silicon processes improve. In addi-
tion, GPUs will continue to enjoy vigorous architectural evolution. Despite
their demonstrated high performance on data parallel applications, GPU core
processors are still of relatively simple design. More aggressive techniques
will be introduced with each successive architecture to increase the actual
utilization of the calculating units. Because scalable parallel computing on
GPUs is still a young field, novel applications are rapidly being created.
By studying them, GPU designers will discover and implement new machine
optimizations. Chapter 12 provides more details of such future trends.
34
CHAPTER 2 History of GPU Computing


References and Further Reading
Akeley, K. (1993). Reality engine graphics. Computer Graphics (SIGGRAPH 93),
27, 109–116.
Akeley, K., & Jermoluk, T. (1988). High-performance polygon rendering.
Computer Graphics (SIGGRAPH 88), 22(4), 239–246.
Blelloch, G. B. (1990). Prefix sums and their applications. In J. H. Reif (Ed.), Syn-
thesis of parallel algorithms. San Francisco, CA: Morgan Kaufmann.
Blythe, D. (2006). The Direct3D 10 System. ACM Transactions on Graphics, 25
(3), 724–734.
Buck, I., Foley, T., Horn, D., Sugerman, J., Fatahlian, K., Houston, M., et al.
(2004).
Brooks
for
GPUs:
Stream
computing
on
graphics
hardware.
ACM Transactions on Graphics, 23(3), 777–786 (http://doi.acm.org/10.1145/
1186562.1015800).
Elder, G. (2002). Radeon 9700. In Proceedings of the ACM eurographics/SIG-
GRAPH workshop on graphics hardware 2002 (http://www.graphicshardware.
org/previous/www_2002/presentations/Hot3D-RADEON9700.ppt).
Fernando, R. (Ed.), GPU gems: Programming techniques, tips, and tricks for real-
time graphics. Reading, MA: Addison-Wesley (http://developer.nvidia.com/
object/gpu_gems_home.html).
Fernando, R., & Kilgard, M. J. (2003). The Cg tutorial: The definitive guide to pro-
grammable real-time graphics. Reading, MA: Addison-Wesley.
Foley, J., van Dam, A., Feiner, S., & Hughes, J. Interactive computer graphics:
Principles and practice, C edition (2nd ed.). Reading, MA: Addison-Wesley.
Hillis, W. D., & Steele, G. L. (1986). Data parallel algorithms. Communications of
the ACM, 29(12), 1170–1183 (http://doi.acm.org/10.1145/7902.7903).
IEEE 754R Working Group. (2006). Standard for floating-point arithmetic P754
(Draft). Piscataway, NJ: Institute of Electrical and Electronics Engineers
(http://www.validlab.com/754R/drafts/archive/2006-10-04.pdf).
Industrial Light and Magic. (2003). OpenEXR. San Mateo, CA: Industrial Light
and Magic (www.openexr.com).
Intel. (2007). Intel 64 and IA-32 Architectures optimization reference manual.
Order No. 248966-016. Santa Clara, CA: Intel Corp. (http://www3.intel.com/
design/processor/manuals/248966.pdf).
Kessenich, J., Baldwin, D., & Rost, R. (2006). The OpenGL shading language,
Language Version 1.20. Madison, AL: 3Dlabs, Inc. (http://www.opengl.org/
documentation/specs/).
Kirk, D., & Voorhies, D. (1990). The rendering architecture of the DN10000VS.
Computer Graphics (SIGGRAPH 1990), 24(4), 299–307.
Lindholm, E., Kilgard, M. J., & Moreton, H. (2001). A user-programmable vertex
engine. In Proceedings of the 28th annual ACM conference on computer gra-
phics and interactive techniques (pp. 149–158). Reading, MA: ACM Press/
Addison-Wesley.
35
References and Further Reading


Lindholm, E., Nickolls, J., Oberman, S., & Montrym, J. (2008). NVIDIA Tesla:
A unified graphics and computing architecture. IEEE Micro, 28(2), 39–55.
Microsoft.
(2003).
Microsoft
DirectX
9
programmable
graphics
pipeline.
Redmond, WA: Microsoft Press.
Microsoft. (2009). Microsoft DirectX specification. Redmond, WA: Microsoft
Press (http://msdn.microsoft.com/directx/).
Montrym, J., Baum, D., Dignam, D., & Migdal, C. (1997). InfiniteReality: A real-
time graphics system. In G. O. Owen, T. Whitted, & B. Mones-Hattal (Eds.),
Proceedings of the 24th annual ACM conference on computer graphics and
interactive techniques (pp. 293–301). Reading, MA: ACM Press/Addison-
Wesley.
Montrym, J., & Moreton, H. (2005). The GeForce 6800. IEEE Micro, 25(2),
41–51.
Moore, G. E. (1965). Cramming more components onto integrated circuits. Elec-
tronics, 38(8), 114–117.
Nguyen, H. (Ed.), (2008). GPU Gems 3. Reading, MA: Addison-Wesley.
Nickolls, J., Buck, I., Garland, M., & Skadron, K. (2008). Scalable parallel
programming with CUDA. ACM Queue, 6(2), 40–53.
NVIDIA. (2007a). NVIDIA CUDA—Compute unified device architecture, pro-
gramming guide, Version 1.1 (http://developer.download.nvidia.com/compute/
cuda/1_1/NVIDIA_CUDA_Programming_Guide_1.1.pdf).
NVIDIA. (2007b). NVIDIA compute—PTX: Parallel thread execution, ISA Version
1.1 (http://www.nvidia.com/object/io_1195170102263.html).
NVIDIA. (2009). CUDA Zone (http://www.nvidia.com/CUDA).
Nyland, L., Harris, M., & Prins, J. (2007). Fast N-body simulation with CUDA. In
H. Nguyen (Ed.), GPU Gems 3. Reading, MA: Addison-Wesley.
Oberman, S. F., & Siu, M. Y. (2005). A high-performance area-efficient multifunc-
tion interpolator. In Proceedings of the 17th IEEE symposium on computer
arithmetic (pp. 272–279). Cape Cod, MA.
Patterson, D. A., & Hennessy, J. L. (2004). Computer organization and design:
The hardware/software interface (3rd ed.). San Francisco, CA: Morgan
Kaufmann.
Pharr, M. (Ed.) (2005). GPU Gems 2: Programming techniques for high-performance
graphics and general-purpose computation. Reading, MA: Addison Wesley.
Satish, N., Harris, M., & Garland, M. Designing efficient sorting algorithms for
manycore GPUs. Proc. 23rd IEEE int’l parallel & distributed processing
symposium, May 2009.
Segal, M., & Akeley, K. (2006). The OpenGL graphics system: A specification,
Version 2.1. Mountain View, CA: Silicon Graphics (http://www.opengl.org/
documentation/specs/).
Sengupta, S., Harris, M., Zhang, Y., & Owens, J. D. (2007). Scan primitives
for GPU computing. In T. Aila & M. Segal (Eds.), Graphics hardware
(pp. 97–106). San Diego, CA: ACM Press.
36
CHAPTER 2 History of GPU Computing


Stratton, J. A., Stone, S. S., & Hwu, W. W. (2008). MCUDA: An efficient imple-
mentation of CUDA kernels for multi-core CPUs. In Proceedings of the 21st
International Workshop on Languages and Compilers for Parallel Computing
(LCPC). Canada: Edmonton.
Volkov, V., & Demmel, J. (2008). LU, QR and Cholesky factorizations using vector
capabilities of GPUs. Technical report no. UCB/EECS-2008-49. Berkeley:
EECS Department, University of California (http://www.eecs.berkeley.edu/
Pubs/TechRpts/2008/EECS-2008-49.html).
Williams, S., Oliker, L., Vuduc, R., Shalf, J., Yelick, K., & Demmel, J. (2008).
Optimization of sparse matrix-vector multiplication on emerging multicore
platforms. In Parallel computing—Special issue on revolutionary technologies
for acceleration of emerging petascale applications.
37
References and Further Reading


This page intentionally left blank
