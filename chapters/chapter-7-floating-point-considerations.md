# Chapter 7: Floating Point Considerations

CHAPTER
Floating Point
Considerations
7
CHAPTER CONTENTS
7.1 Floating-Point Format ....................................................................................... 126
7.1.1 Normalized Representation of M......................................................126
7.1.2 Excess Encoding of E .....................................................................127
7.2 Representable Numbers.................................................................................... 129
7.3 Special Bit Patterns and Precision.................................................................... 134
7.4 Arithmetic Accuracy and Rounding.................................................................... 135
7.5 Algorithm Considerations.................................................................................. 136
7.6 Summary ......................................................................................................... 138
7.7 Exercises......................................................................................................... 138
Reference.............................................................................................................. 139
INTRODUCTION
In the early days of computing, floating-point arithmetic capability was
found only in mainframes and supercomputers. Although many micropro-
cessors designed in the 1980s started to have floating-point coprocessors,
their floating-point arithmetic operations were extremely slow—about three
orders of magnitude slower than that of mainframes and supercomputers.
With advances in microprocessor technology, many microprocessors
designed in the 1990s, such as Intel Pentium III and AMD Athlon,
began to have high-performance floating-point capabilities that rivaled
supercomputers. High-speed floating-point arithmetic has become a stan-
dard feature for microprocessors and graphics processing unit (GPUs)
today. As a result, it has also become important for application program-
mers to understand and take advantage of floating-point arithmetic in devel-
oping their applications. In particular, we will focus on the accuracy of
floating-point arithmetic, the precision of floating-point number repre-
sentation, and how they should be taken into consideration in parallel
computation.
125


7.1 FLOATING-POINT FORMAT
The original IEEE 754 floating-point standard, published in 1985, was an
effort by the computer manufacturers to conform to a common represen-
tation and arithmetic behavior for floating-point data. Most, if not all,
of the computer manufacturers in the world have accepted this standard.
In particular, virtually all microprocessors designed in the future will either
fully conform to or almost fully conform to the IEEE-754 floating-point
standard and its more recent IEEE 754-2008 revision [IEEE 2008].
Therefore, it is important for application developers to understand the
concept and practical considerations of this standard.
A floating-point number system starts with the representation of
a numerical value as bit patterns. In the IEEE floating-point standard,
a numerical value is represented in three groups of bits: sign (S), exponent (E),
and mantissa (M). Each (S, E, M) pattern uniquely identifies a numeric value
according to the following formula:
Value ¼ ð1ÞS  M  f2Eg; where 1:0  M < 2:0
(1)
The interpretation of S is simple: S ¼ 0 indicates a positive number and
S ¼ 1 a negative number. Mathematically, any number, including 1,
when raised to the power of 0, results in 1; thus, the value is positive.
On the other hand, when 1 is raised to the power of 1, it is 1 itself.
With a multiplication by 1, the value becomes negative. The interpreta-
tion of M and E bits are, however, much more complex. We will use the
following example to help explain the interpretation of M and E bits.
Assume for the sake of simplicity that each floating-point number consists
of a 1-bit sign, a 3-bit exponent, and a 2-bit mantissa. We will use this hypo-
thetical 6-bit format to illustrate the challenges involved in encoding E and
M. As we discuss numeric values, we will sometime need to express a number
either as a decimal place value or as a binary place value. Numbers expressed as
a decimal place value will have the subscript D and those expressed as a binary
place value will have the subscript B. For example, 0.5D (5  101, as the place
to the right of the decimal point carries a weight of 101) is the same as 0.1B
(1  21, as the place to the right of the decimal point carries a weight of 21).
7.1.1 Normalized Representation of M
Formula (1) requires that 1.0B  M < 10.0B, which makes the mantissa
value for each floating-point number unique; for example, the only one
mantissa value allowed for 0.5D is M ¼1.0:
0:5D ¼ 1:0B  21
126
CHAPTER 7 Floating Point Considerations


Another potential candidate would be 0.1B  20, but the value of the
mantissa would be too small according to the rule. Similarly, 10.0B 
22 is not legal because the value of the mantissa is too large. In general,
with the restriction that 1.0B  M < 10.0B, every floating point number
has exactly one legal mantissa value. The numbers that satisfy this restric-
tion will be referred to as normalized numbers. Because all mantissa values
that satisfy the restriction are of the form 1.xx, we can omit the “1.” part
from the representation; therefore, the mantissa value of 0.5 in a 2-bit
mantissa representation is 00, which is derived by omitting “1.” from
1.00. This makes a 2-bit mantissa effectively a 3-bit mantissa. In general,
with the IEEE format, an n-bit mantissa is effectively an (n þ 1)-bit mantissa.
7.1.2 Excess Encoding of E
The number of bits used to represent E determines the range of numbers that
can be represented. Large positive E values result in very large floating-point
values; for example, if the E value is 64, the floating-point number being
represented is between 264 (>1018) and 265. You would be extremely happy
if this was the balance of your savings account! Large negative E values result
in very small floating-point values; for example, if the E value is 64,
the number being represented is between 264 (<1018) and 263. This is
a very tiny fractional number. The E field allows a floating-point number
representation to represent a larger range of numbers. We will come back to
this point when we look at the representable numbers of a format.
The IEEE standard adopts an encoding convention for E. If n bits are
used to represent the exponent E, then (2n1  1) is added to the two’s
complement representation for the exponent to form its excess representa-
tion. A two’s complement representation is a system where the negative
value of a number can be derived by first complementing every bit of the
value and adding 1 to the result. In our 3-bit exponent representation, there
are three bits in the exponent; therefore, the value 231  1 ¼ 011 will
be added to the two’s complement representation of the exponent value.
Figure 7.1 shows the two’s complement representation and the excess pre-
sentation of each decimal exponent value. In our example, the exponent for
0.5D is 1. The two’s complement representation of 1 can be derived by
first complementing 001, the representation of 1, into 110 and then adding
001 to get 111. The excess presentation adds another 011 to the two’s
complement representation, as shown in the figure, which results in 010.
The advantage of excess representation is that an unsigned compara-
tor can be used to compare signed numbers. As shown in Figure 7.2,
127
7.1 Floating-Point Format


the excess-3 code increases monotonically from 3 to 3 when viewed as
unsigned numbers. The code from 3 is 000 and that for 3 is 110. Thus,
if one uses an unsigned number comparator to compare excess-3 code for
any number from 3 to 3, the comparator gives the correct comparison
result in terms of which number is larger, smaller, etc. For example,
if one compares excess-3 codes 001 and 100 with an unsigned comparator,
001 is smaller than 100. This is the correct conclusion, as the values that
they represent (–2 and 1) have exactly the same relation. This is a desirable
property for hardware implementation, because unsigned comparators are
smaller and faster than signed comparators.
FIGURE 7.1
Excess-3 encoding, sorted by two’s complement ordering.
Two’s Complement
Decimal Value
Excess Representation
000
0
011
001
1
100
010
2
101
011
3
110
100
Reserved pattern
111
101
3
000
110
2
001
111
1
010
FIGURE 7.2
Excess-3 encoding, sorted by excess-3 ordering.
Two’s Complement
Decimal Value
Excess-3
100
(reserved pattern)
111
101
3
000
110
2
001
111
1
010
000
0
011
001
1
100
010
2
101
011
3
110
128
CHAPTER 7 Floating Point Considerations


Now we are ready to represent 0.5D with our 6-bit format:
0:5D ¼ 0 010 00; where S ¼ 0; E ¼ 010; and M ¼ ð1:Þ00
That is, the 6-bit representation for 0.5D is 001000.
In general, with normalized mantissa and excess-coded exponent,
the value of a number with an n-bit exponent is
ð1ÞS1:M  2ðEð2∧ðn1ÞÞþ1Þ
7.2 REPRESENTABLE NUMBERS
The representable numbers of a number format are the numbers that can be
exactly represented in the format; for example, the representable numbers
for a 3-bit unsigned integer format are shown in Figure 7.3. Neither 1 nor
9 can be represented in this format. We can draw a number line to identify
all of the representable numbers, as shown in Figure 7.4, where all represent-
able numbers of the 3-bit unsigned integer format are marked with stars.
The representable numbers of a floating-point format can be visualized
in a similar manner. In Figure 7.5, we show all the representable numbers
FIGURE 7.3
Representable numbers of a 3-bit unsigned format.
000
0
001
1
010
2
011
3
100
4
101
5
110
6
111
7
0
7
1
4
2
3
5
6
−1
9
8
FIGURE 7.4
Representable numbers of a 3-bit unsigned integer format.
129
7.2 Representable Numbers


No-Zero
Abrupt Underflow
Denorm
E
M
S ¼ 0
S ¼ 1
S ¼ 0
S ¼ 1
S ¼ 0
S ¼ 1
00
00
21
(21)
0
0
0
0
01
21 þ (1  23)
[21 þ (1  23)]
0
0
1  22
(1  22)
10
21 þ (2  23)
[21 þ (2  23)]
0
0
2  22
(2  22)
11
21 þ (3  23)
[21 þ (3  23)]
0
0
3  22
(3  22)
01
00
20
(20)
20
(20)
20
(20)
01
20 þ (1  22)
[20 þ (1  22)]
20 þ (1  22)
[20 þ (1  22)]
20 þ (1  22)
[20 þ (1  22)]
10
20 þ (2  22)
[20 þ (2  22)]
20 þ (2  22)
[20 þ (2  22)]
20 þ (2  22)
[20 þ (2  22)]
11
20 þ (3  22)
[20 þ (3  22)]
20 þ (3  22)
[20 þ (3  22)]
20 þ (3  22)
[20 þ (3  22)]
10
00
21
(21)
21
(21)
21
(21)
01
21 þ (1  21)
[21 þ [1  21)]
21 þ (1  21)
[21 þ (1  21)]
21 þ (1  21)
[21 þ (1  21)]
10
21 þ (2  21)
[21 þ (2  21)]
21 þ (2  21)
[21 þ (2  21)]
21 þ (2  21)
[21 þ (2  21)]
11
21 þ (3  21)
[21 þ (3  21)]
21 þ (3  21)
[21 þ (3  21)]
21 þ (3  21)
[21 þ (3  21)]
11
Reserved pattern
FIGURE 7.5
Representable numbers of no-zero, abrupt underflow, and denorm formats.
130
CHAPTER 7 Floating Point Considerations


of what we have so far and two variations. We have used a 5-bit format to
keep the size of the table manageable. The format consists of 1-bit S, 2-bit
E (excess-1 coded), and 2-bit M (with “1.” part omitted). The no-zero col-
umn gives the representable numbers of the format we discussed thus far.
The reader is encouraged to generate at least part of the no-zero column
based on the formula given in Section 7.1. Note that, with this format,
0 is not one of the representable numbers.
A quick look at how these representable numbers populate the number
line, as shown in Figure 7.6, provides further insights about these represent-
able numbers. In Figure 7.6, we show only the positive representable num-
bers. The negative numbers are symmetric to their positive counterparts on
the other side of 0.
We can make five observations. First, the exponent bits define the major
intervals of representable numbers. In Figure 7.6, there are three major
intervals on each side of 0 because there are two exponent bits. Basically,
the major intervals are between powers of twos. With two bits of exponents,
there are three powers of two (21 ¼ 0.5D, 20 ¼ 1.0D, 21 ¼ 2.0D), and each
starts an interval of representable numbers.
The second observation is that the mantissa bits define the number of
representable numbers in each interval. With two mantissa bits, we have
four representable numbers in each interval. In general, with N mantissa
bits, we have 2N representable numbers in each interval. If a value to be
represented falls within one of the intervals, it will be rounded to one of
these representable numbers. Obviously, the larger the number of represent-
able numbers in each interval, the more precisely we can represent a value
in the region; therefore, the number of mantissa bits determines the preci-
sion of the representation.
The third observation is that 0 is not representable in this format.
It is missing from the representable numbers in the no-zero column of
Figure 7.5. Because 0 is one of the most important numbers, not being able
to represent 0 in a number representation system is a serious deficiency.
We will address this deficiency later.
The fourth observation is that the representable numbers become closer
to each other toward the neighborhood of 0. Each interval is half the size of
0
1
2
3
4
FIGURE 7.6
Representable numbers of the no-zero representation.
131
7.2 Representable Numbers


the previous interval as we move toward zero. In Figure 7.6, the right-most
interval is of width 2, the next one is of width 1, and the next one is of
width 0.5. Because every interval has the same representable numbers
(four, in Figure 7.6), the representable numbers become closer to each other
as we move toward zero. This is a desirable trend because as the absolute
value of these numbers becomes smaller, it is more important to represent
them more accurately. For example, if you have $1 billion in your bank
account, you may not even notice a $1 rounding error in calculating your
balance; however, if the total balance is $10, then having a $1 rounding
error would be much more noticeable!
Having the representable numbers closer to each other makes it possible
to represent numbers more accurately; for example, in Figure 7.6 there are
four representable numbers. Unfortunately this trend does not hold for the
very vicinity of 0, which leads to the fifth observation: There is a gap in
representable numbers in the vicinity of 0. This is because the range of
the normalized mantissa precludes 0. This is another serious deficiency.
The representation introduces significantly larger (4) errors when repre-
senting numbers between 0 and 0.5 compared to the errors for the larger
numbers between 0.5 and 1.0. In general, with N bits in the mantissa, this
style of representation would introduce 2N times more error in the interval
closest to zero than the next interval. For numerical methods that rely on
accurate detection of convergence conditions based on very small data
values, such a deficiency can cause instability in execution time and accu-
racy of results. Furthermore, some algorithms generate small numbers and
eventually use them as denominators. The errors in representing these small
numbers can be greatly magnified in the division process and cause numer-
ical instability in these algorithms.
One method that can accommodate 0 into a normalized floating-point
number system is the abrupt underflow convention, which is illustrated in
the second column of Figure 7.5. Whenever E is 0, the number is inter-
preted as 0. In our 5-bit format, this method takes away 8 representable
numbers (4 positive and 4 negative) in the vicinity of 0 and makes them
all 0. Due to its simplicity, some minicomputers in the 1980s used abrupt
underflow. Although this method makes 0 a representable number, it cre-
ates an even larger gap between representable numbers in the vicinity of
0, as shown in Figure 7.7. It is obvious, when compared with Figure 7.6,
that the gap of representable numbers has been enlarged significantly from
0.5 to 1.0. As we explained before, this is very problematic for many
numerical algorithms whose correctness relies on accurate representation
of small numbers near 0.
132
CHAPTER 7 Floating Point Considerations


The actual method adopted by the IEEE standard is called denormaliza-
tion. The method relaxes the normalization requirement for numbers very
close to 0. As shown in Figure 7.9, whenever E ¼ 0, the mantissa is no
longer assumed to be of the form 1.xx. Rather, it is assumed to be 0.xx.
The value of the exponent is assumed to be the same as the previous
interval. For example, in Figure 7.5, the denormalized representation
00001 has an exponent value of 00 and a mantissa value of 01. The man-
tissa is assumed to be 0.01, and the exponent value is assumed to be the
same as that of the previous interval: 0 rather than 1. That is, the value
that 00001 represents is 0.01  20 ¼ 22. Figure 7.8 shows the repre-
sentable numbers for the denormalization format. The representation now
has uniformly spaced representable numbers in the close vicinity of 0.
Intuitively, the denormalized convention takes the four numbers in the last
interval of representable numbers of a no-zero representation and spreads
them out to cover the gap area. This eliminates the undesirable gap in
the previous two methods. Note that the distances between representable
numbers in the last two intervals are actually identical. In general, if the
n-bit exponent is 0, then the value is
0:M  22∧ðn1Þþ2
In summary, the precision of a floating-point representation is measured
by the maximal error that we can introduce to a floating-point number by
representing that number as one of the representable numbers. The smaller
the error is, the higher the precision. The precision of a floating-point
representation can be improved by adding more bits to the mantissa.
0.M * 2−2 ^(n−1) + 2
0
1
2
3
FIGURE 7.8
Representable numbers of a denormalization format.
0
1
2
3
4
FIGURE 7.7
Representable numbers of the abrupt underflow format.
133
7.2 Representable Numbers


Adding one bit to the representation in Figure 7.8 would improve the preci-
sion by reducing the maximal error by half; thus, a number system has
higher precision when it uses more bits for mantissa.
7.3 SPECIAL BIT PATTERNS AND PRECISION
The actual IEEE format has one more special bit pattern. When all exponent
bits are ones, the number represented is an infinity value if the mantissa is
zero. It is a Not a Number (NaN) if the mantissa is not zero. All special bit
patterns of the IEEE floating-point format are shown in Figure 7.9.
All other numbers are normalized floating-point numbers. Single-
precision numbers have 1-bit S, 8-bit E, and 23-bit M. Double-precision
numbers have 1-bit S, 11-bit E, and 52-bit M. Because a double-precision
number has 29 more bits for the mantissa, the largest error for represent-
ing a number is reduced to 1/229 of that of the single precision format!
With the additional three bits of exponent, the double-precision format
also extends the number of intervals of representable numbers. This
extends the range of representable numbers to very large as well as very
small values.
All representable numbers fall between 1 (negative infinity) and þ1
(positive infinity). An 1 can be created by overflow (e.g., divided by zero).
Any representable number divided by þ1 or 1 results in 0.
A NaN is generated by operations whose input values do not make
sense—for example, 0/0, 0  1, 1/1, 1 – 1. They are also used for data
that have not been properly initialized in a program. There are two types of
NaNs in the IEEE standard: signaling and quiet. Signaling NaNs (SNaNs)
FIGURE 7.9
Special bit patterns in the IEEE standard format.
Exponent
Mantissa
Meaning
11 . . . 1
6¼ 0
NaN
11 . . . 1
¼ 0
(1)S  1
00 . . . 0
6¼ 0
Denormalized
00 . . . 0
¼ 0
0
134
CHAPTER 7 Floating Point Considerations


are represented with the most significant mantissa bit cleared, whereas quiet
NaNs are represented with the most significant mantissa bit set.
A signaling NaN causes an exception when used as input to arithmetic
operations; for example, the operation (1.0 þ SNaN ) raises an exception.
Signaling NaNs are used in situations where the programmer would like
to make sure that the program execution is interrupted whenever any
NaN values are used in floating-point computations. These situations usu-
ally mean that there is something wrong with the execution of the program.
In mission-critical applications, the execution cannot continue until the
validity of the execution can be verified with a separate means. For exam-
ple, software engineers often mark all of the uninitialized data as signaling
NaN. This practice ensures the detection of using uninitialized data during
program execution. The current generation of GPU hardware does not
support signaling NaN. This is due to the difficulty of supporting accurate
signaling during massively parallel execution.
Quiet NaN generates a quiet NaN when used as input to arithmetic
operations; for example, the operation (1.0 þ quiet NaN) generates a quiet
NaN. Quiet NaNs are typically used in applications where the user can
review the output and decide if the application should be rerun with a dif-
ferent input for more valid results. When the results are printed, quiet NaNs
are printed as “NaN” so the user can easily spot them in the output file.
This is how one can detect data corruption in CUDA applications.
7.4 ARITHMETIC ACCURACY AND ROUNDING
Now that we have a good understanding of the IEEE floating-point format,
we are ready to discuss the concept of arithmetic accuracy. Whereas the
precision is determined by the number of mantissa bits used in a floating-
point number format, the accuracy is determined by the operations per-
formed on a floating number. The accuracy of a floating-point arithmetic
operation is measured by the maximal error introduced by the operation.
The smaller the error is, the higher the accuracy. The most common source
of error in floating-point arithmetic is when the operation generates a result
that cannot be exactly represented and thus requires rounding. Rounding
occurs if the mantissa of the result value needs too many bits to be repre-
sented exactly. The cause of rounding is typically preshifting in floating-
point arithmetic. When two input operands to a floating-point addition
or subtraction have different exponents, the mantissa of the one with the
135
7.4 Arithmetic Accuracy and Rounding


smaller exponent is typically right-shifted until the exponents are equal.
As a result, the final result can have more bits than the format can
accommodate.
This can be illustrated with a simple example based on the 5-bit repre-
sentation in Figure 7.5. Assume that we need to add 1.00  22 (0, 00, 01) to
1.00  21 (0, 10, 00); that is, we need to perform (1.00  21) þ (1.00  22).
Due to the difference in exponent values, the mantissa value of the second
number must be right shifted before being added to the first mantissa value;
that is, the addition becomes (1.00  21) þ (0.001  21). The ideal result
would be 1.001  21; however, we can see that this ideal result is not a
representable number in a 5-bit representation. It would have required 3 bits
of mantissa; thus, the best one can do is to generate the closest represent-
able number, which is 1.01  21. By doing so, we introduce an error
(0.001  21), which is half the place value of the least significant place.
We refer to this as 0.5 unit in the last place (ULP). If the hardware is
designed to perform arithmetic and rounding operations perfectly, the
greatest error that one should introduce should be no more than 0.5 ULP.
This is the accuracy achieved by the addition and subtraction operations
in the NVIDIA G80 and GT200.
In practice, some of the more complex arithmetic hardware units, such
as division and transcendental functions, are typically implemented with
iterative approximation algorithms. If the hardware does not perform a
sufficient number of iterations, the result may have an error larger than
0.5 ULP. The inversion operation in the G80 and GT200 can introduce
an error that is twice the place value of the least place of the mantissa,
or 2 ULP. The arithmetic operations on newer generation GPUs are much
more accurate.
7.5 ALGORITHM CONSIDERATIONS
Numerical algorithms often must sum up a large number of values.
For example, the dot product in matrix multiplication needs to sum up pair-
wise products of input matrix elements. Ideally, the order of summing these
values should not affect the final total, as addition is an associative opera-
tion; however, with finite precision, the order of summing these values can
affect the accuracy of the final result, such as if we need to perform a sum
reduction on 4 numbers in our 5-bit representation: (1.00  20) þ (1.00  20)
þ (1.00  22) þ (1.00  22). If we add up the numbers in strict sequential
order, we have the following sequence of operations:
136
CHAPTER 7 Floating Point Considerations


ð1:00  20Þ þ ð1:00  20Þ þ ð1:00  22Þ þ ð1:00  22Þ
¼ ð1:00  21Þ þ ð1:00  22Þ þ ð1:00  22Þ
¼ ð1:00  21Þ þ ð1:00  22Þ
¼ 1:00  21
Note that in the second step and third step the smaller operands simply dis-
appear because they are too small compared to the larger operands.
Now, let’s consider a parallel algorithm where the first two values are
added and the second two operands are added in parallel. The algorithm
than add up the pairwise sum:
½ð1:00  20Þ þ ð1:00  20Þ þ ½ð1:00  22Þ þ ð1:00  22Þ
¼ ð1:00  21Þ þ ð1:00  21Þ
¼ 1:01  21
Note that the results are different from the sequential result! This is
because the sum of the third and fourth values is large enough that it can
now affect the addition result. This discrepancy between sequential algo-
rithms and parallel algorithms often surprises application developers who
are not familiar with floating-point precision and accuracy considerations.
Although we showed a scenario where a parallel algorithm produced a more
accurate result than a sequential algorithm, the reader should be able to come
up with a slightly different scenario where the parallel algorithm produces a
less accurate result than a sequential algorithm. Experienced application
developers either make sure that the variation in the final result can be toler-
ated or ensure that the data are sorted or grouped in such a way that the
parallel algorithm results in the most accurate results.
A common technique to maximize floating-point arithmetic accuracy
is to presort data before a reduction computation. In our sum reduction
example, if we presort the data according to ascending numerical order,
we will have the following:
ð1:00  22Þ þ ð1:00  22Þ þ ð1:00  20Þ þ ð1:00  20Þ
When we divide up the numbers into groups in a parallel algorithm
(say, the first pair in one group and the second pair in another group), it
is guaranteed that numbers with numerical values close to each other are
in the same group. Therefore, when we perform addition in these groups,
we will likely have accurate results. Furthermore, the parallel algorithms
will ultimately perform sequential operations within each group. Having
the numbers sorted in ascending order allows a sequential addition to
137
7.5 Algorithm Considerations


achieve greater accuracy. This is an important reason why sorting is fre-
quently used in massively parallel numerical algorithms.
7.6 SUMMARY
This chapter has introduced the concepts of floating-point format and repre-
sentable numbers that are foundational to the understanding of precision.
Based on these concepts, we also explain the denormalized numbers and
why they are important in many numerical applications. In early CUDA
devices such as the G80, denormalized numbers were not supported; how-
ever, later hardware generations such as the GT200 support denormalized
numbers. We have also explained the concept of the arithmetic accuracy
of floating-point operations. It is important for CUDA programmers to
understand the potentially lower accuracy of fast arithmetic operations
implemented in the special function units. More importantly, the readers
should now have a good understanding of why parallel algorithms often
can affect the accuracy of calculation results and how one can potentially
use sorting to improve the accuracy of their computation.
7.7 EXERCISES
7.1
Draw the equivalent of Figure 7.5 for a 6-bit format (1-bit sign,
3-bit mantissa, 2-bit exponent). Use your result to explain what
each additional mantissa bit does to the set of representable numbers
on the number line.
7.2
Draw the equivalent of Figure 7.5 for another 6-bit format (1-bit sign,
2-bit mantissa, 3-bit exponent). Use your result to explain what
each additional exponent bit does to the set of representable numbers
on the number line.
7.3
Assume that in a new processor design, due to technical difficulty,
the floating-point arithmetic unit that performs addition can only
do “round to zero” (rounding by truncating the value toward 0).
The hardware maintains a sufficient number of bits so the only error
introduced is due to rounding. What is the maximal ULP error
value for add operations on this machine?
7.4
A graduate student wrote a CUDA kernel to reduce a large floating-
point array to the sum of all its elements. The array will always be
138
CHAPTER 7 Floating Point Considerations


sorted with the smallest values to the largest values. To avoid branch
divergence, he decided to implement the algorithm of Figure 6.4.
Explain why this can reduce the accuracy of his results.
7.5
Assume that in a arithmetic unit design, the hardware implements
an iterative approximation algorithm that generates two additional
accurate mantissa bits of the result for the sin() function in each clock
cycle. The architect decided to allow the arithmetic function to iterate
nine clock cycles. Assume that the hardware fill in all remaining
mantissa bits are 0. What would be the maximal ULP error of the
hardware implementation of the sin() function in this design for the
IEEE single-precision numbers? Assume that the omitted “1.”
mantissa bit must also be generated by the arithmetic unit.
Reference
IEEE Microprocessor Standards Committee. (2008). Draft standard for floating-
point arithmetic P754. Piscataway, NJ: Institute of Electrical and Electronics
Engineers.
139
Reference


This page intentionally left blank
