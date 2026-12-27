// Prints Poisson draws of the C++ library in use. The standard fixes the law of std::poisson_distribution but not the numbers, so GNU's and Apple's libraries turn the same seed into different molecules. run.sh setup compares with GNU's.
#include <random>
#include <cstdio>
int main(){ std::mt19937 a(12345); std::poisson_distribution<int> s(3.3), b(512.7); for(int i=0;i<12;++i) std::printf("%d ",s(a)); for(int i=0;i<12;++i) std::printf("%d ",b(a)); std::printf("\n"); }
