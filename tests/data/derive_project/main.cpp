#include <cstdio>

#include "scaling_cubic_jvp.h"

int main() {
    double derivative = 0.0;
    scaling_cubic_jvp(1.0, 2.0, derivative);
    std::printf("%.17g\n", derivative);
}
