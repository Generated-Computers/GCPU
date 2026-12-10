/* Tests for libgeom; run with `make test`. */
#include <math.h>
#include <stdio.h>

#include "geom/poly.h"
#include "geom/util.h"

static int failures;

static void near(const char *what, double got, double want)
{
    if (fabs(got - want) > 1e-9) {
        printf("FAIL: %s = %.6f, want %.6f\n", what, got, want);
        failures++;
    }
}

static poly make(const double *xy, int n)
{
    poly p;
    int i;

    poly_init(&p);
    for (i = 0; i < n; i++) {
        vec2 v = { xy[2 * i], xy[2 * i + 1] };
        poly_push(&p, v);
    }
    return p;
}

int main(void)
{
    const double square[] = { 0, 0, 2, 0, 2, 2, 0, 2 };
    const double tri[] = { 0, 0, 4, 0, 0, 3 };
    poly p;
    vec2 c;
    double a, b;

    p = make(square, 4);
    near("square perimeter", poly_perimeter(&p), 8);
    near("square area", poly_area(&p), 4);
    c = poly_centroid(&p);
    near("square centroid x", c.x, 1);
    near("square centroid y", c.y, 1);
    poly_free(&p);

    p = make(tri, 3);
    near("triangle perimeter", poly_perimeter(&p), 12);
    near("triangle area", poly_area(&p), 6);
    poly_free(&p);

    if (parse_pair(" 1.5, -2 ", &a, &b) != 0 || a != 1.5 || b != -2) {
        printf("FAIL: parse_pair(\" 1.5, -2 \")\n");
        failures++;
    }
    if (parse_pair("1,2,3", &a, &b) == 0) {
        printf("FAIL: parse_pair accepted three numbers\n");
        failures++;
    }

    if (failures) {
        printf("%d check(s) failed\n", failures);
        return 1;
    }
    printf("test_geom: all tests passed\n");
    return 0;
}
