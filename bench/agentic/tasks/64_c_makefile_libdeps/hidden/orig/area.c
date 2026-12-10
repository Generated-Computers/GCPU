#include <math.h>

#include "geom/poly.h"

/* shoelace formula */
static double signed_area(const poly *p)
{
    double s = 0;
    size_t i;

    for (i = 0; i < p->n; i++)
        s += vec_cross(p->pts[i], p->pts[(i + 1) % p->n]);
    return s / 2;
}

double poly_area(const poly *p)
{
    if (p->n < 3)
        return 0;
    return fabs(signed_area(p));
}

vec2 poly_centroid(const poly *p)
{
    vec2 c = { 0, 0 };
    double a;
    size_t i;

    if (p->n == 0)
        return c;
    a = p->n < 3 ? 0 : signed_area(p);
    if (a == 0) {
        for (i = 0; i < p->n; i++)
            c = vec_add(c, p->pts[i]);
        return vec_scale(c, 1.0 / (double)p->n);
    }
    for (i = 0; i < p->n; i++) {
        vec2 u = p->pts[i], v = p->pts[(i + 1) % p->n];
        double k = vec_cross(u, v);

        c = vec_add(c, vec_scale(vec_add(u, v), k));
    }
    return vec_scale(c, 1.0 / (6 * a));
}
