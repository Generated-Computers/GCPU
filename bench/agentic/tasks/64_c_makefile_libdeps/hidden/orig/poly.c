#include <stdlib.h>

#include "geom/poly.h"

void poly_init(poly *p)
{
    p->n = 0;
    p->cap = 0;
    p->pts = NULL;
}

int poly_push(poly *p, vec2 v)
{
    if (p->n == p->cap) {
        size_t ncap = p->cap ? p->cap * 2 : 8;
        vec2 *np = realloc(p->pts, ncap * sizeof *np);

        if (np == NULL)
            return -1;
        p->pts = np;
        p->cap = ncap;
    }
    p->pts[p->n++] = v;
    return 0;
}

void poly_free(poly *p)
{
    free(p->pts);
    poly_init(p);
}

double poly_perimeter(const poly *p)
{
    double total = 0;
    size_t i;

    if (p->n < 2)
        return 0;
    for (i = 0; i < p->n; i++)
        total += vec_len(vec_sub(p->pts[(i + 1) % p->n], p->pts[i]));
    return total;
}
