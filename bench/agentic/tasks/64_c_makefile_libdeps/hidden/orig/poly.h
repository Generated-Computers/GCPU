#ifndef GEOM_POLY_H
#define GEOM_POLY_H

#include <stddef.h>

#include "geom/vec.h"

/* A simple polygon: vertices in order, the last one connects back to the first. */
typedef struct {
    size_t n, cap;
    vec2 *pts;
} poly;

void poly_init(poly *p);
int poly_push(poly *p, vec2 v);          /* 0 on success, -1 if out of memory */
void poly_free(poly *p);

double poly_perimeter(const poly *p);    /* src/lib/poly.c */
double poly_area(const poly *p);         /* src/lib/area.c, always >= 0 */
vec2 poly_centroid(const poly *p);       /* src/lib/area.c */

#endif
