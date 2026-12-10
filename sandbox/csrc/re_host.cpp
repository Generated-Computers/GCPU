#include <stdlib.h>
#include "sbx_re.h"
static SbxRe R; static int32_t scr[8 * SBX_RE_MAXI + 64];
extern "C" int re_compile(const uint8_t *p, int n, int ext, int icase) { return sbx_re_compile(&R, p, n, ext & 1, icase, false, (ext & 2) != 0) ? 1 : 0; }
extern "C" int re_search(const uint8_t *s, int n, int *ms, int *me) { return sbx_re_search(&R, s, n, 0, ms, me, scr) ? 1 : 0; }
