/* The symbols the vendored Fortran needs beyond libm, so the library links without
 * libgfortran. All are hidden: they resolve inside this static library and are never exported
 * from the Python extension, where another copy of libgfortran may be loaded.
 */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIDDEN __attribute__((visibility("hidden")))

/* gfortran's `a // b` into a fixed-length destination, blank padded. dormql, dormqr and dormtr
 * build ILAENV's option string with it. The signature is libgfortran's from GCC 8 on, where
 * character lengths are size_t.
 */
HIDDEN void _gfortran_concat_string(size_t destlen, char *dest, size_t len1, const char *s1,
                                    size_t len2, const char *s2) {
    if (len1 >= destlen) {
        memcpy(dest, s1, destlen);
        return;
    }
    memcpy(dest, s1, len1);
    dest += len1;
    destlen -= len1;
    if (len2 >= destlen) {
        memcpy(dest, s2, destlen);
        return;
    }
    memcpy(dest, s2, len2);
    memset(dest + len2, ' ', destlen - len2);
}

/* gfortran's comparison of two character values, the shorter one blank padded. ILAENV compares
 * routine names with it when the compiler does not inline the comparison, as at -O0.
 */
HIDDEN int _gfortran_compare_string(size_t len1, const char *s1, size_t len2, const char *s2) {
    size_t common = len1 < len2 ? len1 : len2;
    int order = memcmp(s1, s2, common);
    if (order != 0) {
        return order;
    }
    const unsigned char *rest = (const unsigned char *)(len1 < len2 ? s2 : s1) + common;
    size_t left = (len1 < len2 ? len2 : len1) - common;
    int longer = len1 < len2 ? -1 : 1;
    for (; left > 0; left--, rest++) {
        if (*rest != ' ') {
            return *rest > ' ' ? longer : -longer;
        }
    }
    return 0;
}

/* LAPACK's handler for an illegal argument, in place of SRC/xerbla.f, which needs Fortran I/O.
 * The Rust wrapper checks its arguments before the call, so reaching this is a bug in it.
 */
HIDDEN void xerbla_(const char *srname, const int *info, size_t srname_len) {
    fprintf(stderr, "susie-lapack: %.*s rejected argument %d\n", (int)srname_len, srname, *info);
    abort();
}
