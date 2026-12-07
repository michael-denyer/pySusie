/* PR8 eigen gate probe. Calls dsyevr exactly as La_rs in R 4.5.2 src/modules/lapack/Lapack.c
 * does, reverses the order as base::eigen does, and compares the bits with the dump of R's
 * eigen(symmetric = TRUE). Which dsyevr it calls is decided at link time.
 *
 *   probe <dir> <tag>   reads <dir>/manifest.tsv and <dir>/m/<id>.{A,R.values,R.vectors}.f64,
 *                       writes <dir>/result_<tag>.tsv and prints one summary line.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void dsyevr_(const char *jobz, const char *range, const char *uplo, const int *n, double *a,
                    const int *lda, const double *vl, const double *vu, const int *il, const int *iu,
                    const double *abstol, int *m, double *w, double *z, const int *ldz, int *isuppz,
                    double *work, const int *lwork, int *iwork, const int *liwork, int *info,
                    size_t jobz_len, size_t range_len, size_t uplo_len);

static double *read_f64(const char *path, size_t count) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    double *x = malloc((count ? count : 1) * sizeof(double));
    if (fread(x, sizeof(double), count, f) != count) { fprintf(stderr, "short read: %s\n", path); exit(2); }
    fclose(f);
    return x;
}

/* Counts elements whose bit patterns differ; *worst gets the largest absolute difference. */
static size_t bit_mismatches(const double *x, const double *y, size_t count, double *worst) {
    size_t bad = 0;
    for (size_t i = 0; i < count; i++) {
        if (memcmp(&x[i], &y[i], sizeof(double)) != 0) {
            double d = fabs(x[i] - y[i]);
            bad++;
            if (!(d <= *worst)) *worst = d;
        }
    }
    return bad;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: probe <dir> <tag>\n"); return 2; }
    const char *dir = argv[1], *tag = argv[2];
    char path[4096], line[8192];
    snprintf(path, sizeof path, "%s/manifest.tsv", dir);
    FILE *man = fopen(path, "r");
    if (!man) { perror(path); return 2; }
    snprintf(path, sizeof path, "%s/result_%s.tsv", dir, tag);
    FILE *res = fopen(path, "w");
    if (!res) { perror(path); return 2; }
    fprintf(res, "id\tn\tinfo\tvalues_mismatched\tvectors_mismatched\tmax_abs_diff\n");
    if (!fgets(line, sizeof line, man)) return 2; /* header */
    int total = 0, matched = 0, max_n = 0;
    while (fgets(line, sizeof line, man)) {
        char id[1024];
        int n;
        if (sscanf(line, "%1023[^\t]\t%d", id, &n) != 2) { fprintf(stderr, "bad manifest line: %s", line); return 2; }
        size_t nn = (size_t)n * n;
        snprintf(path, sizeof path, "%s/m/%s.A.f64", dir, id);
        double *a = read_f64(path, nn);
        snprintf(path, sizeof path, "%s/m/%s.R.values.f64", dir, id);
        double *rvals = read_f64(path, n);
        snprintf(path, sizeof path, "%s/m/%s.R.vectors.f64", dir, id);
        double *rvecs = read_f64(path, nn);

        /* La_rs: jobv "V", range "A", uplo "L", vl = vu = abstol = 0, il and iu unset. */
        double vl = 0.0, vu = 0.0, abstol = 0.0, tmp;
        int il = 0, iu = 0, m, info = 0, lwork = -1, liwork = -1, itmp;
        double *w = malloc(n * sizeof(double)), *z = malloc(nn * sizeof(double));
        int *isuppz = malloc(2 * (size_t)n * sizeof(int));
        dsyevr_("V", "A", "L", &n, a, &n, &vl, &vu, &il, &iu, &abstol, &m, w, z, &n, isuppz,
                &tmp, &lwork, &itmp, &liwork, &info, 1, 1, 1);
        if (info != 0) { fprintf(stderr, "%s: workspace query info %d\n", id, info); return 1; }
        lwork = (int)tmp;
        liwork = itmp;
        double *work = malloc((size_t)lwork * sizeof(double));
        int *iwork = malloc((size_t)liwork * sizeof(int));
        dsyevr_("V", "A", "L", &n, a, &n, &vl, &vu, &il, &iu, &abstol, &m, w, z, &n, isuppz,
                work, &lwork, iwork, &liwork, &info, 1, 1, 1);

        /* base::eigen: ord <- rev(seq_along(values)), applied to values and to vector columns. */
        double *vals = malloc(n * sizeof(double)), *vecs = malloc(nn * sizeof(double));
        for (int k = 0; k < n; k++) {
            vals[k] = w[n - 1 - k];
            memcpy(&vecs[(size_t)k * n], &z[(size_t)(n - 1 - k) * n], n * sizeof(double));
        }
        double worst = 0.0;
        size_t bv = bit_mismatches(vals, rvals, n, &worst), bz = bit_mismatches(vecs, rvecs, nn, &worst);
        fprintf(res, "%s\t%d\t%d\t%zu\t%zu\t%.3e\n", id, n, info, bv, bz, worst);
        total++;
        matched += (info == 0 && bv == 0 && bz == 0);
        if (n > max_n) max_n = n;
        free(a); free(rvals); free(rvecs); free(w); free(z); free(isuppz); free(work); free(iwork);
        free(vals); free(vecs);
    }
    fclose(res);
    fclose(man);
    printf("%s: %d of %d matrices bit-identical to R's eigen() (largest n %d)\n", tag, matched, total, max_n);
    return matched == total ? 0 : 1;
}
