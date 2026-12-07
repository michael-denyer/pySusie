/* PR9 svd gate probe. Calls dgesdd exactly as La_svd in R 4.5.2 src/modules/lapack/Lapack.c
 * does for jobu = "S", the job base::La.svd picks whenever nu and nv are at most min(n, p), and
 * compares the bits with the dump of R's La.svd(x). Which dgesdd it calls is decided at link
 * time.
 *
 *   probe <dir> <tag>   reads <dir>/manifest.tsv and <dir>/m/<id>.{A,R.d,R.u,R.vt}.f64,
 *                       writes <dir>/result_<tag>.tsv and prints one summary line.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void dgesdd_(const char *jobz, const int *m, const int *n, double *a, const int *lda,
                    double *s, double *u, const int *ldu, double *vt, const int *ldvt,
                    double *work, const int *lwork, int *iwork, int *info, size_t jobz_len);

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
    fprintf(res, "id\tn\tp\tr_info\tinfo\td_mismatched\tu_mismatched\tvt_mismatched\tmax_abs_diff\n");
    if (!fgets(line, sizeof line, man)) return 2; /* header */
    int total = 0, matched = 0, errors = 0, max_n = 0, max_p = 0;
    while (fgets(line, sizeof line, man)) {
        char id[1024];
        int n, p, r_info;
        if (sscanf(line, "%1023[^\t]\t%d\t%d\t%d", id, &n, &p, &r_info) != 4) { fprintf(stderr, "bad manifest line: %s", line); return 2; }
        int np = n < p ? n : p;
        size_t na = (size_t)n * p, nu = (size_t)n * np, nvt = (size_t)np * p;
        snprintf(path, sizeof path, "%s/m/%s.A.f64", dir, id);
        double *a = read_f64(path, na);
        /* Where R stopped with an error code there is no result, and the code must agree. */
        double *rd = NULL, *ru = NULL, *rvt = NULL;
        if (r_info == 0) {
            snprintf(path, sizeof path, "%s/m/%s.R.d.f64", dir, id);
            rd = read_f64(path, np);
            snprintf(path, sizeof path, "%s/m/%s.R.u.f64", dir, id);
            ru = read_f64(path, nu);
            snprintf(path, sizeof path, "%s/m/%s.R.vt.f64", dir, id);
            rvt = read_f64(path, nvt);
        }

        /* La_svd: a copy of x, u of n by min(n, p), vt of min(n, p) by p, iwork of 8 min(n, p),
         * a workspace query, then the call with the size the query returned. */
        double *s = malloc((size_t)np * sizeof(double)), *u = calloc(nu, sizeof(double)), *vt = calloc(nvt, sizeof(double));
        int *iwork = malloc(8 * (size_t)np * sizeof(int));
        int info = 0, lwork = -1, ldu = n, ldvt = np;
        double tmp;
        dgesdd_("S", &n, &p, a, &n, s, u, &ldu, vt, &ldvt, &tmp, &lwork, iwork, &info, 1);
        if (info != 0) { fprintf(stderr, "%s: workspace query info %d\n", id, info); return 1; }
        lwork = (int)tmp;
        double *work = malloc((size_t)lwork * sizeof(double));
        dgesdd_("S", &n, &p, a, &n, s, u, &ldu, vt, &ldvt, work, &lwork, iwork, &info, 1);

        double worst = 0.0;
        size_t bd = 0, bu = 0, bvt = 0;
        if (r_info == 0 && info == 0) {
            bd = bit_mismatches(s, rd, np, &worst);
            bu = bit_mismatches(u, ru, nu, &worst);
            bvt = bit_mismatches(vt, rvt, nvt, &worst);
        }
        fprintf(res, "%s\t%d\t%d\t%d\t%d\t%zu\t%zu\t%zu\t%.3e\n", id, n, p, r_info, info, bd, bu, bvt, worst);
        total++;
        matched += (info == r_info && bd == 0 && bu == 0 && bvt == 0);
        errors += (r_info != 0);
        if (n > max_n) max_n = n;
        if (p > max_p) max_p = p;
        free(a); free(rd); free(ru); free(rvt); free(s); free(u); free(vt); free(iwork); free(work);
    }
    fclose(res);
    fclose(man);
    printf("%s: %d of %d matrices bit-identical to R's La.svd() (largest n %d, largest p %d; R stops with an error code on %d, which count when the code is the same)\n",
           tag, matched, total, max_n, max_p, errors);
    return matched == total && total > 0 ? 0 : 1;
}
