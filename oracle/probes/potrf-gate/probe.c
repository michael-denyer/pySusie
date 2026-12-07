/* PR9j kernel gate probe. Calls dpotrf as La_chol in R 4.5.2 src/modules/lapack/Lapack.c does for
 * chol(x), dpotri as La_chol2inv does for chol2inv(x), and dtrsm as do_backsolve in
 * src/main/array.c does for backsolve(r, x, k, upper.tri, transpose), and compares the bits with
 * the dumps of gen.R. Which LAPACK and BLAS it calls is decided at link time.
 *
 *   probe <dir> <tag>   reads <dir>/{chol,chol2inv,backsolve}.tsv and <dir>/m, writes
 *                       <dir>/result_<kernel>_<tag>.tsv, and prints one summary line per kernel.
 */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info, size_t uplo_len);
extern void dpotrf2_(const char *uplo, const int *n, double *a, const int *lda, int *info, size_t uplo_len);
extern void dpotri_(const char *uplo, const int *n, double *a, const int *lda, int *info, size_t uplo_len);
extern void dtrsm_(const char *side, const char *uplo, const char *transa, const char *diag, const int *m,
                   const int *n, const double *alpha, const double *a, const int *lda, double *b,
                   const int *ldb, size_t side_len, size_t uplo_len, size_t transa_len, size_t diag_len);

static void *read_file(const char *path, size_t size, size_t count) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    void *x = malloc((count ? count : 1) * size);
    if (fread(x, size, count, f) != count) { fprintf(stderr, "short read: %s\n", path); exit(2); }
    fclose(f);
    return x;
}

static int split(char *line, char **fields, int max) {
    int n = 0;
    line[strcspn(line, "\r\n")] = '\0';
    fields[n++] = line;
    for (char *c = line; *c && n < max; c++) {
        if (*c == '\t') { *c = '\0'; fields[n++] = c + 1; }
    }
    return n;
}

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

static FILE *open_or_die(const char *path, const char *mode) {
    FILE *f = fopen(path, mode);
    if (!f) { perror(path); exit(2); }
    return f;
}

/* chol.tsv and chol2inv.tsv: id, n, status, message, source, md5. */
static int run_square(const char *dir, const char *tag, const char *kernel, int *n_total, int *n_matched) {
    char path[4096], line[8192], *f[8];
    int inverse = strcmp(kernel, "chol2inv") == 0;
    snprintf(path, sizeof path, "%s/%s.tsv", dir, kernel);
    FILE *man = open_or_die(path, "r");
    snprintf(path, sizeof path, "%s/result_%s_%s.tsv", dir, kernel, tag);
    FILE *res = open_or_die(path, "w");
    fprintf(res, "id\tn\tr_status\tinfo\tmismatched\tmax_abs_diff\n");
    if (!fgets(line, sizeof line, man)) return 2;
    int total = 0, matched = 0, stops = 0, big = 0, small = 0, ctl_small = 0, ctl_big = 0;
    while (fgets(line, sizeof line, man)) {
        if (split(line, f, 8) != 6) { fprintf(stderr, "bad %s.tsv line\n", kernel); return 2; }
        const char *id = f[0];
        int n = atoi(f[1]), r_status = atoi(f[2]);
        size_t nn = (size_t)n * n;
        snprintf(path, sizeof path, "%s/m/%s/%s.A.f64", dir, kernel, id);
        double *a = read_file(path, sizeof(double), nn);
        double *want = NULL;
        if (r_status == 0) {
            snprintf(path, sizeof path, "%s/m/%s/%s.R.f64", dir, kernel, id);
            want = read_file(path, sizeof(double), nn);
        }
        double *ans = calloc(nn, sizeof(double));
        int info = 0;
        if (!inverse) {
            /* La_chol: a copy with the lower triangle zeroed, then dpotrf. */
            memcpy(ans, a, nn * sizeof(double));
            for (int j = 0; j < n; j++)
                for (int i = j + 1; i < n; i++) ans[i + (size_t)n * j] = 0.0;
            dpotrf_("U", &n, ans, &n, &info, 1);
        } else {
            /* La_chol2inv: the upper triangle copied, dpotri, then the lower filled from it. */
            for (int j = 0; j < n; j++)
                for (int i = 0; i <= j; i++) ans[i + (size_t)n * j] = a[i + (size_t)n * j];
            dpotri_("U", &n, ans, &n, &info, 1);
            if (info == 0)
                for (int j = 0; j < n; j++)
                    for (int i = j + 1; i < n; i++) ans[i + (size_t)n * j] = ans[j + (size_t)n * i];
        }
        double worst = 0.0;
        size_t bad = (info == 0 && want) ? bit_mismatches(ans, want, nn, &worst) : 0;
        int ok = (info > 0) == (r_status != 0) && info >= 0 && bad == 0;
        if (!inverse && want) {
            /* Control: the unblocked dpotrf2 at every order, which is DPOTRF's route only up to
             * order 64. It must match there and differ somewhere above. */
            double *ctl = calloc(nn, sizeof(double));
            memcpy(ctl, a, nn * sizeof(double));
            for (int j = 0; j < n; j++)
                for (int i = j + 1; i < n; i++) ctl[i + (size_t)n * j] = 0.0;
            int cinfo = 0;
            dpotrf2_("U", &n, ctl, &n, &cinfo, 1);
            double cw = 0.0;
            int same = cinfo == 0 && bit_mismatches(ctl, want, nn, &cw) == 0;
            if (n > 64) { big++; ctl_big += same; } else { small++; ctl_small += same; }
            free(ctl);
        }
        fprintf(res, "%s\t%d\t%d\t%d\t%zu\t%.3e\n", id, n, r_status, info, bad, worst);
        total++;
        matched += ok;
        stops += r_status != 0;
        free(a); free(want); free(ans);
    }
    fclose(res);
    fclose(man);
    printf("%s: %s %d of %d matrices bit-identical to R's %s(), with the stop (R stops on %d)\n",
           tag, kernel, matched, total, kernel, stops);
    if (!inverse)
        printf("%s: control, unblocked dpotrf2 at every order: %d of %d factors up to order 64 and %d of %d above bit-identical\n",
               tag, ctl_small, small, ctl_big, big);
    *n_total += total;
    *n_matched += matched;
    return matched == total && total > 0 ? 0 : 1;
}

/* backsolve.tsv: id, nrr, k, nrx, ncx, upper, trans, status, message, source, md5. */
static int run_backsolve(const char *dir, const char *tag, int *n_total, int *n_matched) {
    char path[4096], line[8192], *f[12];
    snprintf(path, sizeof path, "%s/backsolve.tsv", dir);
    FILE *man = open_or_die(path, "r");
    snprintf(path, sizeof path, "%s/result_backsolve_%s.tsv", dir, tag);
    FILE *res = open_or_die(path, "w");
    fprintf(res, "id\tk\tncx\tr_status\tstatus\tmismatched\tmax_abs_diff\n");
    if (!fgets(line, sizeof line, man)) return 2;
    int total = 0, matched = 0, stops = 0;
    while (fgets(line, sizeof line, man)) {
        if (split(line, f, 12) != 11) { fprintf(stderr, "bad backsolve.tsv line\n"); return 2; }
        const char *id = f[0];
        int nrr = atoi(f[1]), k = atoi(f[2]), nrx = atoi(f[3]), ncx = atoi(f[4]);
        int upper = atoi(f[5]), trans = atoi(f[6]), r_status = atoi(f[7]);
        snprintf(path, sizeof path, "%s/m/backsolve/%s.r.f64", dir, id);
        double *r = read_file(path, sizeof(double), (size_t)nrr * k);
        snprintf(path, sizeof path, "%s/m/backsolve/%s.x.f64", dir, id);
        double *x = read_file(path, sizeof(double), (size_t)nrx * ncx);
        double *want = NULL;
        if (r_status == 0) {
            snprintf(path, sizeof path, "%s/m/backsolve/%s.R.f64", dir, id);
            want = read_file(path, sizeof(double), (size_t)k * ncx);
        }
        /* do_backsolve: a zero in the first k diagonal entries stops; otherwise dtrsm on a copy
         * of the first k rows of each column of x. */
        int status = 0;
        for (int i = 0; i < k; i++)
            if (r[(size_t)i * (nrr + 1)] == 0.0) { status = 1; break; }
        double *ans = malloc(((size_t)k * ncx ? (size_t)k * ncx : 1) * sizeof(double));
        if (!status) {
            for (int j = 0; j < ncx; j++) memcpy(ans + (size_t)j * k, x + (size_t)j * nrx, (size_t)k * sizeof(double));
            double one = 1.0;
            if (k > 0 && ncx > 0)
                dtrsm_("L", upper ? "U" : "L", trans ? "T" : "N", "N", &k, &ncx, &one, r, &nrr, ans, &k, 1, 1, 1, 1);
        }
        double worst = 0.0;
        size_t bad = (status == 0 && want) ? bit_mismatches(ans, want, (size_t)k * ncx, &worst) : 0;
        int ok = status == r_status && bad == 0;
        fprintf(res, "%s\t%d\t%d\t%d\t%d\t%zu\t%.3e\n", id, k, ncx, r_status, status, bad, worst);
        total++;
        matched += ok;
        stops += r_status != 0;
        free(r); free(x); free(want); free(ans);
    }
    fclose(res);
    fclose(man);
    printf("%s: backsolve %d of %d systems bit-identical to R's backsolve(), with the stop (R stops on %d)\n",
           tag, matched, total, stops);
    *n_total += total;
    *n_matched += matched;
    return matched == total && total > 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: probe <dir> <tag>\n"); return 2; }
    int total = 0, matched = 0;
    int c = run_square(argv[1], argv[2], "chol", &total, &matched);
    int i = run_square(argv[1], argv[2], "chol2inv", &total, &matched);
    int b = run_backsolve(argv[1], argv[2], &total, &matched);
    /* The line container-gate.sh checks: every input of the three kernels. */
    printf("%s: %d of %d matrices bit-identical\n", argv[2], matched, total);
    return c || i || b;
}
