/* PR9i kernel gate probe. Calls dpstrf as La_chol in R 4.5.2 src/modules/lapack/Lapack.c does
 * for chol(x, pivot = TRUE, tol), and dgesv, dlange and dgecon as La_solve does for solve(a, b,
 * tol), and compares the bits with the dumps of gen.R. Which LAPACK it calls is decided at link
 * time.
 *
 *   probe <dir> <tag>   reads <dir>/chol.tsv, <dir>/solve.tsv, <dir>/m/chol and <dir>/m/solve, writes
 *                       <dir>/result_chol_<tag>.tsv and <dir>/result_solve_<tag>.tsv, and prints
 *                       one summary line per kernel.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void dpstrf_(const char *uplo, const int *n, double *a, const int *lda, int *piv, int *rank,
                    const double *tol, double *work, int *info, size_t uplo_len);
extern void dgesv_(const int *n, const int *nrhs, double *a, const int *lda, int *ipiv, double *b,
                   const int *ldb, int *info);
extern double dlange_(const char *norm, const int *m, const int *n, const double *a, const int *lda,
                      double *work, size_t norm_len);
extern void dgecon_(const char *norm, const int *n, const double *a, const int *lda,
                    const double *anorm, double *rcond, double *work, int *iwork, int *info,
                    size_t norm_len);

static void *read_file(const char *path, size_t size, size_t count) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    void *x = malloc((count ? count : 1) * size);
    if (fread(x, size, count, f) != count) { fprintf(stderr, "short read: %s\n", path); exit(2); }
    fclose(f);
    return x;
}

/* Splits a manifest line on tabs in place; returns the number of fields. */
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

/* chol.tsv: id, n, tol, rank, warned, source, md5. */
static int run_chol(const char *dir, const char *tag, int *n_total, int *n_matched) {
    char path[4096], line[8192], *f[8];
    snprintf(path, sizeof path, "%s/chol.tsv", dir);
    FILE *man = open_or_die(path, "r");
    snprintf(path, sizeof path, "%s/result_chol_%s.tsv", dir, tag);
    FILE *res = open_or_die(path, "w");
    fprintf(res, "id\tn\tr_rank\trank\tr_warned\tinfo\tch_mismatched\tpiv_mismatched\tmax_abs_diff\n");
    if (!fgets(line, sizeof line, man)) return 2;
    int total = 0, matched = 0, warned = 0;
    while (fgets(line, sizeof line, man)) {
        if (split(line, f, 8) != 7) { fprintf(stderr, "bad chol.tsv line\n"); return 2; }
        const char *id = f[0];
        int n = atoi(f[1]), r_rank = atoi(f[3]), r_warned = atoi(f[4]);
        double tol = strtod(f[2], NULL);
        size_t nn = (size_t)n * n;
        snprintf(path, sizeof path, "%s/m/chol/%s.A.f64", dir, id);
        double *a = read_file(path, sizeof(double), nn);
        snprintf(path, sizeof path, "%s/m/chol/%s.R.ch.f64", dir, id);
        double *rch = read_file(path, sizeof(double), nn);
        snprintf(path, sizeof path, "%s/m/chol/%s.R.piv.i32", dir, id);
        int *rpiv = read_file(path, sizeof(int), n);

        /* La_chol: a copy with the lower triangle zeroed, a work array of 2n, then dpstrf. */
        for (int j = 0; j < n; j++)
            for (int i = j + 1; i < n; i++) a[i + (size_t)n * j] = 0.0;
        int *piv = malloc((size_t)n * sizeof(int));
        double *work = malloc(2 * (size_t)n * sizeof(double));
        int rank = -1, info = 0;
        dpstrf_("U", &n, a, &n, piv, &rank, &tol, work, &info, 1);

        double worst = 0.0;
        size_t bch = bit_mismatches(a, rch, nn, &worst), bpiv = 0;
        for (int i = 0; i < n; i++) bpiv += piv[i] != rpiv[i];
        int ok = bch == 0 && bpiv == 0 && rank == r_rank && (info > 0) == (r_warned != 0) && info >= 0;
        fprintf(res, "%s\t%d\t%d\t%d\t%d\t%d\t%zu\t%zu\t%.3e\n", id, n, r_rank, rank, r_warned, info, bch, bpiv, worst);
        total++;
        matched += ok;
        warned += r_warned != 0;
        free(a); free(rch); free(rpiv); free(piv); free(work);
    }
    fclose(res);
    fclose(man);
    printf("%s: chol %d of %d matrices bit-identical to R's chol(pivot = TRUE), with pivot, rank and warning (R warns on %d)\n",
           tag, matched, total, warned);
    *n_total += total;
    *n_matched += matched;
    return matched == total && total > 0 ? 0 : 1;
}

/* solve.tsv: id, n, p, tol, status, message, has_rcond, source, md5. */
static int run_solve(const char *dir, const char *tag, int *n_total, int *n_matched) {
    char path[4096], line[8192], *f[10];
    snprintf(path, sizeof path, "%s/solve.tsv", dir);
    FILE *man = open_or_die(path, "r");
    snprintf(path, sizeof path, "%s/result_solve_%s.tsv", dir, tag);
    FILE *res = open_or_die(path, "w");
    fprintf(res, "id\tn\tp\tr_status\tstatus\tinfo\tx_mismatched\trcond_match\tmax_abs_diff\n");
    if (!fgets(line, sizeof line, man)) return 2;
    int total = 0, matched = 0, stops = 0;
    while (fgets(line, sizeof line, man)) {
        if (split(line, f, 10) != 9) { fprintf(stderr, "bad solve.tsv line\n"); return 2; }
        const char *id = f[0];
        int n = atoi(f[1]), p = atoi(f[2]), r_status = atoi(f[4]), has_rcond = atoi(f[6]);
        double tol = strtod(f[3], NULL);
        int nrhs = p == 0 ? 1 : p;
        size_t nn = (size_t)n * n, nb = (size_t)n * nrhs;
        snprintf(path, sizeof path, "%s/m/solve/%s.A.f64", dir, id);
        double *a = read_file(path, sizeof(double), nn);
        snprintf(path, sizeof path, "%s/m/solve/%s.B.f64", dir, id);
        double *b = read_file(path, sizeof(double), nb);
        double *rx = NULL, r_rcond = NAN;
        if (r_status == 0) {
            snprintf(path, sizeof path, "%s/m/solve/%s.R.x.f64", dir, id);
            rx = read_file(path, sizeof(double), nb);
        }
        if (has_rcond) {
            snprintf(path, sizeof path, "%s/m/solve/%s.R.rcond.f64", dir, id);
            double *r = read_file(path, sizeof(double), 1);
            r_rcond = *r;
            free(r);
        }

        /* La_solve: dgesv on a copy of a; an exact zero pivot stops. Unless the factors hold a
         * value that is not finite, tol > 0 asks dlange for the 1-norm of the original a and
         * dgecon for the reciprocal condition number, with ipiv as its integer workspace. */
        double *avals = malloc(nn * sizeof(double));
        memcpy(avals, a, nn * sizeof(double));
        int *ipiv = malloc((size_t)n * sizeof(int));
        int info = 0, status = 0, rcond_match = has_rcond ? 0 : -1;
        dgesv_(&n, &nrhs, avals, &n, ipiv, b, &n, &info);
        double rcond = NAN;
        if (info > 0) {
            /* La_solve stops here, before dgecon; rcond(A) is 0 without it. */
            status = 1;
            rcond_match = -1;
        } else {
            int finite = 1;
            for (size_t i = 0; i < nn; i++) if (!isfinite(avals[i])) { finite = 0; break; }
            if (finite && tol > 0) {
                double anorm = dlange_("1", &n, &n, a, &n, NULL, 1);
                double *work = malloc(4 * (size_t)n * sizeof(double));
                int cinfo = 0;
                dgecon_("1", &n, avals, &n, &anorm, &rcond, work, ipiv, &cinfo, 1);
                free(work);
                if (rcond < tol) status = 2;
            }
            if (has_rcond && finite) rcond_match = memcmp(&rcond, &r_rcond, sizeof(double)) == 0 || tol <= 0;
        }
        double worst = 0.0;
        size_t bx = (status == 0 && r_status == 0) ? bit_mismatches(b, rx, nb, &worst) : 0;
        int ok = status == r_status && bx == 0 && rcond_match != 0;
        fprintf(res, "%s\t%d\t%d\t%d\t%d\t%d\t%zu\t%d\t%.3e\n", id, n, p, r_status, status, info, bx, rcond_match, worst);
        total++;
        matched += ok;
        stops += r_status != 0;
        free(a); free(b); free(rx); free(avals); free(ipiv);
    }
    fclose(res);
    fclose(man);
    printf("%s: solve %d of %d systems bit-identical to R's solve(), with rcond and the stop (R stops on %d)\n",
           tag, matched, total, stops);
    *n_total += total;
    *n_matched += matched;
    return matched == total && total > 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: probe <dir> <tag>\n"); return 2; }
    int total = 0, matched = 0;
    int c = run_chol(argv[1], argv[2], &total, &matched);
    int s = run_solve(argv[1], argv[2], &total, &matched);
    /* The line container-gate.sh checks: every matrix and system of both kernels. */
    printf("%s: %d of %d matrices and systems bit-identical\n", argv[2], matched, total);
    return c || s;
}
