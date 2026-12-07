# Prints the oracle's identity and fails when it differs from oracle/oracle.lock.
#
#   oracle/run.sh oracle/manifest.R            check the running image against oracle/oracle.lock
#   oracle/run.sh oracle/manifest.R --write    write out/oracle.lock from the running image
#
# After --write, copy out/oracle.lock over oracle/oracle.lock and commit it with the change that
# moved the oracle. See oracle/R/identity.R for what each line pins.
source("oracle/R/identity.R")

args <- commandArgs(trailingOnly = TRUE)
checked <- oracle_checked_lines()
text <- oracle_lock_text(checked)
writeLines(text)

if (identical(args, "--write")) {
  dir.create("out", showWarnings = FALSE)
  writeLines(text, "out/oracle.lock")
  message("wrote out/oracle.lock")
} else if (length(args)) {
  stop("usage: oracle/manifest.R [--write]")
} else {
  hash <- oracle_check_lock(checked)
  message("PASS oracle matches ", oracle_lock_file, " (oracle_hash ", hash, ")")
}
