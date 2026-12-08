# Stage B, include-tool check: the shared CellTag inputs read in base R. A copy of gate 1b's reader
# (benchmark/gate1b/stemnet/read_inputs.R), so stage B does not depend on gate 1b's folders, plus the shared partition.
# The clone column of obs.csv is dropped at read time and never enters the session. Unlike gate 1b's reader, read_npy
# also accepts Fortran-ordered arrays (pca50.npy is one); read_npy_matrix lays them out by the header's order.

# The dataset's folders come from BENCH_INPUTS and BENCH_PARTITION (defaults: CellTag, the include check).
INPUTS <- Sys.getenv("BENCH_INPUTS", file.path(ROOT, "results", "benchmark", "gate1b", "inputs", "celltag"))
PARTITION <- Sys.getenv("BENCH_PARTITION",
                        file.path(ROOT, "results", "benchmark", "stageb", "include", "inputs", "partition.csv"))

# The dataset's ends, in the manifest's order: the JSON strings of its "ends" array, each as written (spaces, commas,
# '+', '/' and parentheses kept; JSON's \\" and \\\\ undone). Correction C5 (2026-11-27): the earlier reader removed every
# space and split on every comma, so that an end named with a space or a comma matched no cell. A name written with
# another JSON escape (\\uXXXX, \\n, ...) stops the run rather than be read wrong.
read_ends <- function() {
  m <- paste(readLines(file.path(INPUTS, "manifest.json"), warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  at <- regexpr('"ends": *\\[', m)
  stopifnot(at > 0)
  rest <- substring(m, at + attr(at, "match.length"))
  q <- regmatches(rest, regexpr('^(\\s*"((\\\\.)|[^"\\\\])*"\\s*,?)*\\s*\\]', rest))
  stopifnot(length(q) == 1)
  items <- regmatches(q, gregexpr('"((\\\\.)|[^"\\\\])*"', q))[[1]]
  items <- substr(items, 2, nchar(items) - 1)
  if (any(grepl('\\\\', gsub('\\\\["\\\\]', '', items))))       # a backslash left once \\" and \\\\ are taken out
    stop("an end's name holds a JSON escape this reader does not undo: ", paste(items, collapse = " | "))
  gsub('\\\\(["\\\\])', "\\1", items)
}
read_npy <- function(path) {
  con <- file(path, "rb"); on.exit(close(con))
  magic <- readBin(con, "raw", 6)
  stopifnot(identical(magic, as.raw(c(0x93, charToRaw("NUMPY")))))
  ver <- readBin(con, "integer", 2, size = 1, signed = FALSE)
  hlen <- if (ver[1] == 1) readBin(con, "integer", 1, size = 2, signed = FALSE, endian = "little") else
    readBin(con, "integer", 1, size = 4, endian = "little")
  hdr <- rawToChar(readBin(con, "raw", hlen))
  descr <- sub(".*'descr': *'([^']+)'.*", "\\1", hdr)
  fortran <- grepl("'fortran_order': *True", hdr)
  dims <- as.numeric(strsplit(gsub(" ", "", sub(".*'shape': *\\(([^)]*)\\).*", "\\1", hdr)), ",")[[1]])
  n <- if (length(dims) == 0) 1 else prod(dims)
  switch(descr,
         "<f4" = readBin(con, "double", n, size = 4, endian = "little"),
         "<f8" = readBin(con, "double", n, size = 8, endian = "little"),
         "<i4" = readBin(con, "integer", n, size = 4, endian = "little"),
         "<i8" = readBin(con, "integer", n, size = 8, endian = "little"),
         "|S3" = rawToChar(readBin(con, "raw", 3)),
         stop("unhandled dtype ", descr))
}

# A cells x genes CSR matrix saved by scipy.sparse.save_npz, returned as a genes x cells dgCMatrix (CSR = CSC of the
# transpose, so no copy is reordered).
read_npz_genes_by_cells <- function(path) {
  td <- tempfile("npz"); dir.create(td); on.exit(unlink(td, recursive = TRUE))
  utils::unzip(path, exdir = td)
  stopifnot(read_npy(file.path(td, "format.npy")) == "csr")
  shape <- read_npy(file.path(td, "shape.npy"))
  Matrix::sparseMatrix(i = read_npy(file.path(td, "indices.npy")) + 1L, p = read_npy(file.path(td, "indptr.npy")),
                       x = read_npy(file.path(td, "data.npy")), dims = c(shape[2], shape[1]), index1 = TRUE)
}

read_obs <- function() {
  hdr <- names(utils::read.csv(file.path(INPUTS, "obs.csv"), nrows = 1))
  # Only the columns every entrant receives (shared.py's KEEP); the clone, and the truth code's well, library and
  # cohort (and a perturbed run's full_cell), are not read (independent review, finding 10).
  keep <- c("cell", "day", "is_start", "end", "is_root")
  cls <- ifelse(hdr %in% keep, NA, "NULL")
  obs <- utils::read.csv(file.path(INPUTS, "obs.csv"), colClasses = cls, stringsAsFactors = FALSE)
  stopifnot(setequal(names(obs), keep))
  obs$is_start <- obs$is_start %in% c("True", "TRUE", TRUE)
  obs$is_root <- obs$is_root %in% c("True", "TRUE", TRUE)
  obs$end[is.na(obs$end)] <- ""
  obs
}

read_genes <- function() readLines(file.path(INPUTS, "genes_hvg.txt"))

read_partition <- function() {
  p <- utils::read.csv(PARTITION, stringsAsFactors = FALSE, colClasses = c("integer", "character", "character"))
  stopifnot(identical(names(p), c("cell", "leiden", "group")), all(p$cell == seq_len(nrow(p)) - 1L))
  p$group
}

# A 2-D .npy array as an R matrix, in the order its header states (C order is row-major, Fortran order column-major).
read_npy_matrix <- function(path) {
  con <- file(path, "rb"); on.exit(close(con))
  invisible(readBin(con, "raw", 6))                        # the magic string
  ver <- readBin(con, "integer", 2, size = 1, signed = FALSE)
  hlen <- if (ver[1] == 1) readBin(con, "integer", 1, size = 2, signed = FALSE, endian = "little") else
    readBin(con, "integer", 1, size = 4, endian = "little")
  hdr <- rawToChar(readBin(con, "raw", hlen))
  dims <- as.numeric(strsplit(gsub(" ", "", sub(".*'shape': *\\(([^)]*)\\).*", "\\1", hdr)), ",")[[1]])
  fortran <- grepl("'fortran_order': *True", hdr)
  matrix(read_npy(path), nrow = dims[1], ncol = dims[2], byrow = !fortran)
}

read_pca <- function() read_npy_matrix(file.path(INPUTS, "pca50.npy"))
