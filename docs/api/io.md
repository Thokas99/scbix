# File readers

Drop-in for `anndata.read_h5ad`, `anndata.read_zarr`, `scanpy.read_mtx` and
`scanpy.read_10x_mtx`, with the same result. In h5ad and Zarr the sparse
matrices are decoded in Rust straight into the buffers scipy wraps, gzip h5ad
chunks in parallel, lzf and blosc serially; everything else goes through
anndata. mtx files are parsed
in parallel in Rust.

::: scbix.io
    options:
      show_root_heading: false
      members:
        - read_h5ad
        - read_zarr
        - read_mtx
        - read_10x_mtx
