#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <ctype.h>
#include <omp.h>

typedef struct {
    size_t start;
    size_t end;
} ChunkRange;

int main(int argc, char *argv[]) {
    int num_threads = (argc > 1) ? atoi(argv[1]) : 4;
    omp_set_num_threads(num_threads);

    const char *filepath = "data/big_doc.txt";
    const size_t chunk_size = 500;
    const size_t overlap = 50;
    const size_t step = chunk_size - overlap;

    // 1. I/O Phase (Serial - disk read)
    double t_io_start = omp_get_wtime();
    FILE *file = fopen(filepath, "rb");
    if (!file) {
        fprintf(stderr, "Error: Could not open %s\n", filepath);
        return 1;
    }

    fseek(file, 0, SEEK_END);
    long file_size_long = ftell(file);
    if (file_size_long < 0) {
        fprintf(stderr, "Error: Could not determine size of %s\n", filepath);
        fclose(file);
        return 1;
    }
    size_t file_size = (size_t)file_size_long;
    fseek(file, 0, SEEK_SET);

    char *buffer = (char *)malloc(file_size > 0 ? file_size : 1);
    if (!buffer) {
        fprintf(stderr, "Error: Memory allocation failed for buffer\n");
        fclose(file);
        return 1;
    }

    size_t bytes_read = fread(buffer, 1, file_size, file);
    fclose(file);
    if (bytes_read != file_size) {
        fprintf(stderr, "Error: Failed to read full file\n");
        free(buffer);
        return 1;
    }
    double t_io_end = omp_get_wtime();

    // 2. Compute Phase (Parallel - chunking + cleaning + token hashing)
    size_t num_chunks = (file_size + step - 1) / step;
    ChunkRange *ranges = (ChunkRange *)malloc(num_chunks * sizeof(ChunkRange));
    uint64_t *chunk_hashes = (uint64_t *)calloc(num_chunks, sizeof(uint64_t));

    if (!ranges || !chunk_hashes) {
        fprintf(stderr, "Error: Memory allocation failed for chunk arrays\n");
        free(buffer);
        free(ranges);
        free(chunk_hashes);
        return 1;
    }

    double t_comp_start = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < num_chunks; ++i) {
        size_t s = i * step;
        size_t e = (s + chunk_size < file_size) ? (s + chunk_size) : file_size;
        ranges[i].start = s;
        ranges[i].end = e;

        // Simulate realistic RAG preprocessing (normalize + FNV-1a token hash)
        uint64_t h = 14695981039346656037ULL;
        for (size_t j = s; j < e; ++j) {
            unsigned char c = (unsigned char)buffer[j];
            if (isalnum(c)) {
                unsigned char lc = (unsigned char)tolower(c);
                h ^= lc;
                h *= 1099511628211ULL;
            }
        }
        chunk_hashes[i] = h;
    }
    double t_comp_end = omp_get_wtime();

    printf("Threads: %d | Chunks: %zu | I/O: %f s | Compute: %f s | Total: %f s\n",
           num_threads,
           num_chunks,
           t_io_end - t_io_start,
           t_comp_end - t_comp_start,
           t_comp_end - t_io_start);

    // Clean up allocated memory
    free(buffer);
    free(ranges);
    free(chunk_hashes);

    return 0;
}
