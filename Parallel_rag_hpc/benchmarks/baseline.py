import time

def run_benchmark(filepath="data/big_doc.txt", chunk_size=500, overlap=50):
    step = chunk_size - overlap

    # 1. I/O Phase (Serial - disk read)
    t_io_start = time.perf_counter()
    with open(filepath, "rb") as f:
        data = f.read()
    t_io_end = time.perf_counter()

    file_size = len(data)
    num_chunks = (file_size + step - 1) // step
    chunk_hashes = [0] * num_chunks

    # 2. Compute Phase (Same cleaning + 64-bit FNV-1a hashing as C++)
    t_comp_start = time.perf_counter()
    mask64 = 0xFFFFFFFFFFFFFFFF
    fnv_offset = 14695981039346656037
    fnv_prime = 1099511628211

    for i in range(num_chunks):
        s = i * step
        e = min(s + chunk_size, file_size)
        h = fnv_offset
        for b in data[s:e]:
            # ASCII isalnum check + tolower (matches C++ std::isalnum & std::tolower)
            if (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122):
                if 65 <= b <= 90:
                    b += 32
                h = ((h ^ b) * fnv_prime) & mask64
        chunk_hashes[i] = h

    t_comp_end = time.perf_counter()

    io_time = t_io_end - t_io_start
    comp_time = t_comp_end - t_comp_start
    total_time = t_comp_end - t_io_start

    print(
        f"Python Baseline | Chunks: {num_chunks} "
        f"| I/O: {io_time:.4f} s "
        f"| Compute: {comp_time:.4f} s "
        f"| Total: {total_time:.4f} s"
    )

if __name__ == "__main__":
    run_benchmark()
