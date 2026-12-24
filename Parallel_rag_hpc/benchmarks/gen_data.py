sample = "High Performance Computing accelerates AI and RAG pipelines at scale. " * 20 + "\n"
with open("data/big_doc.txt", "w", encoding="utf-8") as f:
    for _ in range(40000):  # ~50 MB text file
        f.write(sample)
print("Done! data/big_doc.txt created.")
