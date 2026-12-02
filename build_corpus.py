# Build document corpus from the NASA paper PDF and the turbofan maintenance text manual
# Run: .venv/bin/python src/build_corpus.py
import glob
import json
import os

# pyrefly: ignore[missing-import]
import pymupdf  # fits PyMuPDF

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CHUNK_WORDS = 130
chunks = []

# 1. Process PDF documents
pdfs = glob.glob(os.path.join(BASE_DIR, "data", "corpus", "*.pdf"))
damage_pdf = os.path.join(BASE_DIR, "data", "raw", "CMAPSSData", "Damage Propagation Modeling.pdf")
if os.path.exists(damage_pdf):
    pdfs.append(damage_pdf)

for path in pdfs:
    name = os.path.basename(path)
    doc = pymupdf.open(path)
    print(name, "pages:", len(doc))
    for page_num in range(len(doc)):
        words = doc[page_num].get_text().split() # pyright: ignore[reportAttributeAccessIssue]
        for start in range(0, len(words), CHUNK_WORDS):
            sub = words[start:start + CHUNK_WORDS]
            if len(sub) < 25:
                continue
            chunk_id = "D" + str(len(chunks) + 1)
            chunks.append({
                "id": chunk_id,
                "source": name,
                "page": page_num + 1,
                "text": " ".join(sub)
            })

# 2. Process text maintenance procedures
txt_files = glob.glob(os.path.join(BASE_DIR, "data", "corpus", "*.txt"))
for path in txt_files:
    name = os.path.basename(path)
    with open(path, "r") as f:
        content = f.read()
    sections = content.split("[SECTION:")
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        header = sec.split("]")[0] if "]" in sec else "General"
        body = sec.split("]")[1].strip() if "]" in sec else sec
        words = body.split()
        for start in range(0, len(words), CHUNK_WORDS):
            sub = words[start:start + CHUNK_WORDS]
            chunk_id = "D" + str(len(chunks) + 1)
            chunks.append({
                "id": chunk_id,
                "source": f"{name} ({header.strip()})",
                "page": 1,
                "text": " ".join(sub)
            })

corpus_dir = os.path.join(BASE_DIR, "data", "corpus")
os.makedirs(corpus_dir, exist_ok=True)
with open(os.path.join(corpus_dir, "chunks.json"), "w") as f:
    json.dump(chunks, f, indent=2)

print("Corpus built successfully! Total chunks:", len(chunks))
