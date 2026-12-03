# Advanced corpus builder with document-type-aware chunking.
# Different strategies for: FAA procedural manual, research papers, case studies.
import glob
import json
import os
import re
import pymupdf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Chunking configs per document type ──────────────────────────────
CHUNK_CONFIGS = {
    "faa_manual": {
        "chunk_words": 400,       # Larger chunks preserve procedure context
        "overlap_words": 80,       # Good overlap for multi-step procedures
        "min_words": 40,
        "preserve_sections": True, # Try to keep section headers with content
    },
    "research_paper": {
        "chunk_words": 250,       # Medium for technical paragraphs
        "overlap_words": 50,
        "min_words": 30,
        "preserve_sections": True,
    },
    "case_study": {
        "chunk_words": 200,
        "overlap_words": 40,
        "min_words": 25,
        "preserve_sections": False,
    },
    "text_manual": {
        "chunk_words": 180,
        "overlap_words": 40,
        "min_words": 25,
        "preserve_sections": False,
    },
}

# ── Classify documents by filename/content ──────────────────────────
def classify_document(filename, text_preview=""):
    """Auto-detect document type for optimal chunking strategy."""
    name_lower = filename.lower()
    preview_lower = re.sub(r"\s+", " ", text_preview.lower())
    if "43.13" in name_lower or "ac_43" in name_lower:
        return "faa_manual"
    if "damage" in name_lower or "propagation" in name_lower:
        return "research_paper"
    if "ground support" in preview_lower or "case study" in preview_lower:
        return "case_study"
    if "darrah" in name_lower or "deep learning" in preview_lower:
        return "research_paper"
    if "volponi" in preview_lower or "data fusion" in preview_lower:
        return "research_paper"
    if name_lower.endswith(".txt"):
        return "text_manual"
    return "research_paper"  # default


def extract_sections_faa(doc):
    """Extract FAA manual with section-aware chunking.

    The FAA AC 43.13-1B has numbered sections like:
      SECTION 3.1  INSPECTION OF ENGINE COWLING
    I preserve these headers with their content.
    """
    chunks = []
    current_section = ""
    current_text = []

    for page_num in range(len(doc)):
        text = doc[page_num].get_text()
        lines = text.split("\n")

        for line in lines:
            line = line.strip()
            # Detect section headers (e.g., "3-14. INSPECTION ..." or "SECTION 4. ...")
            if re.match(r'^\d+[-–]\d+\.?\s+[A-Z]', line) or re.match(r'^SECTION\s+\d+', line):
                # Flush previous section
                if current_text:
                    body = " ".join(current_text)
                    if len(body.split()) >= 30:
                        chunks.append({
                            "section": current_section,
                            "text": f"{current_section} {body}" if current_section else body,
                            "page": page_num + 1
                        })
                current_section = line
                current_text = []
            else:
                current_text.append(line)

    # Flush last section
    if current_text:
        body = " ".join(current_text)
        if len(body.split()) >= 30:
            chunks.append({
                "section": current_section,
                "text": f"{current_section} {body}" if current_section else body,
                "page": len(doc)
            })

    return chunks


def extract_sections_research(doc):
    """Extract research paper with section awareness."""
    chunks = []
    current_section = ""
    current_text = []

    for page_num in range(len(doc)):
        text = doc[page_num].get_text()
        # Detect common academic section headers
        lines = text.split("\n")
        for line in lines:
            line = line.strip()
            if re.match(r'^(?:\d+\.?\d*\s+)?(?:Abstract|Introduction|Background|Methodology|Methods|Results|Discussion|Conclusion|References|Acknowledgment)', line, re.IGNORECASE):
                if current_text:
                    body = " ".join(current_text)
                    if len(body.split()) >= 25:
                        chunks.append({
                            "section": current_section,
                            "text": f"{current_section}: {body}" if current_section else body,
                            "page": page_num + 1
                        })
                current_section = line
                current_text = []
            else:
                current_text.append(line)

    if current_text:
        body = " ".join(current_text)
        if len(body.split()) >= 25:
            chunks.append({
                "section": current_section,
                "text": f"{current_section}: {body}" if current_section else body,
                "page": len(doc)
            })

    return chunks


def sliding_window_chunks(text, config, source, page, section=""):
    """Apply sliding window chunking to text."""
    words = text.split()
    cw = config["chunk_words"]
    ow = config["overlap_words"]
    mw = config["min_words"]
    chunks = []

    step = cw - ow
    for start in range(0, len(words), step):
        sub = words[start:start + cw]
        if len(sub) < mw:
            continue
        chunk_text = " ".join(sub)
        chunks.append({
            "text": chunk_text,
            "source": source,
            "page": page,
            "section": section,
            "word_count": len(sub)
        })

    return chunks


def build_advanced_corpus():
    """Build corpus with document-type-aware chunking."""
    all_chunks = []
    doc_stats = {}

    corpus_dir = os.path.join(BASE_DIR, "data", "corpus")

    # ── Process PDFs ─────────────────────────────────────────────
    pdfs = glob.glob(os.path.join(corpus_dir, "*.pdf"))
    damage_pdf = os.path.join(BASE_DIR, "data", "raw", "CMAPSSData", "Damage Propagation Modeling.pdf")
    if os.path.exists(damage_pdf) and damage_pdf not in pdfs:
        pdfs.append(damage_pdf)

    for path in pdfs:
        name = os.path.basename(path)
        print(f"\n{'='*60}")
        print(f"Processing: {name}")

        doc = pymupdf.open(path)
        # Get preview for classification
        preview = ""
        for i in range(min(3, len(doc))):
            preview += doc[i].get_text()

        doc_type = classify_document(name, preview)
        config = CHUNK_CONFIGS[doc_type]
        print(f"  Type: {doc_type} | Pages: {len(doc)} | Chunk: {config['chunk_words']}w")

        if doc_type == "faa_manual":
            # FAA: extract section-by-section, then apply sliding window
            sections = extract_sections_faa(doc)
            for sec in sections:
                sub_chunks = sliding_window_chunks(
                    sec["text"], config, name, sec["page"], sec.get("section", "")
                )
                all_chunks.extend(sub_chunks)
            print(f"  Extracted {len(sections)} sections → {len([c for c in all_chunks if c['source'] == name])} chunks")

        elif doc_type == "research_paper":
            # Research: section-aware then sliding window
            sections = extract_sections_research(doc)
            if len(sections) < 3:
                # Fallback: simple page-by-page if section detection fails
                sections = []
                for page_num in range(len(doc)):
                    text = doc[page_num].get_text()
                    sections.append({
                        "section": f"Page {page_num + 1}",
                        "text": text,
                        "page": page_num + 1
                    })
            for sec in sections:
                sub_chunks = sliding_window_chunks(
                    sec["text"], config, name, sec["page"], sec.get("section", "")
                )
                all_chunks.extend(sub_chunks)
            print(f"  Extracted {len(sections)} sections → {len([c for c in all_chunks if c['source'] == name])} chunks")

        else:
            # Case study / default: page-by-page with sliding window
            for page_num in range(len(doc)):
                text = doc[page_num].get_text()
                sub_chunks = sliding_window_chunks(
                    text, config, name, page_num + 1
                )
                all_chunks.extend(sub_chunks)
            print(f"  {len([c for c in all_chunks if c['source'] == name])} chunks")

        doc_stats[name] = {
            "type": doc_type,
            "pages": len(doc),
            "chunks": len([c for c in all_chunks if c["source"] == name])
        }
        doc.close()

    # ── Process text manuals ─────────────────────────────────────
    txt_files = glob.glob(os.path.join(corpus_dir, "*.txt"))
    for path in txt_files:
        name = os.path.basename(path)
        print(f"\nProcessing: {name}")
        with open(path, "r") as f:
            content = f.read()

        config = CHUNK_CONFIGS["text_manual"]
        sections = content.split("[SECTION:")
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            header = sec.split("]")[0] if "]" in sec else "General"
            body = sec.split("]")[1].strip() if "]" in sec else sec
            sub_chunks = sliding_window_chunks(body, config, f"{name} ({header.strip()})", 1)
            all_chunks.extend(sub_chunks)

        doc_stats[name] = {
            "type": "text_manual",
            "pages": 1,
            "chunks": len([c for c in all_chunks if name in c["source"]])
        }

    # ── Assign IDs and save ──────────────────────────────────────
    for i, chunk in enumerate(all_chunks):
        chunk["id"] = f"D{i + 1}"

    # Add metadata for advanced retrieval
    for chunk in all_chunks:
        chunk["doc_type"] = doc_stats.get(
            chunk["source"].split(" (")[0], {}
        ).get("type", "unknown")
        # Extract key entities for metadata filtering
        text_lower = chunk["text"].lower()
        chunk["has_procedure"] = any(w in text_lower for w in [
            "inspect", "repair", "replace", "remove", "install", "torque",
            "overhaul", "disassemble", "assemble", "test", "check"
        ])
        chunk["has_numbers"] = bool(re.search(r'\d+\.?\d*\s*(?:inch|mm|psi|rpm|°F|°C|cycle|hour)', text_lower))
        chunk["topics"] = []
        topic_keywords = {
            "engine": ["engine", "turbine", "compressor", "combustor", "fan"],
            "inspection": ["inspect", "visual", "borescope", "ndi", "ndt"],
            "repair": ["repair", "weld", "patch", "blend", "rework"],
            "wear": ["wear", "erosion", "corrosion", "fatigue", "crack"],
            "sensor": ["sensor", "temperature", "pressure", "vibration", "speed"],
            "prognostics": ["rul", "remaining useful life", "prognos", "degradation", "health"],
            "materials": ["aluminum", "steel", "titanium", "composite", "alloy"],
        }
        for topic, keywords in topic_keywords.items():
            if any(kw in text_lower for kw in keywords):
                chunk["topics"].append(topic)

    # Save chunks
    os.makedirs(corpus_dir, exist_ok=True)
    output_path = os.path.join(corpus_dir, "chunks.json")
    with open(output_path, "w") as f:
        json.dump(all_chunks, f, indent=2)

    # Save doc stats
    stats_path = os.path.join(corpus_dir, "doc_stats.json")
    with open(stats_path, "w") as f:
        json.dump(doc_stats, f, indent=2)

    print(f"\n{'='*60}")
    print(f"CORPUS SUMMARY")
    print(f"{'='*60}")
    for name, stats in doc_stats.items():
        print(f"  {name}: {stats['type']} | {stats['pages']}p → {stats['chunks']} chunks")
    print(f"\nTotal chunks: {len(all_chunks)}")
    print(f"Saved to: {output_path}")

    return all_chunks


if __name__ == "__main__":
    build_advanced_corpus()
