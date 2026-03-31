import argparse
from pathlib import Path

def ingest_pdf(file_path: str):
    print(f"Loading {file_path}...")
    from agno.knowledge.reader.pdf_reader import PDFReader
    from personaplex_rag.rag_knowledge import get_knowledge_base
    
    reader = PDFReader()
    docs = reader.read(Path(file_path))
    if not docs:
        print("No text could be extracted from the PDF.")
        return
        
    kb = get_knowledge_base()
    
    print("Loading into PGVector database...")
    kb.load(recreate=False) # Creates the table if it doesn't exist
    kb.load_documents(docs)
    print("Done! Resume is now queryable.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to resume PDF file")
    args = parser.parse_args()
    ingest_pdf(args.pdf)
