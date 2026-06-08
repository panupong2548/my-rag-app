from sentence_transformers import SentenceTransformer

# โหลด model (ครั้งแรกจะโหลดจาก internet ~90MB)
model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_texts(texts):
    """แปลง list ของข้อความเป็น vectors"""
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings

# ทดสอบ
if __name__ == "__main__":
    sample_chunks = [
        "RAG คือเทคนิคที่ช่วยให้ AI ตอบคำถามจากเอกสาร",
        "Vector database เก็บข้อมูลในรูปแบบตัวเลข",
        "Embedding แปลงข้อความเป็นตัวเลขที่มีความหมาย"
    ]
    
    embeddings = embed_texts(sample_chunks)
    print(f"จำนวน embeddings: {len(embeddings)}")
    print(f"ขนาดของแต่ละ vector: {len(embeddings[0])}")
    print(f"\nตัวอย่าง vector 5 ตัวแรก:\n{embeddings[0][:5]}")