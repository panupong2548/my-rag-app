import chromadb
from embedding import embed_texts

# สร้าง ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")

def get_or_create_collection(name="my_documents"):
    """สร้างหรือเปิด collection ที่มีอยู่แล้ว"""
    collection = client.get_or_create_collection(name=name)
    return collection

def store_chunks(chunks, collection_name="my_documents"):
    """เก็บ chunks ลง ChromaDB"""
    collection = get_or_create_collection(collection_name)
    
    embeddings = embed_texts(chunks)
    
    collection.add(
        documents=chunks,
        embeddings=embeddings.tolist(),
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    print(f"เก็บ {len(chunks)} chunks สำเร็จ!")

def search(query, collection_name="my_documents", n_results=3):
    """ค้นหา chunks ที่เกี่ยวข้องกับคำถาม"""
    collection = get_or_create_collection(collection_name)
    
    query_embedding = embed_texts([query])
    
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=n_results
    )
    return results["documents"][0]

# ทดสอบ
if __name__ == "__main__":
    from ingestion import split_text
    
    sample_text = """
    RAG ย่อมาจาก Retrieval Augmented Generation
    เป็นเทคนิคที่ช่วยให้ AI ตอบคำถามจากเอกสารของเราได้
    Vector database เก็บข้อมูลในรูปแบบตัวเลข
    Embedding แปลงข้อความเป็นตัวเลขที่มีความหมาย
    ChromaDB เป็น vector database ที่ใช้งานง่าย
    """ * 10
    
    chunks = split_text(sample_text)
    store_chunks(chunks)
    
    print("\nทดสอบค้นหา...")
    results = search("RAG คืออะไร")
    for i, result in enumerate(results):
        print(f"\nผลที่ {i+1}:\n{result[:100]}...")