import os
from pypdf import PdfReader

def load_pdf(file_path):
    """อ่าน PDF แล้วแปลงเป็น text"""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def split_text(text, chunk_size=500, overlap=50):
    """ตัด text เป็นชิ้นเล็กๆ"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap  # overlap ทำให้ไม่ตัดกลางประโยค
    return chunks

# ทดสอบ
if __name__ == "__main__":
    # สร้างไฟล์ทดสอบ
    sample_text = """
    RAG ย่อมาจาก Retrieval Augmented Generation 
    เป็นเทคนิคที่ช่วยให้ AI ตอบคำถามจากเอกสารของเราได้
    โดยไม่ต้อง train model ใหม่ทั้งหมด
    """ * 20  # คูณ 20 เพื่อให้มีข้อมูลพอทดสอบ
    
    
    chunks = split_text(sample_text)
    print(f"จำนวน chunks ทั้งหมด: {len(chunks)}")
    print(f"\nChunk แรก:\n{chunks[0]}")
    print(f"\nChunk ที่สอง:\n{chunks[1]}")