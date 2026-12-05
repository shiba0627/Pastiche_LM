import fitz
from pathlib import Path

pdf_path = Path("./dataset/pdf/N9669BK.pdf")
output_path = Path("./dataset/raw/all.txt")

doc = fitz.open('./dataset/pdf/N9669BK.pdf')
text = ""

for page in doc:
    text += page.get_text()

doc.close()

output_path.parent.mkdir(parents=True, exist_ok = True)
with open(output_path, "w", encoding="utf-8") as f:
    f.write(text)
print("保存完了")
