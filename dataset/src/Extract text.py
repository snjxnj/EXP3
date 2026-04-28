import pymupdf

pdf_path = "2025研究生手册.pdf"
output_txt = "handbook_text.txt"

doc = pymupdf.open(pdf_path)

all_text = []
for page in doc:
    all_text.append(page.get_text())

with open(output_txt, "w", encoding="utf-8") as f:
    f.write("\n".join(all_text))

print("文本提取完成")