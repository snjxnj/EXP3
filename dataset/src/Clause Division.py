import re

input_file = "handbook_text_clean.txt"
output_file = "handbook_chunks.txt"

with open(input_file, "r", encoding="utf-8") as f:
    text = f.read()

# 按“第X条”切分
parts = re.split(r"(第[一二三四五六七八九十百零〇0-9]+条)", text)

chunks = []

for i in range(1, len(parts), 2):
    title = parts[i]
    content = parts[i + 1] if i + 1 < len(parts) else ""
    chunk = title + content
    chunk = chunk.strip()
    if len(chunk) > 20:
        chunks.append(chunk)

with open(output_file, "w", encoding="utf-8") as f:
    for idx, chunk in enumerate(chunks, 1):
        f.write(f"【条款{idx}】\n")
        f.write(chunk)
        f.write("\n\n")

print(f"共切分出 {len(chunks)} 个条款")